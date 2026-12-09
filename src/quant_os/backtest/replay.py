"""Replay of point-in-time weight schedules into daily P&L (Spec 10 §3, §5, §6). Pure.

Timing (Spec 00 §4.4, Spec 10 §3): weights ``w_k`` decided at the close of ``t_k`` are
filled at the close of the next session ``f_k``. The fill-day return still belongs to the
previous (drifted) portfolio; the first return earned by ``w_k`` is that of ``f_k + 1``.
Between fills the portfolio is buy-and-hold. ``execution="close_t"`` (fill at the close of
``t_k``) exists only as a sensitivity (Q2).

Everything is vectorized over sessions: one global ``cumsum`` of ``log1p(r)``, a gather of
segment offsets and row sums (CLAUDE.md rule 2).
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Literal

import numpy as np
import numpy.typing as npt
from pydantic import BaseModel, ConfigDict, model_validator

from quant_os.backtest.costs import apply_cost, linear_cost
from quant_os.core.constants import BPS, COST_GRID_BPS, WEIGHT_SUM_TOL
from quant_os.core.errors import DataIntegrityError, InsufficientDataError

FloatArray = npt.NDArray[np.float64]
Execution = Literal["fill_t1", "close_t"]
NEG_TOL = 1e-12


def _freeze(*arrays: np.ndarray) -> None:
    for a in arrays:
        a.setflags(write=False)


class WeightSchedule(BaseModel):
    """Target weights on decision dates (Spec 10 §5.1).

    ``dates (K,)`` datetime64[D] strictly increasing, ``weights (K × N)`` finite, ``≥ 0`` (to
    ``1e-12``), rows summing to 1 within ``WEIGHT_SUM_TOL``. Optional per-decision
    diagnostics: ``ex_ante_vol (K,)`` annualized, ``vt_scale (K,)``, ``turnover_decision (K,)``.
    """

    model_config = ConfigDict(frozen=True, arbitrary_types_allowed=True)

    label: str
    dates: np.ndarray
    assets: tuple[str, ...]
    weights: np.ndarray
    ex_ante_vol: np.ndarray | None = None
    vt_scale: np.ndarray | None = None
    turnover_decision: np.ndarray | None = None

    @model_validator(mode="after")
    def _check(self) -> WeightSchedule:
        d = np.asarray(self.dates).astype("datetime64[D]")
        w = np.asarray(self.weights, dtype=np.float64)
        object.__setattr__(self, "dates", d)
        object.__setattr__(self, "weights", w)
        k = d.shape[0]
        if k == 0:
            raise ValueError(f"{self.label}: empty schedule")
        if w.shape != (k, len(self.assets)):
            raise ValueError(f"{self.label}: weights must be (K, N) = ({k}, {len(self.assets)}), got {w.shape}")
        if len(set(self.assets)) != len(self.assets):
            raise ValueError(f"{self.label}: duplicate assets")
        if k > 1 and not np.all(np.diff(d) > np.timedelta64(0, "D")):
            raise ValueError(f"{self.label}: decision dates must be strictly increasing")
        if not np.all(np.isfinite(w)):
            raise ValueError(f"{self.label}: non-finite weights")
        if np.any(w < -NEG_TOL):
            raise ValueError(f"{self.label}: negative weights (long-only replay)")
        dev = np.abs(w.sum(1) - 1.0)
        if np.any(dev > WEIGHT_SUM_TOL):
            i = int(np.argmax(dev))
            raise ValueError(f"{self.label}: weights at {d[i]} sum to {w[i].sum():.12f}")
        for name in ("ex_ante_vol", "vt_scale", "turnover_decision"):
            v = getattr(self, name)
            if v is not None:
                v = np.asarray(v, dtype=np.float64)
                if v.shape != (k,):
                    raise ValueError(f"{self.label}: {name} must be (K,)")
                object.__setattr__(self, name, v)
                _freeze(v)
        _freeze(d, w)
        return self

    def restrict(self, start: np.datetime64 | None = None, end: np.datetime64 | None = None) -> WeightSchedule:
        """Decisions with ``start ≤ t_k ≤ end``."""
        m = np.ones(self.dates.shape[0], dtype=bool)
        if start is not None:
            m &= self.dates >= np.datetime64(start, "D")
        if end is not None:
            m &= self.dates <= np.datetime64(end, "D")
        if not m.any():
            raise InsufficientDataError(f"{self.label}: no decision in [{start}, {end}]")

        def sub(v: np.ndarray | None) -> np.ndarray | None:
            return None if v is None else v[m].copy()

        return WeightSchedule(label=self.label, dates=self.dates[m].copy(), assets=self.assets,
                              weights=self.weights[m].copy(), ex_ante_vol=sub(self.ex_ante_vol),
                              vt_scale=sub(self.vt_scale), turnover_decision=sub(self.turnover_decision))


class ReplayResult(BaseModel):
    """Daily P&L of one schedule (Spec 10 §5.4).

    Sessions ``dates (T')`` run from the first session after the first fill to the end
    of the panel. ``segment[d] = k`` ⇔ ``d ∈ H_k = (f_k, f_{k+1}]``. ``net[c]`` is the return
    net of linear costs at ``c`` bp per side (keys of ``COST_GRID_BPS``). ``turnover_realized[k]``
    is ``½‖w_k − w̃_{f_k}‖₁`` against weights drifted mark-to-market to the fill close (A3);
    NaN for the initial purchase (``k = 0``). ``complete[k]`` is True when ``H_k`` ends at a
    later fill inside the panel (A1).
    """

    model_config = ConfigDict(frozen=True, arbitrary_types_allowed=True)

    label: str
    execution: Execution
    assets: tuple[str, ...]
    dates: np.ndarray
    segment: np.ndarray
    gross: np.ndarray
    net: dict[float, np.ndarray]
    decision_dates: np.ndarray
    fill_dates: np.ndarray
    turnover_realized: np.ndarray
    complete: np.ndarray
    drift_weights: np.ndarray | None = None

    @model_validator(mode="after")
    def _check(self) -> ReplayResult:
        _freeze(self.dates, self.segment, self.gross, self.decision_dates, self.fill_dates,
                self.turnover_realized, self.complete, *self.net.values())
        if self.drift_weights is not None:
            _freeze(self.drift_weights)
        return self

    def wealth(self, cost_bps: float = 0.0) -> FloatArray:
        """``V_d = Π_{s≤d} (1 + R_s)`` with ``V`` = 1 before the first return."""
        r = self.gross if cost_bps == 0.0 else self.net[cost_bps]
        return np.cumprod(1.0 + r)

    def returns(self, cost_bps: float = 0.0) -> FloatArray:
        return self.gross if cost_bps == 0.0 else self.net[cost_bps]


def _positions(sessions: np.ndarray, when: np.ndarray, label: str) -> np.ndarray:
    pos = np.searchsorted(sessions, when)
    bad = (pos >= sessions.shape[0]) | (sessions[np.minimum(pos, sessions.shape[0] - 1)] != when)
    if np.any(bad):
        raise ValueError(f"{label}: decision dates not on the session calendar: {when[bad][:3]}")
    return pos


def replay(
    schedule: WeightSchedule,
    sessions: npt.ArrayLike,
    returns: npt.ArrayLike,
    *,
    execution: Execution = "fill_t1",
    cost_bps: Sequence[float] = COST_GRID_BPS,
    keep_drift: bool = False,
) -> ReplayResult:
    """Daily gross and net portfolio returns of a weight schedule (Spec 10 §5–§6).

    Parameters
    ----------
    schedule : WeightSchedule
        Decisions; every ``t_k`` must be a session of ``sessions``.
    sessions : array of datetime64[D], shape (T,)
        Session calendar of ``returns``.
    returns : array, shape (T, N)
        Daily simple returns, columns in ``schedule.assets`` order, NaN where unavailable.
    execution : {"fill_t1", "close_t"}
        Fill at the close of ``t_k + 1`` (default, Spec 00 §4.4) or of ``t_k`` (sensitivity).
    cost_bps : sequence of float
        Linear cost levels ``c`` in bp per side. Cost at fill ``k ≥ 1``: ``c·‖w_k − w̃_{f_k}‖₁``,
        paid at the fill close: ``R^c_{f_k} = (1 + R_{f_k})(1 − cost) − 1``. The initial purchase
        costs ``c·‖w_0‖₁ = c``, charged on the first return of the replay (Q6).

    Formulas
    --------
    ``G_{d,i} = exp(L_{d,i} − L_{f_k,i})``, ``L = cumsum(log1p r)``; ``R_d = (wᵀG_d)/(wᵀG_{d−1}) − 1``;
    ``w̃_d = w ∘ G_d / wᵀG_d``.

    Raises
    ------
    DataIntegrityError
        A held asset (``w_{k,i} > 0``) has a NaN return inside its holding period.
    InsufficientDataError
        No session after the first fill.
    """
    s = np.asarray(sessions).astype("datetime64[D]")
    r = np.asarray(returns, dtype=np.float64)
    W = schedule.weights
    t_n, n = r.shape
    if s.shape != (t_n,):
        raise ValueError("sessions and returns disagree in length")
    if n != len(schedule.assets):
        raise ValueError("returns must have one column per schedule asset")
    pos = _positions(s, schedule.dates, schedule.label)
    fill = pos + (1 if execution == "fill_t1" else 0)
    keep = fill < t_n - 1  # a fill needs at least one later session to matter
    if not keep[0]:
        raise InsufficientDataError(f"{schedule.label}: no session after the first fill")
    fill, W_k = fill[keep], W[keep]
    dec = schedule.dates[keep]
    k_n = fill.shape[0]
    first = int(fill[0]) + 1
    idx = np.arange(first, t_n)
    seg = np.searchsorted(fill, idx, side="left") - 1  # count of fills strictly before d, minus one
    w_d = W_k[seg]  # (T', N) target weights in force
    r_s = r[idx]
    missing = np.isnan(r_s) & (w_d > 0.0)
    if missing.any():
        i, j = np.argwhere(missing)[0]
        raise DataIntegrityError(
            f"{schedule.label}: held asset {schedule.assets[j]} (w={w_d[i, j]:.4f}) has no return on "
            f"{s[idx[i]]} (decision {dec[seg[i]]})")
    r0 = np.where(np.isnan(r), 0.0, r)  # only unheld cells are NaN at this point
    if np.any(r0 <= -1.0):
        raise DataIntegrityError(f"{schedule.label}: simple return ≤ −100 %")
    L = np.vstack([np.zeros((1, n)), np.cumsum(np.log1p(r0), axis=0)])  # L[i+1] = Σ_{≤i}
    base = L[fill[seg] + 1]  # log growth to the fill close
    g_now = np.exp(L[idx + 1] - base)
    g_prev = np.exp(L[idx] - base)  # exactly 1 on the first session of a segment
    v_now = np.einsum("tn,tn->t", w_d, g_now)
    v_prev = np.einsum("tn,tn->t", w_d, g_prev)
    gross = v_now / v_prev - 1.0
    drift = w_d * g_now / v_now[:, None]
    # Realized turnover at fill k ≥ 1 against weights drifted to the fill close (A3).
    fill_rows = fill[1:] - first  # row of f_k inside the replay
    to = np.full(k_n, np.nan)
    to[1:] = 0.5 * np.abs(W_k[1:] - drift[fill_rows]).sum(1)
    net: dict[float, np.ndarray] = {}
    for c in cost_bps:  # a handful of cost levels (non-temporal)
        cost = np.zeros(idx.shape[0])
        cost[fill_rows] = linear_cost(to[1:], c)
        cost[0] += float(c) * BPS * W_k[0].sum()  # initial purchase, one side (Q6)
        net[float(c)] = apply_cost(gross, cost)
    complete = np.zeros(k_n, dtype=bool)
    complete[:-1] = True  # H_k ends at f_{k+1} inside the panel; the last period is partial
    return ReplayResult(
        label=schedule.label, execution=execution, assets=schedule.assets, dates=s[idx].copy(),
        segment=seg.astype(np.int64), gross=gross, net=net, decision_dates=dec.copy(),
        fill_dates=s[fill].copy(), turnover_realized=to, complete=complete,
        drift_weights=drift if keep_drift else None)


def replay_oracle(schedule: WeightSchedule, sessions: npt.ArrayLike, returns: npt.ArrayLike, *,
                  execution: Execution = "fill_t1") -> tuple[FloatArray, FloatArray]:
    """Sequential reference implementation (tests only, R2): gross returns and realized turnover."""
    s = np.asarray(sessions).astype("datetime64[D]")
    r = np.nan_to_num(np.asarray(returns, dtype=np.float64))
    pos = _positions(s, schedule.dates, schedule.label)
    fill = pos + (1 if execution == "fill_t1" else 0)
    fill = fill[fill < s.shape[0] - 1]
    out: list[float] = []
    tos: list[float] = [np.nan]
    w = schedule.weights[0].copy()
    k = 0
    for d in range(int(fill[0]) + 1, s.shape[0]):  # oracle: explicit loop over sessions (tests only)
        gr = w * (1.0 + r[d])
        out.append(gr.sum() - 1.0)
        w = gr / gr.sum()
        if k + 1 < fill.shape[0] and d == fill[k + 1]:
            k += 1
            tos.append(0.5 * np.abs(schedule.weights[k] - w).sum())
            w = schedule.weights[k].copy()
    return np.array(out), np.array(tos)
