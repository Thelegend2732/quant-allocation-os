"""Trading frictions beyond the Spec 10 linear cost (Spec 11 §8). Pure.

Per fill ``k`` with traded vector ``Δw_k = w_k − w̃_{f_k}`` (drifted, Spec 10 A3; ``Δw_0 = w_0`` for the
initial purchase) the fraction of wealth paid is

    cost_k = Σ_i |Δw_{i,k}| · [ c_i·m_{r(t_k)}·1e-4                      (L) linear, per side
                               + κ·σ_{i,t_k}                              (V) volatility slippage
                               + Y·σ_{i,t_k}·√(|Δw_{i,k}|·A / ADV_{i,t_k}) ]   (I) square-root impact

with ``σ``, ``ADV`` and the regime taken from rows ``≤ t_k`` (never ``t_k + 1``, B1). Costs are applied
exactly as in Spec 10 §6: ``R^c_{f_k} = (1 + R_{f_k})(1 − cost_k) − 1``.

The open-of-``t+1`` execution (§8.6) splits each fill day into an overnight and an intraday
pseudo-session on the same total-return basis, so the unchanged ``replay`` can fill at the open.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence

import numpy as np
import numpy.typing as npt
from pydantic import BaseModel, ConfigDict, field_validator
from scipy.optimize import brentq
from scipy.signal import lfilter

from quant_os.backtest.costs import apply_cost
from quant_os.backtest.replay import ReplayResult, WeightSchedule
from quant_os.core.constants import ADV_WINDOW, BPS, SLIP_VOL_HALF_LIFE, SLIP_VOL_MIN_OBS
from quant_os.core.errors import DataIntegrityError

FloatArray = npt.NDArray[np.float64]
PSEUDO_EPOCH = np.datetime64("1900-01-01", "D")


# ------------------------------------------------------------------ PIT inputs (§8.2)


def ewma_vol(returns: npt.ArrayLike, half_life: float = SLIP_VOL_HALF_LIFE,
             min_obs: int = SLIP_VOL_MIN_OBS) -> FloatArray:
    """Zero-mean EWMA daily volatility through each row (PIT): ``σ²_t = Σ_{s≤t} λ^{t−s} r_s² / Σ_{s≤t} λ^{t−s}``.

    Sums run over observed (non-NaN) returns only; ``λ = 2^{−1/h}``. Rows with fewer than ``min_obs``
    observations so far are NaN. Vectorized with an IIR filter (``scipy.signal.lfilter``).
    """
    r = np.asarray(returns, dtype=np.float64)
    if half_life <= 0:
        raise ValueError(f"half_life must be > 0, got {half_life}")
    obs = ~np.isnan(r)
    lam = 0.5 ** (1.0 / half_life)
    num = lfilter([1.0], [1.0, -lam], np.where(obs, r * r, 0.0), axis=0)
    den = lfilter([1.0], [1.0, -lam], obs.astype(np.float64), axis=0)
    with np.errstate(invalid="ignore", divide="ignore"):
        sig = np.sqrt(num / den)
    sig[np.cumsum(obs, axis=0) < min_obs] = np.nan
    return sig


def dollar_adv(close: npt.ArrayLike, volume: npt.ArrayLike, window: int = ADV_WINDOW) -> FloatArray:
    """Trailing mean raw dollar volume ``close × volume`` over the ``window`` sessions ending at each row.

    Mean over observed sessions inside the window; NaN until ``window`` observations exist since
    listing, or when the window holds none. Rows ``≤ t`` only (PIT).
    """
    dv = np.asarray(close, dtype=np.float64) * np.asarray(volume, dtype=np.float64)
    obs = ~np.isnan(dv)
    cs = np.vstack([np.zeros((1, dv.shape[1])), np.cumsum(np.where(obs, dv, 0.0), axis=0)])
    cn = np.vstack([np.zeros((1, dv.shape[1])), np.cumsum(obs, axis=0)])
    hi = np.arange(1, dv.shape[0] + 1)
    lo = np.maximum(hi - window, 0)
    s, n = cs[hi] - cs[lo], cn[hi] - cn[lo]
    with np.errstate(invalid="ignore", divide="ignore"):
        out = s / n
    out[(cn[hi] < window) | (n == 0)] = np.nan
    return out


def overnight_returns(open_: npt.ArrayLike, close: npt.ArrayLike, dividend: npt.ArrayLike,
                      split_factor: npt.ArrayLike) -> FloatArray:
    """``1 + ON_t = (O_t s_t + D_t) / C_{t−1}`` on the Spec 01 total-return basis (raw fields).

    Split and ex-dividend effects happen before the open, so ``(1 + ON_t)(1 + ID_t) = 1 + R_t`` with
    ``1 + ID_t = (C_t s_t + D_t)/(O_t s_t + D_t)``. Row 0 is NaN.
    """
    o = np.asarray(open_, dtype=np.float64)
    c = np.asarray(close, dtype=np.float64)
    d = np.asarray(dividend, dtype=np.float64)
    s = np.asarray(split_factor, dtype=np.float64)
    out = np.full(o.shape, np.nan)
    with np.errstate(invalid="ignore", divide="ignore"):
        out[1:] = (o[1:] * s[1:] + d[1:]) / c[:-1] - 1.0
    out[~np.isfinite(out) | (o <= 0)] = np.nan
    return out


def rows_at(sessions: npt.ArrayLike, dates: npt.ArrayLike) -> np.ndarray:
    """Row of each date in the session calendar (exact match required)."""
    s = np.asarray(sessions).astype("datetime64[D]")
    d = np.asarray(dates).astype("datetime64[D]")
    pos = np.searchsorted(s, d)
    if np.any(pos >= s.shape[0]) or np.any(s[np.minimum(pos, s.shape[0] - 1)] != d):
        raise ValueError("dates not on the session calendar")
    return pos


# ------------------------------------------------------------------ cost model (§8.1)


class CostModel(BaseModel):
    """Friction parameters (Spec 11 §8). ``linear_bps`` per side: uniform float or per-asset mapping."""

    model_config = ConfigDict(frozen=True)

    linear_bps: float | dict[str, float] = 0.0
    regime_mult: tuple[float, float, float] | None = None
    kappa: float = 0.0
    impact_y: float = 0.0
    aum: float | None = None

    @field_validator("kappa", "impact_y")
    @classmethod
    def _nonneg(cls, v: float) -> float:
        if v < 0:
            raise ValueError("friction parameters must be ≥ 0")
        return v

    def linear_vector(self, assets: Sequence[str]) -> FloatArray:
        if isinstance(self.linear_bps, Mapping):
            missing = [a for a in assets if a not in self.linear_bps]
            if missing:
                raise ValueError(f"no linear cost for {missing}")
            v = np.array([self.linear_bps[a] for a in assets], dtype=np.float64)
        else:
            v = np.full(len(assets), float(self.linear_bps))
        if np.any(v < 0):
            raise ValueError("linear costs must be ≥ 0")
        return v * BPS


def trades(res: ReplayResult, schedule: WeightSchedule) -> FloatArray:
    """``(K × N)`` traded weights: ``Δw_0 = w_0``, ``Δw_k = w_k − w̃_{f_k}`` (needs ``keep_drift=True``)."""
    if res.drift_weights is None:
        raise ValueError("replay with keep_drift=True to compute trades")
    keep = np.isin(schedule.dates, res.decision_dates)
    w = schedule.weights[keep]
    if w.shape[0] != res.decision_dates.shape[0]:
        raise ValueError("schedule and replay decisions disagree")
    rows = rows_at(res.dates, res.fill_dates[1:])
    dw = w.copy()
    dw[1:] = w[1:] - res.drift_weights[rows]
    return dw


def fill_costs(delta_w: npt.ArrayLike, model: CostModel, assets: Sequence[str], *,
               sigma: npt.ArrayLike | None = None, adv: npt.ArrayLike | None = None,
               regime: npt.ArrayLike | None = None) -> FloatArray:
    """``(K × 3)`` cost components (L, V, I) per fill, as fractions of wealth.

    ``sigma``, ``adv`` are ``(K × N)`` values at the decision dates; ``regime`` ``(K,)`` state index
    (``−1`` = unknown → multiplier 1). Raises ``DataIntegrityError`` if a traded asset lacks a needed input.
    """
    dw = np.abs(np.asarray(delta_w, dtype=np.float64))
    k_n = dw.shape[0]
    traded = dw > 0.0
    out = np.zeros((k_n, 3))
    mult = np.ones(k_n)
    if model.regime_mult is not None:
        if regime is None:
            raise ValueError("regime_mult needs regime labels")
        lab = np.asarray(regime, dtype=np.int64)
        mult = np.where(lab >= 0, np.asarray(model.regime_mult)[np.clip(lab, 0, 2)], 1.0)
    out[:, 0] = (dw @ model.linear_vector(assets)) * mult

    def need(name: str, v: npt.ArrayLike | None) -> FloatArray:
        if v is None:
            raise ValueError(f"{name} is required for this cost model")
        a = np.asarray(v, dtype=np.float64)
        if np.any(traded & ~np.isfinite(a)):
            k, i = np.argwhere(traded & ~np.isfinite(a))[0]
            raise DataIntegrityError(f"traded asset {assets[i]} has no {name} at fill {k}")
        return np.where(traded, a, 0.0)

    if model.kappa > 0.0 or model.impact_y > 0.0:
        sig = need("sigma", sigma)
        out[:, 1] = model.kappa * (dw * sig).sum(1)
        if model.impact_y > 0.0:
            if model.aum is None or model.aum <= 0:
                raise ValueError("impact needs aum > 0")
            a = need("adv", adv)
            with np.errstate(invalid="ignore", divide="ignore"):
                part = np.where(traded, dw * model.aum / np.where(traded, a, 1.0), 0.0)
            out[:, 2] = model.impact_y * (dw * sig * np.sqrt(part)).sum(1)
    return out


def apply_fill_costs(res: ReplayResult, costs: npt.ArrayLike) -> FloatArray:
    """Net daily returns with ``costs[k]`` paid at fill ``k`` (``k = 0`` on the first return, Spec 10 T4)."""
    c = np.asarray(costs, dtype=np.float64)
    if c.ndim == 2:
        c = c.sum(1)
    if c.shape != res.decision_dates.shape:
        raise ValueError("one cost per decision is required")
    per = np.zeros(res.gross.shape[0])
    per[rows_at(res.dates, res.fill_dates[1:])] = c[1:]
    per[0] += c[0]
    return apply_cost(res.gross, per)


def break_even(gap: Callable[[float], float], lo: float = 0.0, hi: float = 500.0) -> float:
    """Root of ``gap(c)`` on ``[lo, hi]`` (bp) by Brent's method (Spec 11 §8.5).

    NaN if ``gap(lo) ≤ 0`` (already behind at zero cost) or non-finite; ``+inf`` if ``gap(hi) > 0``.
    """
    g0 = float(gap(lo))
    if not np.isfinite(g0) or g0 <= 0.0:
        return float("nan")
    g1 = float(gap(hi))
    if g1 > 0.0:
        return float("inf")
    return float(brentq(gap, lo, hi, xtol=1e-8))


# ------------------------------------------------------------------ open-of-t+1 (§8.6)


class PseudoGrid(BaseModel):
    """Sessions with each fill day split into an open (overnight) and a close (intraday) pseudo-session."""

    model_config = ConfigDict(frozen=True, arbitrary_types_allowed=True)

    dates: np.ndarray  # (T*,) pseudo dates (consecutive days from PSEUDO_EPOCH)
    returns: np.ndarray  # (T*, N)
    origin: np.ndarray  # (T*,) original session row
    open_row: np.ndarray  # (T,) pseudo row of the open leg of each session (= its only row if not split)


def split_fill_days(sessions: npt.ArrayLike, returns: npt.ArrayLike, overnight: npt.ArrayLike,
                    fill_rows: npt.ArrayLike) -> PseudoGrid:
    """Split the sessions in ``fill_rows`` into overnight and intraday legs (§8.6)."""
    r = np.asarray(returns, dtype=np.float64)
    on = np.asarray(overnight, dtype=np.float64)
    t_n = r.shape[0]
    split = np.zeros(t_n, dtype=bool)
    split[np.asarray(fill_rows, dtype=np.int64)] = True
    reps = 1 + split.astype(np.int64)
    origin = np.repeat(np.arange(t_n), reps)
    first = np.r_[0, np.cumsum(reps)[:-1]]
    out = r[origin].copy()
    a = first[split]  # open leg rows
    on_s = on[split]
    with np.errstate(invalid="ignore", divide="ignore"):
        intraday = (1.0 + r[split]) / (1.0 + on_s) - 1.0
    # No usable open (NaN overnight) makes both legs unknown; a held asset then raises in replay.
    out[a] = on_s
    out[a + 1] = np.where(np.isnan(on_s), np.nan, intraday)
    dates = PSEUDO_EPOCH + np.arange(origin.shape[0]).astype("timedelta64[D]")
    return PseudoGrid(dates=dates, returns=out, origin=origin, open_row=first)


def open_schedule(schedule: WeightSchedule, sessions: npt.ArrayLike, grid: PseudoGrid) -> WeightSchedule:
    """Schedule on the pseudo grid: decision ``t_k`` mapped to the open leg of ``f_k = t_k + 1``.

    Replayed with ``execution="close_t"``, the fill happens at the open of ``f_k`` and the first return
    of ``w_k`` is the intraday leg. Decisions without a next session are dropped.
    """
    pos = rows_at(sessions, schedule.dates) + 1
    keep = pos < grid.open_row.shape[0]
    return WeightSchedule(label=schedule.label, dates=grid.dates[grid.open_row[pos[keep]]], assets=schedule.assets,
                          weights=schedule.weights[keep])


def compound_to_sessions(grid: PseudoGrid, pseudo_dates: npt.ArrayLike, r: npt.ArrayLike,
                         sessions: npt.ArrayLike) -> tuple[np.ndarray, FloatArray]:
    """Compound pseudo-session returns back to sessions: ``Π(1 + r) − 1`` per original session."""
    pr = rows_at(grid.dates, pseudo_dates)
    org = grid.origin[pr]
    starts = np.r_[0, np.flatnonzero(np.diff(org)) + 1]
    out = np.multiply.reduceat(1.0 + np.asarray(r, dtype=np.float64), starts) - 1.0
    return np.asarray(sessions).astype("datetime64[D]")[org[starts]], out


__all__ = [
    "CostModel",
    "PseudoGrid",
    "apply_fill_costs",
    "break_even",
    "compound_to_sessions",
    "dollar_adv",
    "ewma_vol",
    "fill_costs",
    "open_schedule",
    "overnight_returns",
    "rows_at",
    "split_fill_days",
    "trades",
]
