"""Historical stress replay of fixed weights through an episode (Spec 09 §4.2–§4.3). Pure.

Buy-and-hold from ``w`` at the peak close: ``V_s = Σ_i w_i Π_{u≤s}(1 + r_{i,u})``; the
asset contributions ``c_i = w_i(Π_u(1 + r_{i,u}) − 1)`` sum exactly to ``V_T − 1``.
A constant-mix (daily rebalanced) replay is reported as a sensitivity (Q8).
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Literal

import numpy as np
import numpy.typing as npt
from pydantic import BaseModel, ConfigDict

from quant_os.core.constants import TRADING_DAYS
from quant_os.core.errors import DataIntegrityError, InsufficientDataError
from quant_os.simulation.episodes import ResolvedEpisode

FloatArray = npt.NDArray[np.float64]
Coverage = Literal["cash_proxy", "exclude", "strict"]


class StressResult(BaseModel):
    """Replay of one portfolio through one episode."""

    model_config = ConfigDict(frozen=True, arbitrary_types_allowed=True)
    episode: str
    label: str
    assets: tuple[str, ...]
    n_sessions: int
    cum_return: float
    max_drawdown: float  # ≥ 0
    worst_day: float
    worst_5d: float
    days_to_trough: int
    realized_vol: float  # annualized, daily buy-and-hold portfolio returns
    contributions: np.ndarray  # (N,) sum = cum_return
    coverage: float  # Σ w_i · share of sessions with a return for i
    uncovered: tuple[str, ...]
    cm_cum_return: float  # constant-mix sensitivity
    cm_max_drawdown: float
    path: np.ndarray  # (T_e + 1,) buy-and-hold value, V_0 = 1


def path_metrics(v: FloatArray) -> tuple[float, float, float, float, int]:
    """``(cum, max_dd, worst_day, worst_5d, argmin)`` of a value path with ``v[0] = 1``."""
    dd = 1.0 - v / np.maximum.accumulate(v)
    day = v[1:] / v[:-1] - 1.0
    k = min(5, v.shape[0] - 1)
    wk = v[k:] / v[:-k] - 1.0
    return float(v[-1] - 1.0), float(dd.max()), float(day.min()), float(wk.min()), int(np.argmin(v))


def stress_replay(w: npt.ArrayLike, assets: Sequence[str], episode: ResolvedEpisode, sessions: npt.ArrayLike,
                  returns: npt.ArrayLike, *, coverage: Coverage = "cash_proxy", cash: str = "SHY",
                  label: str = "") -> StressResult:
    """Buy-and-hold replay of ``w`` over ``episode`` (§4.3).

    Parameters
    ----------
    w : array (N,)
        Weights, ``w ≥ 0``, ``Σw = 1``.
    assets : sequence of str
        Column names of ``returns``.
    episode : ResolvedEpisode
        Window ``(peak, trough]``.
    sessions, returns : arrays (T,), (T, N)
        Calendar and daily simple returns (NaN before listing).
    coverage : {"cash_proxy", "exclude", "strict"}
        Treatment of a held asset without return before its listing (Q3): earn ``cash``'s
        return until the first return; renormalize over covered assets; or raise.

    Raises
    ------
    DataIntegrityError
        Interior NaN of a held asset after its first return in the window, or ``strict``
        with an uncovered held asset.
    """
    ww = np.asarray(w, dtype=np.float64)
    s = np.asarray(sessions).astype("datetime64[D]")
    r_all = np.asarray(returns, dtype=np.float64)
    names = tuple(assets)
    if ww.shape != (len(names),) or r_all.shape != (s.shape[0], len(names)):
        raise ValueError("w, assets and returns disagree in shape")
    if np.any(ww < -1e-12) or not np.isclose(ww.sum(), 1.0, atol=1e-8):
        raise ValueError("weights must be non-negative and sum to 1")
    m = (s > np.datetime64(episode.peak)) & (s <= np.datetime64(episode.trough))
    r = r_all[m]
    t_e = r.shape[0]
    if t_e == 0:
        raise InsufficientDataError(f"{episode.key}: no session in the window")
    ok = np.isfinite(r)
    held = ww > 0.0
    share = ok.mean(axis=0)
    unc = tuple(a for a, h, c in zip(names, held, share, strict=True) if h and c < 1.0)
    cov_metric = float(ww @ share)
    first = np.where(ok.any(axis=0), np.argmax(ok, axis=0), t_e)
    rows = np.arange(t_e)[:, None]
    pre = rows < first[None, :]  # before the asset's first return in the window
    interior = ~ok & ~pre
    if np.any(interior[:, held]):
        raise DataIntegrityError(f"{episode.key}: interior NaN of a held asset inside the window")
    if unc and coverage == "strict":
        raise DataIntegrityError(f"{episode.key}: held assets not covered: {unc}")
    if coverage == "exclude" and unc:
        keep = np.array([a not in unc for a in names])
        ww = np.where(keep, ww, 0.0)
        ww = ww / ww.sum()
        r = np.where(keep[None, :], r, 0.0)
    elif unc:
        if cash not in names:
            raise ValueError(f"cash proxy {cash} not in assets")
        rc = r[:, names.index(cash)]
        if not np.isfinite(rc).all():
            raise DataIntegrityError(f"{episode.key}: cash proxy {cash} has NaN in the window")
        r = np.where(pre, rc[:, None], r)
    r = np.where(held[None, :], r, np.nan_to_num(r))  # unheld NaN columns are irrelevant (w_i = 0)
    g = np.cumprod(1.0 + r, axis=0)
    v = np.concatenate([[1.0], g @ ww])
    cum, mdd, wd, w5, tr = path_metrics(v)
    contrib = ww * (g[-1] - 1.0)
    daily = v[1:] / v[:-1] - 1.0
    vol = float(daily.std(ddof=1) * np.sqrt(TRADING_DAYS)) if t_e > 1 else float("nan")
    vcm = np.concatenate([[1.0], np.cumprod(1.0 + r @ ww)])
    cm = path_metrics(vcm)
    return StressResult(episode=episode.key, label=label, assets=names, n_sessions=t_e, cum_return=cum,
                        max_drawdown=mdd, worst_day=wd, worst_5d=w5, days_to_trough=tr, realized_vol=vol,
                        contributions=contrib, coverage=cov_metric, uncovered=unc, cm_cum_return=cm[0],
                        cm_max_drawdown=cm[1], path=v)
