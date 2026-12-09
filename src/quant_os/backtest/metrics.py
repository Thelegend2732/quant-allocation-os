"""Realized performance metrics (Spec 10 §7). Pure, vectorized.

Daily statistics follow Spec 00 §2 (`A = 252`, geometric CAGR, `SR = √252·mean/std` of
excess returns). Monthly statistics use the compounded returns of **complete** holding
periods only (A1): the partial final period never enters skewness, VaR/CVaR or hit rate.
"""

from __future__ import annotations

import warnings
from typing import Any

import numpy as np
import numpy.typing as npt
from scipy import stats

from quant_os.core.constants import ROLLING_WINDOW, TRADING_DAYS
from quant_os.core.errors import NumericalWarning

FloatArray = npt.NDArray[np.float64]
ANN = float(TRADING_DAYS)
STD_FLOOR = 1e-14


def _arr(x: npt.ArrayLike) -> FloatArray:
    a = np.asarray(x, dtype=np.float64)
    if a.ndim != 1:
        raise ValueError("expected a 1-D return series")
    if not np.all(np.isfinite(a)):
        raise ValueError("return series contains NaN/inf")
    return a


def wealth(r: npt.ArrayLike) -> FloatArray:
    """``V_d = Π_{s≤d}(1 + r_s)``."""
    return np.cumprod(1.0 + _arr(r))


def cagr(r: npt.ArrayLike) -> float:
    """``V_T^{252/T} − 1`` (Spec 00 §2)."""
    a = _arr(r)
    if a.size == 0:
        return float("nan")
    return float(np.exp(np.log1p(a).sum() * ANN / a.size) - 1.0)


def ann_vol(r: npt.ArrayLike) -> float:
    a = _arr(r)
    return float(np.std(a, ddof=1) * np.sqrt(ANN)) if a.size > 1 else float("nan")


def _ratio(num: float, den: float, what: str) -> float:
    if not np.isfinite(den) or den <= STD_FLOOR:
        warnings.warn(f"{what}: zero dispersion, ratio undefined", NumericalWarning, stacklevel=3)
        return float("nan")
    return num / den


def sharpe(r: npt.ArrayLike, rf: npt.ArrayLike | float = 0.0) -> float:
    """``√252 · mean(r − r_f) / std(r − r_f)`` (ddof 1)."""
    x = _arr(r) - np.asarray(rf, dtype=np.float64)
    if x.size < 2:
        return float("nan")
    return _ratio(float(x.mean()) * np.sqrt(ANN), float(x.std(ddof=1)), "Sharpe")


def sortino(r: npt.ArrayLike, rf: npt.ArrayLike | float = 0.0) -> float:
    """``√252 · mean(r − r_f) / √mean(min(r − r_f, 0)²)`` (target = r_f, full-sample denominator)."""
    x = _arr(r) - np.asarray(rf, dtype=np.float64)
    dd = float(np.sqrt(np.mean(np.minimum(x, 0.0) ** 2)))
    return _ratio(float(x.mean()) * np.sqrt(ANN), dd, "Sortino")


def drawdown(r: npt.ArrayLike) -> FloatArray:
    """``1 − V_d / max_{s≤d} V_s`` with the running peak including the starting wealth 1."""
    v = wealth(r)
    peak = np.maximum.accumulate(np.maximum(v, 1.0))
    return 1.0 - v / peak


def drawdown_stats(r: npt.ArrayLike) -> dict[str, Any]:
    """Max drawdown and durations (sessions).

    ``mdd``; ``mdd_peak_to_trough`` and ``mdd_recovery`` (sessions from trough back to the
    previous peak, NaN if unrecovered) of the deepest drawdown; ``longest_peak_to_trough``
    over all underwater spells; ``longest_underwater`` (peak to recovery, or to the end of
    the sample); ``underwater_at_end``.
    """
    a = _arr(r)
    dd = drawdown(a)
    out: dict[str, Any] = {"mdd": float(dd.max()) if dd.size else 0.0}
    under = dd > 0.0
    if not under.any():
        out.update(mdd_peak_to_trough=0, mdd_recovery=0, longest_peak_to_trough=0, longest_underwater=0,
                   underwater_at_end=False)
        return out
    edges = np.diff(np.concatenate([[0], under.astype(np.int8), [0]]))
    starts, ends = np.flatnonzero(edges == 1), np.flatnonzero(edges == -1)  # spell = [start, end)
    spell = np.cumsum(edges[:-1] == 1) - 1  # spell id for underwater rows
    rows = np.flatnonzero(under)
    sid = spell[rows]
    order = np.lexsort((-dd[rows], sid))  # deepest row first inside each spell
    first_of = np.concatenate([[True], sid[order][1:] != sid[order][:-1]])
    trough = rows[order][first_of]  # one trough per spell
    p2t = trough - starts + 1  # sessions from the last peak to the trough
    length = ends - starts  # underwater sessions (recovery session excluded)
    k = int(np.argmax(dd))
    j = int(spell[k])
    recovered = ends[j] < a.size
    out.update(
        mdd_peak_to_trough=int(k - starts[j] + 1),
        mdd_recovery=int(ends[j] - k) if recovered else float("nan"),
        longest_peak_to_trough=int(p2t.max()),
        longest_underwater=int(length.max()),
        underwater_at_end=bool(under[-1]),
    )
    return out


def calmar(r: npt.ArrayLike) -> float:
    m = float(drawdown(r).max())
    return _ratio(cagr(r), m, "Calmar")


def period_returns(r: npt.ArrayLike, segment: npt.ArrayLike) -> FloatArray:
    """Compounded return of each segment id (``0..max``) via ``bincount`` of ``log1p``."""
    a = _arr(r)
    s = np.asarray(segment, dtype=np.int64)
    return np.expm1(np.bincount(s, weights=np.log1p(a), minlength=int(s.max()) + 1))


def segment_max_drawdown(r: npt.ArrayLike, segment: npt.ArrayLike) -> FloatArray:
    """Max drawdown inside each segment (wealth restarts at 1 at each segment start), vectorized.

    Segment ids must be non-decreasing. The running peak is reset per segment by adding an
    offset that grows with the segment id, so one ``maximum.accumulate`` serves all segments.
    """
    a = _arr(r)
    s = np.asarray(segment, dtype=np.int64)
    if a.size == 0:
        return np.zeros(0)
    if np.any(np.diff(s) < 0):
        raise ValueError("segment ids must be non-decreasing")
    lg = np.log1p(a)
    cs = np.cumsum(lg)
    first = np.concatenate([[True], s[1:] != s[:-1]])
    start_row = np.maximum.accumulate(np.where(first, np.arange(a.size), 0))  # forward-fill segment starts
    start_level = (cs - lg)[start_row]  # log wealth before each segment
    level = cs - start_level  # log wealth within the segment, 0 at its start
    span = float(np.abs(level).max()) + 1.0
    off = (s - s[0]).astype(np.float64) * 4.0 * span
    peak = np.maximum.accumulate(np.maximum(level, 0.0) + off) - off
    dd = 1.0 - np.exp(level - peak)
    out = np.zeros(int(s.max()) + 1)
    np.maximum.at(out, s, dd)
    return out


def monthly_stats(monthly: npt.ArrayLike, alpha: float = 0.95) -> dict[str, float]:
    """Skewness, excess kurtosis (bias-corrected), historical VaR/CVaR and hit rate of complete periods."""
    m = _arr(monthly)
    if m.size < 4:
        nan = float("nan")
        return {"skew_m": nan, "kurt_m": nan, "var95_m": nan, "cvar95_m": nan, "hit_rate": nan, "months": m.size}
    q = float(np.quantile(m, 1.0 - alpha))
    return {
        "skew_m": float(stats.skew(m, bias=False)),
        "kurt_m": float(stats.kurtosis(m, bias=False)),
        "var95_m": -q,
        "cvar95_m": float(-m[m <= q].mean()),
        "hit_rate": float((m > 0).mean()),
        "months": int(m.size),
    }


def active_stats(r: npt.ArrayLike, r_base: npt.ArrayLike) -> dict[str, float]:
    """Tracking error and information ratio of ``r − r_base`` (annualized)."""
    x = _arr(r) - _arr(r_base)
    te = float(x.std(ddof=1) * np.sqrt(ANN))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", NumericalWarning)
        ir = _ratio(float(x.mean()) * ANN, te, "IR")
    return {"te": te, "ir": ir, "active_return": float(x.mean() * ANN)}


def rolling_sharpe_vol(r: npt.ArrayLike, rf: npt.ArrayLike | float = 0.0,
                       window: int = ROLLING_WINDOW) -> tuple[FloatArray, FloatArray]:
    """Trailing ``window``-session Sharpe and vol (cumulative sums; NaN until the window fills)."""
    x = _arr(r) - np.broadcast_to(np.asarray(rf, dtype=np.float64), np.shape(r))
    raw = _arr(r)
    sr, vol = np.full(x.size, np.nan), np.full(x.size, np.nan)
    if x.size < window:
        return sr, vol

    def mstd(y: FloatArray) -> tuple[FloatArray, FloatArray]:
        c1 = np.concatenate([[0.0], np.cumsum(y)])
        c2 = np.concatenate([[0.0], np.cumsum(y * y)])
        s1, s2 = c1[window:] - c1[:-window], c2[window:] - c2[:-window]
        mean = s1 / window
        var = np.maximum((s2 - window * mean**2) / (window - 1), 0.0)
        return mean, np.sqrt(var)

    m, s = mstd(x)
    _, s_raw = mstd(raw)
    with np.errstate(divide="ignore", invalid="ignore"):
        sr[window - 1:] = np.where(s > STD_FLOOR, m / s * np.sqrt(ANN), np.nan)
    vol[window - 1:] = s_raw * np.sqrt(ANN)
    return sr, vol


def performance_summary(r: npt.ArrayLike, rf: npt.ArrayLike, cash: npt.ArrayLike, segment: npt.ArrayLike,
                        complete: npt.ArrayLike, turnover: npt.ArrayLike) -> dict[str, Any]:
    """Every §7 metric of one daily return series.

    ``rf`` (DTB3) and ``cash`` (SHY) are aligned daily series; ``segment`` maps sessions to
    holding periods and ``complete`` flags complete periods (A1); ``turnover`` is the realized
    one-way turnover per period (NaN for the initial purchase).
    """
    a, f, c = _arr(r), _arr(rf), _arr(cash)
    seg = np.asarray(segment, dtype=np.int64)
    comp = np.asarray(complete, dtype=bool)
    per = period_returns(a, seg)
    used = np.unique(seg)
    monthly = per[used][comp[used]]
    dd = drawdown_stats(a)
    g = cagr(a)
    to = np.asarray(turnover, dtype=np.float64)
    to = to[used][np.isfinite(to[used])]
    out: dict[str, Any] = {
        "start": None, "end": None, "sessions": int(a.size),
        "cagr": g, "excess_cagr_rf": g - cagr(f), "excess_cagr_shy": g - cagr(c),
        "vol": ann_vol(a), "sharpe": sharpe(a, f), "sharpe_vs_shy": sharpe(a, c), "sortino": sortino(a, f),
        "mdd": dd["mdd"], "calmar": calmar(a),
        "mdd_peak_to_trough": dd["mdd_peak_to_trough"], "mdd_recovery": dd["mdd_recovery"],
        "longest_underwater": dd["longest_underwater"], "underwater_at_end": dd["underwater_at_end"],
        "turnover_m": float(to.mean()) if to.size else float("nan"),
        "turnover_ann": float(12.0 * to.mean()) if to.size else float("nan"),
    }
    out.update(monthly_stats(monthly))
    return out
