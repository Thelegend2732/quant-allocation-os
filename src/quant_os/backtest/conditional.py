"""Conditional diagnostics (Spec 10 §9): PIT regimes, historical episodes, ex-ante calibration. Pure.

The regime of holding period ``H_k`` is fixed at its decision date ``t_k`` from the PIT
filtered probabilities ``p_{t_k|t_k}`` (Spec 08 §6.6): conditioning never looks ahead.
Per-regime and calibration statistics use complete holding periods only (A1).
"""

from __future__ import annotations

import datetime as dt
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
import numpy.typing as npt

from quant_os.backtest.metrics import (
    ANN,
    cagr,
    drawdown,
    drawdown_stats,
    period_returns,
    segment_max_drawdown,
    sharpe,
)
from quant_os.backtest.replay import ReplayResult
from quant_os.core.constants import MZ_MIN_CV

FloatArray = npt.NDArray[np.float64]


def regime_labels(decision_dates: npt.ArrayLike, regime_dates: npt.ArrayLike,
                  probs: npt.ArrayLike) -> npt.NDArray[np.int64]:
    """``argmax`` of the regime probabilities dated exactly ``t_k`` (−1 where no PIT row exists)."""
    d = np.asarray(decision_dates).astype("datetime64[D]")
    rd = np.asarray(regime_dates).astype("datetime64[D]")
    p = np.asarray(probs, dtype=np.float64)
    pos = np.searchsorted(rd, d)
    ok = (pos < rd.shape[0]) & (rd[np.minimum(pos, rd.shape[0] - 1)] == d)
    lab = np.full(d.shape[0], -1, dtype=np.int64)
    lab[ok] = p[pos[ok]].argmax(1)
    return lab


def regime_table(res: ReplayResult, rf: npt.ArrayLike, labels: npt.ArrayLike, names: Sequence[str],
                 cost_bps: float = 0.0) -> list[dict[str, Any]]:
    """Per-regime statistics of the complete holding periods (Spec 10 §9.1).

    ``labels[k]`` is the regime of ``H_k`` (indexed like ``res.decision_dates``). Returns per
    regime: months, arithmetic annualized mean (``12 · mean`` of period returns, labelled),
    geometric annualized return and MDD of the chained regime months, daily vol and Sharpe,
    worst month and mean within-month max drawdown.
    """
    r = res.returns(cost_bps)
    f = np.asarray(rf, dtype=np.float64)
    lab = np.asarray(labels, dtype=np.int64)
    per = period_returns(r, res.segment)
    seg_mdd = segment_max_drawdown(r, res.segment)
    seg_lab = lab[res.segment]
    seg_ok = res.complete[res.segment]
    rows: list[dict[str, Any]] = []
    for k, name in enumerate(names):  # K ≤ 4 regimes (non-temporal)
        day = (seg_lab == k) & seg_ok
        ks = np.unique(res.segment[day])
        months = per[ks]
        if ks.size == 0:
            rows.append({"regime": name, "months": 0})
            continue
        rd = r[day]
        within = seg_mdd[ks]
        rows.append({
            "regime": name, "months": int(ks.size),
            "mean_ann_arith": float(12.0 * months.mean()),
            "cagr_chained": float(np.prod(1.0 + months) ** (12.0 / ks.size) - 1.0),
            "vol": float(rd.std(ddof=1) * np.sqrt(ANN)) if rd.size > 1 else float("nan"),
            "sharpe": sharpe(rd, f[day]) if rd.size > 2 else float("nan"),
            "worst_month": float(months.min()),
            "mdd_chained": float(drawdown(rd).max()),
            "mdd_within_mean": float(within.mean()),
        })
    return rows


def episode_table(dates: npt.ArrayLike, r: npt.ArrayLike, episodes: Mapping[str, tuple[dt.date, dt.date]]
                  ) -> list[dict[str, Any]]:
    """Cumulative return, vol, MDD and worst day inside each calendar window (Spec 10 §9.2).

    Windows with no session of the series give a row with ``sessions = 0``.
    """
    d = np.asarray(dates).astype("datetime64[D]")
    a = np.asarray(r, dtype=np.float64)
    rows: list[dict[str, Any]] = []
    for name, (lo, hi) in episodes.items():  # four fixed windows (non-temporal)
        m = (d >= np.datetime64(lo, "D")) & (d <= np.datetime64(hi, "D"))
        if not m.any():
            rows.append({"episode": name, "sessions": 0})
            continue
        x = a[m]
        rows.append({"episode": name, "sessions": int(m.sum()), "first": str(d[m][0]), "last": str(d[m][-1]),
                     "cum_return": float(np.prod(1.0 + x) - 1.0),
                     "vol": float(x.std(ddof=1) * np.sqrt(ANN)) if x.size > 1 else float("nan"),
                     "mdd": float(drawdown(x).max()), "worst_day": float(x.min()),
                     "cagr": cagr(x) if x.size > 1 else float("nan")})
    return rows


def newey_west_ols(y: npt.ArrayLike, x: npt.ArrayLike, lag: int | None = None
                   ) -> tuple[FloatArray, FloatArray]:
    """OLS ``y = a + b x`` with Newey–West (Bartlett) standard errors; lag ``⌊4 (n/100)^{2/9}⌋``."""
    yy, xx = np.asarray(y, dtype=np.float64), np.asarray(x, dtype=np.float64)
    n = yy.size
    big_x = np.column_stack([np.ones(n), xx])
    xtx_inv = np.linalg.pinv(big_x.T @ big_x)  # pinv: a constant forecast makes X rank-deficient
    beta = xtx_inv @ big_x.T @ yy
    u = yy - big_x @ beta
    lag = int(np.floor(4 * (n / 100) ** (2 / 9))) if lag is None else lag
    xu = big_x * u[:, None]
    s = xu.T @ xu
    for j in range(1, min(lag, n - 1) + 1):  # kernel lags (≈ 4, non-temporal)
        g = xu[j:].T @ xu[:-j]
        s += (1 - j / (lag + 1)) * (g + g.T)
    cov = xtx_inv @ s @ xtx_inv
    return beta, np.sqrt(np.maximum(np.diag(cov), 0.0))


def calibration(res: ReplayResult, ex_ante_vol: npt.ArrayLike, vt_scale: npt.ArrayLike | None = None,
                target: float | None = None) -> dict[str, Any]:
    """Ex-ante vs realized volatility per complete holding period (Spec 10 §9.4).

    ``ex_ante_vol[k]`` annualized (``AllocationResult.ex_ante.vol_ann``), aligned with
    ``res.decision_dates``. Realized ``σ_k = √252 · std(R_d, d ∈ H_k)`` (gross).
    """
    sig_hat = np.asarray(ex_ante_vol, dtype=np.float64)
    seg = res.segment
    counts = np.bincount(seg, minlength=sig_hat.size)
    s1 = np.bincount(seg, weights=res.gross, minlength=sig_hat.size)
    s2 = np.bincount(seg, weights=res.gross**2, minlength=sig_hat.size)
    with np.errstate(divide="ignore", invalid="ignore"):
        var = (s2 - s1**2 / counts) / (counts - 1)
    real = np.sqrt(np.maximum(var, 0.0) * ANN)
    ok = res.complete & (counts > 2) & np.isfinite(sig_hat) & (sig_hat > 0)
    sh, rv = sig_hat[ok], real[ok]
    vfr = rv**2 / sh**2
    lv = np.log(vfr)
    x2 = sh**2
    cv = float(x2.std() / x2.mean()) if x2.size else float("nan")
    degenerate = not (np.isfinite(cv) and cv >= MZ_MIN_CV and x2.size > 3)
    if degenerate:  # forecast almost constant (e.g. a binding vol target): slope not identified
        beta = se = np.full(2, np.nan)
    else:
        beta, se = newey_west_ols(rv**2, x2)
    out: dict[str, Any] = {
        "months": int(ok.sum()),
        "ex_ante_median": float(np.median(sh)), "realized_median": float(np.median(rv)),
        "realized_full": float(res.gross.std(ddof=1) * np.sqrt(ANN)),
        "vfr_median": float(np.median(vfr)), "vfr_mean": float(vfr.mean()),
        "log_vfr_mean": float(lv.mean()), "log_vfr_se": float(_mean_se_nw(lv)),
        "share_realized_above": float((rv > sh).mean()),
        "ex_ante_var_cv": cv, "mz_degenerate": degenerate,
        "mz_alpha": float(beta[0]), "mz_beta": float(beta[1]), "mz_alpha_se": float(se[0]), "mz_beta_se": float(se[1]),
    }
    if vt_scale is not None:
        s = np.asarray(vt_scale, dtype=np.float64)[ok]
        bind = s < 1.0 - 1e-9
        out["vt_binding_share"] = float(bind.mean())
        out["realized_median_binding"] = float(np.median(rv[bind])) if bind.any() else float("nan")
        out["realized_median_free"] = float(np.median(rv[~bind])) if (~bind).any() else float("nan")
        out["vt_scale_median"] = float(np.median(s))
    if target is not None:
        out["target"] = target
    return out


def _mean_se_nw(x: FloatArray) -> float:
    """Newey–West standard error of a sample mean."""
    n = x.size
    if n < 3:
        return float("nan")
    u = x - x.mean()
    lag = int(np.floor(4 * (n / 100) ** (2 / 9)))
    s = u @ u / n
    for j in range(1, min(lag, n - 1) + 1):  # kernel lags (non-temporal)
        s += 2 * (1 - j / (lag + 1)) * (u[j:] @ u[:-j]) / n
    return float(np.sqrt(max(s, 0.0) / n))


def regime_label_agreement(a: npt.ArrayLike, b: npt.ArrayLike) -> float:
    """Share of decisions whose PIT regime label differs between two histories."""
    x, y = np.asarray(a), np.asarray(b)
    ok = (x >= 0) & (y >= 0)
    return float((x[ok] != y[ok]).mean()) if ok.any() else float("nan")


__all__ = ["calibration", "drawdown_stats", "episode_table", "newey_west_ols", "regime_label_agreement",
           "regime_labels", "regime_table"]
