"""Multi-horizon VaR / ES from simulated paths, weighted tail estimator and VaR/ES backtests
(Spec 09 §8). Pure.

Buy-and-hold portfolio return over ``h`` sessions ``R_h = wᵀ(exp(Σ_{s≤h} ℓ_s) − 1)``, loss
``L_h = −R_h`` (Spec 05 convention, positive = loss). No ``√h`` scaling.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import numpy.typing as npt
from pydantic import BaseModel, ConfigDict
from scipy import stats

from quant_os.core.constants import MC_ALPHAS, MC_HORIZONS
from quant_os.risk.evaluation import kupiec_pof
from quant_os.risk.tail import _mc_se, component_es, historical_var_es
from quant_os.simulation.regime_mc import MCPaths

FloatArray = npt.NDArray[np.float64]
BoolArray = npt.NDArray[np.bool_]


class HorizonRisk(BaseModel):
    """VaR / ES of one portfolio at one horizon and level."""

    model_config = ConfigDict(frozen=True, arbitrary_types_allowed=True)
    label: str
    kernel: str
    h: int
    alpha: float
    var: float
    es: float
    es_se: float
    component_es: np.ndarray  # (N,), sums to es
    n_paths: int


def horizon_losses(paths: MCPaths, w: npt.ArrayLike, h: int) -> FloatArray:
    """``(M,)`` buy-and-hold losses over the first ``h`` simulated sessions."""
    return -(paths.simple_horizon(h) @ np.asarray(w, dtype=np.float64))


def horizon_risk(paths: MCPaths, w: npt.ArrayLike, *, horizons: Sequence[int] = MC_HORIZONS,
                 alphas: Sequence[float] = MC_ALPHAS, label: str = "") -> list[HorizonRisk]:
    """VaR / ES with batch-means MC standard error and Euler component ES (§8.1)."""
    ww = np.asarray(w, dtype=np.float64)
    out: list[HorizonRisk] = []
    for h in horizons:  # ≤ 4 horizons × 2 levels (non-temporal)
        sim = paths.simple_horizon(h)
        loss = -(sim @ ww)
        for a in alphas:
            ve = historical_var_es(loss, a, kind="losses")
            out.append(HorizonRisk(label=label, kernel=paths.kernel, h=h, alpha=a, var=ve.var, es=ve.es,
                                   es_se=_mc_se(loss, a), component_es=component_es(sim, ww, a),
                                   n_paths=paths.n_paths))
    return out


def weighted_var_es(losses: npt.ArrayLike, probs: npt.ArrayLike, alpha: float) -> tuple[FloatArray, FloatArray]:
    """VaR / ES of discrete loss distributions (§8.3), vectorized over rows.

    ``losses`` ``(D, n)`` (or ``(n,)``), ``probs`` ``(n,)`` shared by all rows, ``Σπ = 1``. Sorted
    descending with cumulative tail mass ``Π_j``: ``VaR = ℓ_{j*}``, ``j* = min{j: Π_j > 1 − α}`` (equals Spec 05
    ``ℓ_(⌊m⌋+1)`` for equal weights);
    ``ES = (1/(1−α))[Σ_{j<j*} π_j ℓ_j + (1 − α − Π_{j*−1}) ℓ_{j*}]``.
    """
    lo = np.atleast_2d(np.asarray(losses, dtype=np.float64))
    p = np.asarray(probs, dtype=np.float64)
    if lo.shape[1] != p.shape[0] or np.any(p < 0) or not np.isclose(p.sum(), 1.0, atol=1e-9):
        raise ValueError("probs must be non-negative, sum to 1 and match losses")
    if not 0.0 < alpha < 1.0:
        raise ValueError("alpha must be in (0, 1)")
    tail = 1.0 - alpha
    order = np.argsort(-lo, axis=1, kind="stable")
    ls = np.take_along_axis(lo, order, axis=1)
    ps = p[order]
    cum = np.cumsum(ps, axis=1)
    j = np.minimum((cum <= tail + 1e-12).sum(axis=1), lo.shape[1] - 1)
    rows = np.arange(lo.shape[0])
    var = ls[rows, j]
    before = np.where(np.arange(lo.shape[1])[None, :] < j[:, None], ps * ls, 0.0).sum(axis=1)
    cum_before = cum[rows, j] - ps[rows, j]
    es = (before + (tail - cum_before) * var) / tail
    return var, es


class BacktestStats(BaseModel):
    """Exceedance and ES backtest statistics of one forecast series."""

    model_config = ConfigDict(frozen=True)
    n: int
    alpha: float
    n_exceed: int
    expected: float
    rate: float
    kupiec_lr: float
    kupiec_p: float
    ind_lr: float
    ind_p: float
    cc_lr: float
    cc_p: float
    z2: float
    z2_p: float  # one-sided P(Z2_null ≤ Z2_obs): small = ES under-estimated


def christoffersen(exceed: npt.ArrayLike) -> tuple[float, float]:
    """Christoffersen (1998) independence LR (first-order Markov vs iid), ``χ²₁``. ``(LR, p)``."""
    e = np.asarray(exceed, dtype=bool)
    if e.size < 2:
        return 0.0, 1.0
    prev, nxt = e[:-1], e[1:]
    n00 = float(np.sum(~prev & ~nxt))
    n01 = float(np.sum(~prev & nxt))
    n10 = float(np.sum(prev & ~nxt))
    n11 = float(np.sum(prev & nxt))

    def ll(k0: float, k1: float, p: float) -> float:
        out = 0.0
        if k0 > 0:
            out += k0 * np.log1p(-p) if p < 1.0 else -np.inf
        if k1 > 0:
            out += k1 * np.log(p) if p > 0.0 else -np.inf
        return out

    p01 = n01 / (n00 + n01) if n00 + n01 > 0 else 0.0
    p11 = n11 / (n10 + n11) if n10 + n11 > 0 else 0.0
    p1 = (n01 + n11) / (n00 + n01 + n10 + n11)
    lr = -2.0 * (ll(n00 + n10, n01 + n11, p1) - ll(n00, n01, p01) - ll(n10, n11, p11))
    lr = max(float(lr), 0.0)
    return lr, float(stats.chi2.sf(lr, 1))


def z2_statistic(losses: npt.ArrayLike, var: npt.ArrayLike, es: npt.ArrayLike, alpha: float) -> FloatArray | float:
    """Acerbi–Székely ``Z₂ = 1 − Σ_t L_t 1{L_t > VaR_t} / (T(1−α) ES_t)`` along the last axis."""
    lo = np.asarray(losses, dtype=np.float64)
    v = np.asarray(var, dtype=np.float64)
    e = np.asarray(es, dtype=np.float64)
    t = lo.shape[-1]
    val = 1.0 - np.sum(lo * (lo > v) / e, axis=-1) / (t * (1.0 - alpha))
    return val


def z2_null_sum(null_losses: npt.ArrayLike, var: npt.ArrayLike, es: npt.ArrayLike) -> FloatArray:
    """``(B,)`` partial sums ``Σ_t L_{b,t} 1{L_{b,t} > VaR_t} / ES_t`` of null draws ``(B, T)``.

    Additive over time blocks, so the backtest accumulates them month by month.
    """
    lo = np.asarray(null_losses, dtype=np.float64)
    v = np.asarray(var, dtype=np.float64)
    e = np.asarray(es, dtype=np.float64)
    return np.sum(lo * (lo > v) / e, axis=-1)


def backtest_stats(losses: npt.ArrayLike, var: npt.ArrayLike, es: npt.ArrayLike, alpha: float,
                   null_losses: npt.ArrayLike | None = None, *, null_sums: npt.ArrayLike | None = None
                   ) -> BacktestStats:
    """Kupiec POF, Christoffersen independence / conditional coverage and ``Z₂`` (§8.2).

    The ``Z₂`` null comes from ``null_losses`` ``(B, T)`` (realizations drawn from each forecast
    distribution) or from precomputed ``null_sums`` ``(B,)`` (:func:`z2_null_sum` accumulated).
    """
    lo = np.asarray(losses, dtype=np.float64)
    v = np.asarray(var, dtype=np.float64)
    e = np.asarray(es, dtype=np.float64)
    if not (lo.shape == v.shape == e.shape) or lo.ndim != 1:
        raise ValueError("losses, var and es must be 1-D of equal length")
    exc = lo > v
    x, n = int(exc.sum()), int(lo.size)
    klr, kp = kupiec_pof(x, n, alpha)
    ilr, ip = christoffersen(exc)
    cc = klr + ilr
    z2 = float(z2_statistic(lo, v, e, alpha))
    if null_sums is None:
        if null_losses is None:
            raise ValueError("give null_losses or null_sums")
        null_sums = z2_null_sum(null_losses, v[None, :], e[None, :])
    z_null = 1.0 - np.asarray(null_sums, dtype=np.float64) / (n * (1.0 - alpha))
    return BacktestStats(n=n, alpha=alpha, n_exceed=x, expected=n * (1.0 - alpha), rate=x / n, kupiec_lr=klr,
                         kupiec_p=kp, ind_lr=ilr, ind_p=ip, cc_lr=cc, cc_p=float(stats.chi2.sf(cc, 2)), z2=z2,
                         z2_p=float((np.sum(z_null <= z2) + 1) / (z_null.size + 1)))


def kupiec_power(n: int, alpha: float, *, size: float = 0.05, mult: float = 2.0, reps: int = 20_000,
                 seed: int = 0) -> float:
    """Power of the Kupiec test at ``size`` against an exceedance rate ``mult·(1−α)`` (binomial simulation)."""
    rng = np.random.default_rng(seed)
    p1 = min(mult * (1.0 - alpha), 1.0)
    x = rng.binomial(n, p1, size=reps)
    ux, inv = np.unique(x, return_inverse=True)
    pv = np.array([kupiec_pof(int(k), n, alpha)[1] for k in ux])  # loop over distinct counts (non-temporal)
    return float(np.mean(pv[inv] < size))


def overlapping_horizon_losses(simple_returns: npt.ArrayLike, w: npt.ArrayLike, h: int) -> FloatArray:
    """Buy-and-hold losses of ``w`` over every overlapping ``h``-session window of a complete panel."""
    r = np.asarray(simple_returns, dtype=np.float64)
    if not np.isfinite(r).all():
        raise ValueError("returns must be complete (finite)")
    lc = np.vstack([np.zeros((1, r.shape[1])), np.cumsum(np.log1p(r), axis=0)])
    g = np.expm1(lc[h:] - lc[:-h])
    return -(g @ np.asarray(w, dtype=np.float64))


def stressed_window(simple_returns: npt.ArrayLike, w: npt.ArrayLike, window: int, alpha: float) -> int:
    """Start index of the ``window``-session block with the largest 1-day historical ES of ``w``."""
    from numpy.lib.stride_tricks import sliding_window_view

    loss = -(np.asarray(simple_returns, dtype=np.float64) @ np.asarray(w, dtype=np.float64))
    if loss.shape[0] < window:
        raise ValueError("history shorter than the stressed window")
    blocks = sliding_window_view(loss, window)
    _, es = weighted_var_es(blocks, np.full(window, 1.0 / window), alpha)
    return int(np.argmax(es))
