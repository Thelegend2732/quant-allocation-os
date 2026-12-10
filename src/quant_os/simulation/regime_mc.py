"""Regime-switching Monte Carlo of daily log returns (Spec 09 §6–§7). Pure.

Monthly regime paths from ``q_{t+1|t}`` and ``A``; within a regime month, daily log returns
from one of three kernels:

* ``fhs``: GJR-GARCH variances driven by **whole-day** standardized residual vectors drawn
  from the regime's pool (synchronous resampling, P2);
* ``gaussian``: ``N(μ_k, Σ_k)``;
* ``copula``: t copula + semiparametric margins fitted on the regime pool of ``z``, rescaled
  by the simulated GARCH variance (McNeil & Frey 2000).

Paths are generated in blocks of ``MC_BLOCK`` with one ``SeedSequence`` child per block, so a
larger ``n_paths`` extends (never reshuffles) the first paths for ``fhs`` and ``gaussian``.
"""

from __future__ import annotations

import datetime as dt
import warnings
from collections.abc import Sequence
from typing import Literal

import numpy as np
import numpy.typing as npt
from pydantic import BaseModel, ConfigDict, Field, model_validator

from quant_os.core.constants import DEFAULT_SEED, MC_BLOCK, MC_H_MAX, MC_MIN_POOL, MC_MONTH_SESSIONS, MC_PATHS

KAPPA_MIN = 0.05  # floor on κ = E[z̃²1{z̃<0}] for the leverage recalibration
from quant_os.core.errors import InsufficientDataError, NumericalWarning
from quant_os.simulation.garch import GarchParams, simulate_variance

FloatArray = npt.NDArray[np.float64]
IntArray = npt.NDArray[np.int64]
Kernel = Literal["fhs", "gaussian", "copula"]
RegimeMode = Literal["predicted", "current", "none"]


class MCSpec(BaseModel):
    """Monte Carlo configuration (§10.1)."""

    model_config = ConfigDict(frozen=True)
    kernel: Kernel = "fhs"
    regime: RegimeMode = "predicted"
    n_paths: int = Field(default=MC_PATHS, ge=1)
    horizon: int = Field(default=MC_H_MAX, ge=1, le=MC_H_MAX)
    soft_pools: bool = False
    seed: int = DEFAULT_SEED


class ResidualPools(BaseModel):
    """Standardized residual cross-sections and their PIT regime labels (§6.2, §7.3)."""

    model_config = ConfigDict(frozen=True, arbitrary_types_allowed=True)
    assets: tuple[str, ...]
    dates: np.ndarray  # (n,) datetime64[D]
    z: np.ndarray  # (n, N) standardized residuals, complete-case days
    labels: np.ndarray  # (n,) int in [0, K)
    probs: np.ndarray  # (n, K) PIT filtered probabilities of each day's month (soft pools)
    n_states: int

    @model_validator(mode="after")
    def _check(self) -> ResidualPools:
        n = self.z.shape[0]
        if self.z.ndim != 2 or self.z.shape[1] != len(self.assets) or not np.isfinite(self.z).all():
            raise ValueError("z must be a finite (n, N) array")
        if self.labels.shape != (n,) or self.dates.shape != (n,) or self.probs.shape != (n, self.n_states):
            raise ValueError("labels / dates / probs disagree with z")
        if n == 0 or self.labels.min() < 0 or self.labels.max() >= self.n_states:
            raise ValueError("labels out of range")
        return self

    def counts(self) -> IntArray:
        return np.bincount(self.labels, minlength=self.n_states).astype(np.int64)


class MCPaths(BaseModel):
    """Simulated daily log returns."""

    model_config = ConfigDict(frozen=True, arbitrary_types_allowed=True)
    assets: tuple[str, ...]
    as_of: dt.date | None = None
    kernel: str
    regime: str
    log_returns: np.ndarray  # (M, h, N)
    states: np.ndarray  # (M, months)
    seed: int
    flags: tuple[str, ...] = ()

    @property
    def n_paths(self) -> int:
        return int(self.log_returns.shape[0])

    def simple_horizon(self, h: int) -> FloatArray:
        """``(M, N)`` cumulative simple asset returns over the first ``h`` sessions."""
        if not 1 <= h <= self.log_returns.shape[1]:
            raise ValueError(f"h must be in [1, {self.log_returns.shape[1]}] (E13)")
        return np.expm1(self.log_returns[:, :h, :].sum(axis=1))


def regime_inputs(mode: RegimeMode, filtered: npt.ArrayLike, predicted: npt.ArrayLike, transmat: npt.ArrayLike
                  ) -> tuple[FloatArray, FloatArray]:
    """``(q, A)`` for the regime mode: predicted (``q_{t+1|t}``, ``A``), current (frozen), none (K = 1)."""
    p = np.asarray(filtered, dtype=np.float64)
    q = np.asarray(predicted, dtype=np.float64)
    a = np.asarray(transmat, dtype=np.float64)
    if mode == "predicted":
        return q / q.sum(), a
    if mode == "current":
        e = np.zeros_like(p)
        e[int(np.argmax(p))] = 1.0
        return e, np.eye(p.shape[0])
    return np.ones(1), np.ones((1, 1))


def _cum(p: FloatArray) -> FloatArray:
    c = np.cumsum(p, axis=-1)
    c = c / c[..., -1:]
    c[..., -1] = 1.0
    return c


def simulate_regime_paths(q: npt.ArrayLike, transmat: npt.ArrayLike, n_months: int, uniforms: npt.ArrayLike
                          ) -> IntArray:
    """Monthly states ``(M, months)``: ``S_1 ~ q``, ``S_{m+1} ~ A[S_m]`` (§6.1).

    ``uniforms`` is ``(M, months)`` in ``[0, 1)``; zero-probability states are never drawn
    (E10). The loop runs over at most ``⌈63/21⌉ = 3`` simulated months (non-temporal).
    """
    qq = np.asarray(q, dtype=np.float64)
    a = np.asarray(transmat, dtype=np.float64)
    u = np.asarray(uniforms, dtype=np.float64)
    k = qq.shape[0]
    if a.shape != (k, k) or np.any(qq < 0) or not qq.sum() > 0:
        raise ValueError("q must be a non-negative (K,) vector and A (K, K)")
    if u.ndim != 2 or u.shape[1] != n_months:
        raise ValueError("uniforms must be (M, n_months)")
    cq = _cum(qq)
    ca = _cum(a)
    s = np.empty(u.shape, dtype=np.int64)
    s[:, 0] = np.minimum((u[:, :1] >= cq[None, :]).sum(axis=1), k - 1)
    for m in range(1, n_months):  # ≤ 3 simulated months (non-temporal, §6.1)
        s[:, m] = np.minimum((u[:, m:m + 1] >= ca[s[:, m - 1]]).sum(axis=1), k - 1)
    return s


def day_states(states: IntArray, h: int, month_sessions: int = MC_MONTH_SESSIONS) -> IntArray:
    """``(M, h)`` regime of each simulated session (month ``⌊d / month_sessions⌋``)."""
    return states[:, np.arange(h) // month_sessions]


def pool_index(pools: ResidualPools, *, soft: bool = False) -> tuple[list[IntArray], list[FloatArray | None], tuple[str, ...]]:
    """Rows of each regime pool (hard labels) or the whole pool with soft weights; fallback flags (E9)."""
    rows: list[IntArray] = []
    weights: list[FloatArray | None] = []
    flags: list[str] = []
    allrows = np.arange(pools.z.shape[0])
    for k in range(pools.n_states):  # K ≤ 4 regimes (non-temporal)
        if soft:
            wk = pools.probs[:, k]
            if wk.sum() <= 0:
                rows.append(allrows)
                weights.append(None)
                flags.append(f"regime {k}: zero soft weight, unconditional pool")
                continue
            rows.append(allrows)
            weights.append(wk / wk.sum())
            continue
        rk = np.flatnonzero(pools.labels == k)
        if rk.size < MC_MIN_POOL:
            warnings.warn(f"regime {k} pool has {rk.size} < {MC_MIN_POOL} days; unconditional pool used (E9)",
                          NumericalWarning, stacklevel=2)
            flags.append(f"regime {k}: pool {rk.size} < {MC_MIN_POOL}, unconditional")
            rk = allrows
        rows.append(rk)
        weights.append(None)
    return rows, weights, tuple(flags)


def pool_scales(pools: ResidualPools, rows: Sequence[IntArray], weights: Sequence[FloatArray | None]) -> FloatArray:
    """``(K, N)`` per-pool rescaling to unit second moment, ``1/√E_k[z²]`` (§7.3, P3).

    Keeps each pool's sign asymmetry and mean but removes its scale, so the effective GARCH
    persistence stays ``≈ α + γ/2 + β < 1`` in every regime (stationary 63-session paths);
    volatility comes from the GARCH path, dependence and tail shape from the regime pool.
    """
    out = np.empty((len(rows), pools.z.shape[1]))
    for k, (rk, wk) in enumerate(zip(rows, weights, strict=True)):  # K regimes (non-temporal)
        z2 = pools.z[rk] ** 2
        m2 = z2.mean(axis=0) if wk is None else wk @ z2
        out[k] = 1.0 / np.sqrt(np.maximum(m2, 1e-12))
    return out


def pool_kappa(pools: ResidualPools, rows: Sequence[IntArray], weights: Sequence[FloatArray | None],
               scales: FloatArray) -> FloatArray:
    """``(K, N)`` ``κ_k = E_k[z̃² 1{z̃ < 0}]`` of the rescaled pools (``1/2`` for symmetric residuals)."""
    out = np.empty(scales.shape)
    for k, (rk, wk) in enumerate(zip(rows, weights, strict=True)):  # K regimes (non-temporal)
        zt = pools.z[rk] * scales[k]
        x = zt ** 2 * (zt < 0)
        out[k] = x.mean(axis=0) if wk is None else wk @ x
    return np.maximum(out, KAPPA_MIN)


def leverage_by_pool(garch: Sequence[GarchParams], kappa: FloatArray) -> FloatArray:
    """``(K, N)`` simulation leverage ``γ'_{k,i} = γ_i·(1/2)/κ_{k,i}`` (§7.3, P3).

    With unit-second-moment pools the effective persistence ``α + γ'κ + β`` then equals the
    fitted ``π = α + γ/2 + β < 1`` in every regime, so simulated variance mean-reverts to
    ``σ̄² = ω/(1 − π)`` (the QMLE stationarity constraint assumes symmetric residuals).
    """
    g = np.array([x.gamma for x in garch])
    return g[None, :] * 0.5 / kappa


def effective_persistence(garch: Sequence[GarchParams], pools: ResidualPools) -> tuple[FloatArray, FloatArray]:
    """``(π_raw, π_sim)`` ``(K, N)``: ``α + γκ + β`` with the fitted ``γ`` and with ``γ'`` (reported, §7.1)."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", NumericalWarning)
        rows, wts, _ = pool_index(pools)
    kap = pool_kappa(pools, rows, wts, pool_scales(pools, rows, wts))
    a = np.array([x.alpha for x in garch])
    b = np.array([x.beta for x in garch])
    g = np.array([x.gamma for x in garch])
    return a + g * kap + b, a + leverage_by_pool(garch, kap) * kap + b


def draw_rows(day_state: IntArray, rows: Sequence[IntArray], weights: Sequence[FloatArray | None],
              u: FloatArray) -> IntArray:
    """Pool row for every simulated day: uniform (or weighted) draw within the day's regime pool."""
    out = np.empty(day_state.shape, dtype=np.int64)
    for k, (rk, wk) in enumerate(zip(rows, weights, strict=True)):  # K regimes (non-temporal)
        m = day_state == k
        if not m.any():
            continue
        if wk is None:
            j = np.minimum((u[m] * rk.size).astype(np.int64), rk.size - 1)
        else:
            j = np.minimum(np.searchsorted(_cum(wk), u[m], side="right"), rk.size - 1)
        out[m] = rk[j]
    return out


def _garch_arrays(garch: Sequence[GarchParams]) -> tuple[FloatArray, ...]:
    return tuple(np.array([getattr(g, f) for g in garch]) for f in ("mu", "omega", "alpha", "gamma", "beta"))


def simulate_paths(spec: MCSpec, *, assets: Sequence[str], q: npt.ArrayLike, transmat: npt.ArrayLike,
                   garch: Sequence[GarchParams] | None = None, sigma2_next: npt.ArrayLike | None = None,
                   pools: ResidualPools | None = None, mu: npt.ArrayLike | None = None,
                   cov: npt.ArrayLike | None = None, copulas: Sequence[tuple[object, object]] | None = None,
                   as_of: dt.date | None = None, month_sessions: int = MC_MONTH_SESSIONS) -> MCPaths:
    """Simulate ``spec.n_paths`` paths of ``spec.horizon`` daily log returns (§6, §7.3).

    Parameters
    ----------
    q, transmat : arrays (K,), (K, K)
        First-month regime distribution and monthly transition matrix (already mapped by
        :func:`regime_inputs`).
    garch, sigma2_next : per-asset GJR parameters and ``σ²_{t+1|t}`` (``fhs``, ``copula``).
    pools : ResidualPools
        Standardized residual days with PIT labels (``fhs``); ``K`` must match ``q`` unless
        ``K = 1`` is requested (then every day is in the single pool).
    mu, cov : arrays (K, N), (K, N, N)
        Daily regime moments (``gaussian``).
    copulas : sequence of ``(copula_fit, margins)`` per regime, fitted on ``z`` (``copula``).
    month_sessions : int
        Sessions per simulated regime month (21; the backtest uses the actual month length).
    """
    names = tuple(assets)
    n = len(names)
    qq = np.asarray(q, dtype=np.float64)
    a = np.asarray(transmat, dtype=np.float64)
    k = qq.shape[0]
    h = spec.horizon
    months = -(-h // month_sessions)
    flags: list[str] = []
    if spec.kernel in ("fhs", "copula"):
        if garch is None or sigma2_next is None or len(garch) != n:
            raise ValueError(f"{spec.kernel} kernel needs per-asset GARCH parameters and σ²_(t+1|t)")
        mu_g, om, al, ga, be = _garch_arrays(garch)
        s1 = np.asarray(sigma2_next, dtype=np.float64)
    if spec.kernel == "fhs":
        if pools is None or pools.assets != names:
            raise ValueError("fhs kernel needs residual pools on the same assets")
        if k == 1 and pools.n_states != 1:
            pools = ResidualPools(assets=names, dates=pools.dates, z=pools.z, labels=np.zeros_like(pools.labels),
                                  probs=np.ones((pools.z.shape[0], 1)), n_states=1)
        if pools.n_states != k:
            raise ValueError("pools and q disagree on K")
        rows, wts, fl = pool_index(pools, soft=spec.soft_pools)
        scales = pool_scales(pools, rows, wts)
        gam = leverage_by_pool(garch, pool_kappa(pools, rows, wts, scales))  # (K, N), P3
        flags += fl
    elif spec.kernel == "gaussian":
        if mu is None or cov is None:
            raise ValueError("gaussian kernel needs regime moments")
        mu_k = np.asarray(mu, dtype=np.float64).reshape(-1, n)
        chol = np.linalg.cholesky(np.asarray(cov, dtype=np.float64).reshape(-1, n, n) + 1e-14 * np.eye(n))
        if mu_k.shape[0] != k:
            raise ValueError("regime moments and q disagree on K")
    else:
        if copulas is None or len(copulas) != k:
            raise ValueError("copula kernel needs one (copula, margins) pair per regime")
        gam = None
    n_blocks = -(-spec.n_paths // MC_BLOCK)
    children = np.random.SeedSequence(spec.seed).spawn(n_blocks)
    out = np.empty((spec.n_paths, h, n))
    st = np.empty((spec.n_paths, months), dtype=np.int64)
    for b, child in enumerate(children):  # independent seed blocks of paths (non-temporal)
        lo, hi = b * MC_BLOCK, min((b + 1) * MC_BLOCK, spec.n_paths)
        mb = hi - lo
        g_reg, g_row, g_cop = (np.random.default_rng(c) for c in child.spawn(3))
        s = simulate_regime_paths(qq, a, months, g_reg.random((mb, months)))
        ds = day_states(s, h, month_sessions)
        if spec.kernel == "fhs":
            # whole-day cross-sections (P2), rescaled to unit second moment within the day's pool
            z = pools.z[draw_rows(ds, rows, wts, g_row.random((mb, h)))] * scales[ds]
        elif spec.kernel == "copula":
            z = np.empty((mb, h, n))
            for j in range(k):  # K regimes (non-temporal)
                m = ds == j
                if m.any():
                    fit, margins = copulas[j]
                    z[m] = margins.ppf(_copula_uniforms(fit, int(m.sum()), g_cop))  # type: ignore[attr-defined]
            if gam is None:  # κ of the fitted margins, from the first block's draws (fixed afterwards)
                kap = np.stack([np.maximum(np.mean(z[ds == j] ** 2 * (z[ds == j] < 0), axis=0), KAPPA_MIN)
                                if np.any(ds == j) else np.full(n, 0.5) for j in range(k)])  # K regimes
                gam = leverage_by_pool(garch, kap)
        if spec.kernel in ("fhs", "copula"):
            s2 = simulate_variance(al, gam[ds], be, om, z, s1)
            out[lo:hi] = mu_g + np.sqrt(s2) * z
        else:
            g = g_row.standard_normal((mb, h, n))
            x = np.empty((mb, h, n))
            for j in range(k):  # K regimes (non-temporal)
                m = ds == j
                x[m] = mu_k[j] + g[m] @ chol[j].T
            out[lo:hi] = x
        st[lo:hi] = s
    return MCPaths(assets=names, as_of=as_of, kernel=spec.kernel, regime=spec.regime, log_returns=out, states=st,
                   seed=spec.seed, flags=tuple(flags))


def _copula_uniforms(fit: object, n: int, rng: np.random.Generator) -> FloatArray:
    from quant_os.risk.copulas import simulate_copula

    return simulate_copula(fit, n, seed=rng)  # type: ignore[arg-type]
