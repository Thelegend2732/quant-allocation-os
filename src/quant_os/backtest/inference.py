"""Statistical inference on Sharpe ratios (Spec 10 §8). Pure.

- Ledoit & Wolf (2008) test of ``SR_1 = SR_2`` with a studentized circular block bootstrap
  (Politis & Romano 1992) and the Politis–White / Patton–Politis–White block length.
- Probabilistic and Deflated Sharpe ratios (Lo 2002, Opdyke 2007, Bailey & López de Prado 2014).
- Holm (1979) step-down adjustment; duplicate-series clustering for the trial count (A2).
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence

import numpy as np
import numpy.typing as npt
from pydantic import BaseModel, ConfigDict
from scipy import stats
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import squareform

from quant_os.core.constants import (
    BOOT_BLOCK_MAX,
    BOOT_BLOCK_MIN,
    BOOT_REPS,
    DEFAULT_SEED,
    DUP_TE_TOL,
    TRADING_DAYS,
)

FloatArray = npt.NDArray[np.float64]
EULER_GAMMA = 0.5772156649015329
BOOT_CHUNK = 250  # replications per vectorized batch (memory bound, non-temporal loop)


def _acf(x: FloatArray, max_lag: int) -> FloatArray:
    """Sample autocorrelations ``ρ(0..max_lag)`` via FFT."""
    y = x - x.mean()
    n = y.size
    f = np.fft.rfft(y, 2 * n)
    ac = np.fft.irfft(f * np.conj(f))[: max_lag + 1] / n
    return ac / ac[0] if ac[0] > 0 else np.zeros(max_lag + 1)


def block_length(x: npt.ArrayLike) -> float:
    """Optimal circular-bootstrap block length (Politis & White 2004, Patton et al. 2009).

    ``b = (2 G² / D)^{1/3} n^{1/3}``, ``G = Σ λ(k/M)|k|R(k)``, ``D = (4/3) g(0)²``,
    ``g(0) = Σ λ(k/M) R(k)``, flat-top window ``λ``; ``M = 2 m̂`` with ``m̂`` the first lag after
    which ``K_N = max(5, √log10 n)`` autocorrelations are all inside ``2√(log10 n / n)``.
    """
    a = np.asarray(x, dtype=np.float64)
    n = a.size
    if n < 8 or np.std(a) == 0.0:
        return float(BOOT_BLOCK_MIN)
    kn = max(5, int(np.sqrt(np.log10(n))))
    m_max = int(np.ceil(np.sqrt(n))) + kn
    rho = _acf(a, m_max + kn)
    band = 2.0 * np.sqrt(np.log10(n) / n)
    inside = np.abs(rho[1:]) < band  # inside[l-1] ⇔ lag l insignificant
    # m̂ = smallest m with lags m+1..m+kn all insignificant (sliding window of the indicator)
    win = np.lib.stride_tricks.sliding_window_view(inside, kn).all(1)  # win[m] ⇔ lags m+1..m+kn
    cand = np.flatnonzero(win[: m_max + 1])
    m_hat = int(cand[0]) if cand.size else m_max
    big_m = min(2 * max(m_hat, 1), m_max)
    k = np.arange(-big_m, big_m + 1)
    t = np.abs(k) / big_m
    lam = np.where(t <= 0.5, 1.0, np.where(t <= 1.0, 2.0 * (1.0 - t), 0.0))
    y = a - a.mean()
    cov = np.array([y[: n - abs(j)] @ y[abs(j):] / n for j in range(big_m + 1)])  # ≤ ~130 lags (non-temporal)
    r_k = cov[np.abs(k)]
    g_ = float(np.sum(lam * np.abs(k) * r_k))
    g0 = float(np.sum(lam * r_k))
    d_cb = (4.0 / 3.0) * g0**2
    if d_cb <= 0.0 or g_ == 0.0:
        return float(BOOT_BLOCK_MIN)
    return float((2.0 * g_**2 / d_cb) ** (1.0 / 3.0) * n ** (1.0 / 3.0))


def _sr_and_grad(m: FloatArray) -> tuple[FloatArray, FloatArray]:
    """``Δ = f(μ1, μ2, γ1, γ2)`` and its gradient (LW 2008 eq. 2–4); ``m`` shape (..., 4)."""
    mu1, mu2, g1, g2 = m[..., 0], m[..., 1], m[..., 2], m[..., 3]
    s1, s2 = np.sqrt(np.maximum(g1 - mu1**2, 1e-300)), np.sqrt(np.maximum(g2 - mu2**2, 1e-300))
    delta = mu1 / s1 - mu2 / s2
    grad = np.stack([g1 / s1**3, -g2 / s2**3, -0.5 * mu1 / s1**3, 0.5 * mu2 / s2**3], axis=-1)
    return delta, grad


def _hac(y: FloatArray, lag: int) -> FloatArray:
    """Parzen-kernel HAC long-run covariance of the rows of ``y`` (T × p), bandwidth ``lag``."""
    t = y.shape[0]
    yc = y - y.mean(0)
    psi = yc.T @ yc / t
    for j in range(1, min(lag, t - 1) + 1):  # kernel lags ≤ BOOT_BLOCK_MAX (non-temporal)
        z = j / (lag + 1)
        w = 1 - 6 * z**2 + 6 * z**3 if z <= 0.5 else 2 * (1 - z) ** 3
        g = yc[j:].T @ yc[:-j] / t
        psi += w * (g + g.T)
    return psi


def _influence(x1: FloatArray, x2: FloatArray) -> FloatArray:
    """``ψ_t = ∇f(μ̂)ᵀ(y_t − ȳ)`` with ``y_t = (x1, x2, x1², x2²)_t`` (Spec 10 Rev 2 R1)."""
    y = np.column_stack([x1, x2, x1**2, x2**2])
    m = y.mean(0)
    _, grad = _sr_and_grad(m)
    return (y - m) @ grad


def influence_block_length(r1: npt.ArrayLike, r2: npt.ArrayLike) -> int:
    """Block length of the Ledoit–Wolf test (Spec 10 Rev 2 R1).

    Politis–White on the influence function ``ψ_t`` of the Sharpe difference, whose long-run
    variance is ``T·se(Δ)²``; rounded and clipped to ``[BOOT_BLOCK_MIN, BOOT_BLOCK_MAX]``.
    Volatility shared by both series largely cancels in ``ψ``, unlike in ``x1²`` or ``x2²``.
    """
    x1, x2 = np.asarray(r1, dtype=np.float64), np.asarray(r2, dtype=np.float64)
    if x1.shape != x2.shape or x1.ndim != 1:
        raise ValueError("paired 1-D series of equal length required")
    b = block_length(_influence(x1, x2))
    return int(np.clip(round(b), BOOT_BLOCK_MIN, BOOT_BLOCK_MAX))


def sharpe_diff_hac(r1: npt.ArrayLike, r2: npt.ArrayLike) -> tuple[float, float]:
    """Asymptotic Ledoit–Wolf (2008 §3.1) test with a prewhitened QS HAC (Spec 10 Rev 2 R2).

    VAR(1) prewhitening of ``y_t − ȳ``, Quadratic-Spectral kernel on the residuals with the
    Andrews (1991) AR(1) plug-in bandwidth ``S_T = 1.3221 (α̂(2) T)^{1/5}``, recoloured by
    ``(I − Â)^{-1}``. Returns ``(se, p)``: daily standard error of ``Δ`` (moment form) and the
    two-sided normal p-value. Diagnostic only (sensitivity row); identical inputs give ``(0, 1)``.
    """
    x1, x2 = np.asarray(r1, dtype=np.float64), np.asarray(r2, dtype=np.float64)
    if x1.shape != x2.shape or x1.ndim != 1 or x1.size < 10:
        raise ValueError("paired 1-D series of equal length (≥ 10) required")
    if np.array_equal(x1, x2):
        return 0.0, 1.0
    y = np.column_stack([x1, x2, x1**2, x2**2])
    n = y.shape[0]
    m = y.mean(0)
    d_hat, grad = _sr_and_grad(m)
    v = y - m
    a = np.linalg.lstsq(v[:-1], v[1:], rcond=None)[0].T  # v_t = A v_{t−1} + e_t
    e = v[1:] - v[:-1] @ a.T
    rho = np.sum(e[1:] * e[:-1], axis=0) / np.sum(e[:-1] ** 2, axis=0)
    s2 = np.mean((e[1:] - rho * e[:-1]) ** 2, axis=0)
    alpha2 = np.sum(4 * rho**2 * s2**2 / (1 - rho) ** 8) / np.sum(s2**2 / (1 - rho) ** 4)
    st = 1.3221 * (alpha2 * (n - 1)) ** 0.2
    t = e.shape[0]
    psi = e.T @ e / t
    max_lag = min(t - 1, int(np.ceil(50 * st)))  # QS weights are negligible beyond 50 S_T
    for j in range(1, max_lag + 1):  # kernel lags (non-temporal, ≤ 50 S_T)
        z = 6.0 * np.pi * (j / st) / 5.0
        w = 25.0 / (12.0 * np.pi**2 * (j / st) ** 2) * (np.sin(z) / z - np.cos(z))
        g = e[j:].T @ e[:-j] / t
        psi += w * (g + g.T)
    ia = np.linalg.inv(np.eye(4) - a)
    var = float(grad @ (ia @ psi @ ia.T) @ grad) / n
    if not var > 0.0:
        return 0.0, 1.0
    se = math.sqrt(var)
    p = float(2.0 * stats.norm.sf(abs(float(d_hat)) / se))
    return se, p


class SharpeTest(BaseModel):
    """Result of a Ledoit–Wolf test (annualized Δ and CI)."""

    model_config = ConfigDict(frozen=True)

    delta_sr: float
    se: float
    ci_low: float
    ci_high: float
    p_value: float
    block: int
    reps: int
    n_obs: int


def sharpe_diff_test(r1: npt.ArrayLike, r2: npt.ArrayLike, *, reps: int = BOOT_REPS, block: int | None = None,
                     seed: int = DEFAULT_SEED, level: float = 0.95) -> SharpeTest:
    """Ledoit & Wolf (2008) studentized circular block bootstrap test of ``SR_1 = SR_2``.

    ``r1``, ``r2`` are paired daily **excess** returns. Statistic ``|Δ̂|/se`` with HAC ``se``
    (delta method); bootstrap ``|Δ* − Δ̂|/se*`` with block-sum ``se*`` (LW 2008 §3.2).
    p-value ``(#{d* ≥ d} + 1)/(B + 1)``; symmetric studentized CI ``Δ̂ ± q_level·se``.
    Results annualized by ``√252``. Identical inputs return ``Δ = 0``, ``p = 1``.
    """
    x1, x2 = np.asarray(r1, dtype=np.float64), np.asarray(r2, dtype=np.float64)
    if x1.shape != x2.shape or x1.ndim != 1:
        raise ValueError("paired 1-D series of equal length required")
    if not (np.all(np.isfinite(x1)) and np.all(np.isfinite(x2))):
        raise ValueError("non-finite returns")
    n = x1.size
    if block is None:
        block = influence_block_length(x1, x2)
    # Annualize and rescale the moment-based (ddof 0) Δ to the ddof-1 Sharpe of Spec 00 §2;
    # the p-value is scale-free.
    ann = math.sqrt(TRADING_DAYS) * math.sqrt((n - 1) / n)
    if np.array_equal(x1, x2):
        return SharpeTest(delta_sr=0.0, se=0.0, ci_low=0.0, ci_high=0.0, p_value=1.0, block=block, reps=0, n_obs=n)
    y = np.column_stack([x1, x2, x1**2, x2**2])
    m_hat = y.mean(0)
    d_hat, grad = _sr_and_grad(m_hat)
    psi = _hac(y, block)
    se = float(np.sqrt(max(grad @ psi @ grad, 0.0) / n))
    if se <= 0.0:
        return SharpeTest(delta_sr=float(d_hat) * ann, se=0.0, ci_low=float(d_hat) * ann,
                          ci_high=float(d_hat) * ann, p_value=1.0, block=block, reps=0, n_obs=n)
    n_blocks = int(np.ceil(n / block))
    t_b = n_blocks * block
    rng = np.random.default_rng(seed)
    offs = np.arange(block)
    stats_star: list[FloatArray] = []
    # Replications in batches (memory bound); everything inside a batch is broadcast.
    for start in range(0, reps, BOOT_CHUNK):
        bsz = min(BOOT_CHUNK, reps - start)
        st_idx = rng.integers(0, n, size=(bsz, n_blocks))
        idx = (st_idx[:, :, None] + offs) % n  # (B, l, b) circular blocks
        yb = y[idx]  # (B, l, b, 4)
        mb = yb.reshape(bsz, t_b, 4).mean(1)
        d_b, g_b = _sr_and_grad(mb)
        zeta = (yb - mb[:, None, None, :]).sum(2) / np.sqrt(block)  # (B, l, 4)
        psi_b = np.einsum("blk,blm->bkm", zeta, zeta) / n_blocks
        se_b = np.sqrt(np.maximum(np.einsum("bk,bkm,bm->b", g_b, psi_b, g_b), 1e-300) / t_b)
        stats_star.append(np.abs(d_b - d_hat) / se_b)
    dstar = np.concatenate(stats_star)
    d_obs = abs(float(d_hat)) / se
    p = float((np.sum(dstar >= d_obs) + 1) / (reps + 1))
    q = float(np.quantile(dstar, level))
    return SharpeTest(delta_sr=float(d_hat) * ann, se=se * ann, ci_low=float(d_hat - q * se) * ann,
                      ci_high=float(d_hat + q * se) * ann, p_value=p, block=block, reps=reps, n_obs=n)


def psr(r_excess: npt.ArrayLike, sr0_daily: float = 0.0) -> float:
    """Probabilistic Sharpe ratio ``Φ((ŜR − SR_0)√(T−1) / √(1 − γ3 ŜR + (γ4 − 1)/4 ŜR²))`` (daily SR)."""
    x = np.asarray(r_excess, dtype=np.float64)
    n = x.size
    sd = x.std(ddof=1)
    if n < 3 or sd == 0.0:
        return float("nan")
    sr = x.mean() / sd
    g3 = float(stats.skew(x))
    g4 = float(stats.kurtosis(x, fisher=False))
    den = 1.0 - g3 * sr + (g4 - 1.0) / 4.0 * sr**2
    if den <= 0.0:
        return float("nan")
    return float(stats.norm.cdf((sr - sr0_daily) * np.sqrt(n - 1) / np.sqrt(den)))


def expected_max_sr(sr_daily: npt.ArrayLike, n_trials: float | None = None) -> float:
    """``SR_0* = √V[ŜR] ((1 − γ_E) Φ⁻¹(1 − 1/N) + γ_E Φ⁻¹(1 − 1/(N e)))``.

    ``V`` is the cross-sectional variance (ddof 1) of the given distinct trials' daily Sharpes;
    ``N`` defaults to their count (Spec 10) and may be overridden by an effective number of
    trials (Spec 11 §9.2). ``N ≤ 1`` gives 0.
    """
    s = np.asarray(sr_daily, dtype=np.float64)
    n = float(s.size if n_trials is None else n_trials)
    if s.size < 2 or n <= 1.0:
        return 0.0
    v = float(np.var(s, ddof=1))
    return float(np.sqrt(v) * ((1 - EULER_GAMMA) * stats.norm.ppf(1 - 1 / n)
                               + EULER_GAMMA * stats.norm.ppf(1 - 1 / (n * np.e))))


def dsr(r_excess: npt.ArrayLike, trial_srs_daily: npt.ArrayLike, n_trials: float | None = None) -> float:
    """Deflated Sharpe ratio: ``PSR(SR_0*)`` with the expected maximum SR of the trials."""
    return psr(r_excess, expected_max_sr(trial_srs_daily, n_trials))


def min_trl(r_excess: npt.ArrayLike, sr_star_daily: float = 0.0, alpha: float = 0.05) -> float:
    """Minimum track record length in daily observations (Bailey & López de Prado 2012).

    ``MinTRL = 1 + (1 − γ3 ŜR + (γ4 − 1)/4 ŜR²) · (Φ⁻¹(1 − α) / (ŜR − SR*))²`` with daily ``ŜR``,
    skewness ``γ3`` and raw kurtosis ``γ4`` of the excess returns. ``+inf`` when ``ŜR ≤ SR*``.
    By construction ``PSR(SR*)`` evaluated with ``T = MinTRL`` observations equals ``1 − α``.
    """
    x = np.asarray(r_excess, dtype=np.float64)
    if x.size < 3 or not 0.0 < alpha < 1.0:
        raise ValueError("min_trl needs ≥ 3 observations and alpha in (0, 1)")
    sd = x.std(ddof=1)
    if sd == 0.0:
        return float("nan")
    sr = x.mean() / sd
    if sr <= sr_star_daily:
        return float("inf")
    g3 = float(stats.skew(x))
    g4 = float(stats.kurtosis(x, fisher=False))
    den = 1.0 - g3 * sr + (g4 - 1.0) / 4.0 * sr**2
    return float(1.0 + den * (stats.norm.ppf(1.0 - alpha) / (sr - sr_star_daily)) ** 2)


def effective_trials(x: npt.ArrayLike, method: str = "distinct", *, cluster_distance: float = 0.2) -> float:
    """Number of trials ``N`` for the DSR (Spec 11 §9.2) from the ``(T × M)`` distinct-trial matrix.

    * ``distinct`` — ``M``.
    * ``bailey_ldp`` — ``N̂ = ρ̄ + (1 − ρ̄) M`` (Bailey & López de Prado 2014), ``ρ̄`` = mean
      off-diagonal correlation.
    * ``participation`` — ``(Σλ)² / Σλ²`` of the correlation spectrum.
    * ``clusters`` — average-linkage clusters at distance ``√(½(1 − ρ)) < cluster_distance``.
    """
    a = np.asarray(x, dtype=np.float64)
    m = a.shape[1]
    if method == "distinct":
        return float(m)
    if m < 2:
        return 1.0
    corr = np.corrcoef(a, rowvar=False)
    if method == "bailey_ldp":
        rho = float((corr.sum() - m) / (m * (m - 1)))
        return rho + (1.0 - rho) * m
    if method == "participation":
        lam = np.clip(np.linalg.eigvalsh(corr), 0.0, None)
        return float(lam.sum() ** 2 / (lam**2).sum())
    if method == "clusters":
        d = np.sqrt(np.clip(0.5 * (1.0 - corr), 0.0, None))
        np.fill_diagonal(d, 0.0)
        z = linkage(squareform(d, checks=False), "average")
        return float(np.unique(fcluster(z, cluster_distance, "distance")).size)
    raise ValueError(f"unknown method {method!r}")


def holm(pvalues: Sequence[float]) -> FloatArray:
    """Holm (1979) step-down adjusted p-values (monotone, capped at 1)."""
    p = np.asarray(pvalues, dtype=np.float64)
    m = p.size
    if m == 0:
        return p
    order = np.argsort(p, kind="stable")
    adj = np.minimum(np.maximum.accumulate((m - np.arange(m)) * p[order]), 1.0)
    out = np.empty(m)
    out[order] = adj
    return out


def duplicate_clusters(series: Mapping[str, npt.ArrayLike], tol: float = DUP_TE_TOL) -> dict[str, str]:
    """Map each label to its cluster representative (first label in order, A2).

    Two series are duplicates when the annualized tracking error of their difference is
    ``≤ tol``. Clusters are built greedily in input order (a handful of strategies:
    pairwise loop, non-temporal).
    """
    labels = list(series)
    mat = np.vstack([np.asarray(series[k], dtype=np.float64) for k in labels])
    rep: dict[str, str] = {}
    reps: list[int] = []
    for i, lab in enumerate(labels):  # strategies (≈ 40, non-temporal)
        hit = next((j for j in reps
                    if np.std(mat[i] - mat[j], ddof=1) * np.sqrt(TRADING_DAYS) <= tol), None)
        if hit is None:
            reps.append(i)
            rep[lab] = lab
        else:
            rep[lab] = labels[hit]
    return rep
