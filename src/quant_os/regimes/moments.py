"""Regime-conditional moments with conjugate shrinkage and their predictive mixture (Spec 08 §7)."""

from __future__ import annotations

import datetime as dt
from collections.abc import Sequence

import numpy as np
import numpy.typing as npt

from quant_os.core.numerics import ensure_psd, symmetrize
from quant_os.regimes.models import RegimeMoments

FloatArray = npt.NDArray[np.float64]


def mixture_moments(mu: npt.ArrayLike, cov: npt.ArrayLike, q: npt.ArrayLike) -> tuple[FloatArray, FloatArray]:
    """Law of total covariance (§7.4).

    ``μ_mix = Σ_k q_k μ_k``, ``Σ_mix = Σ_k q_k Σ_k + Σ_k q_k (μ_k − μ_mix)(μ_k − μ_mix)ᵀ``.
    """
    m = np.asarray(mu, dtype=np.float64)
    c = np.asarray(cov, dtype=np.float64)
    w = np.asarray(q, dtype=np.float64)
    if w.ndim != 1 or (w < -1e-12).any() or abs(w.sum() - 1.0) > 1e-9:
        raise ValueError("mixture weights must be a probability vector")
    mu_mix = w @ m
    dev = m - mu_mix
    cov_mix = np.einsum("k,kij->ij", w, c) + (dev * w[:, None]).T @ dev
    return mu_mix, symmetrize(cov_mix)


def _weighted(r: FloatArray, w: FloatArray) -> tuple[FloatArray, FloatArray, FloatArray, FloatArray]:
    """Per-regime reliability-weighted mean and unbiased covariance (§7.3)."""
    n_k = w.sum(axis=0)
    s2 = (w**2).sum(axis=0)
    safe = np.where(n_k > 0, n_k, 1.0)
    n_eff = np.where(n_k > 0, n_k**2 / np.where(s2 > 0, s2, 1.0), 0.0)
    mu = (w.T @ r) / safe[:, None]
    dev = r[:, None, :] - mu[None, :, :]  # (T, K, N)
    denom = n_k - s2 / safe
    s = np.einsum("tk,tki,tkj->kij", w, dev, dev)
    ok = denom > 1e-12
    s = np.where(ok[:, None, None], s / np.where(ok, denom, 1.0)[:, None, None], 0.0)
    n_eff = np.where(ok, n_eff, 0.0)
    return mu, s, n_k, n_eff


def regime_moments(
    returns: npt.ArrayLike,
    rf: npt.ArrayLike,
    weights: npt.ArrayLike,
    q: npt.ArrayLike,
    *,
    assets: Sequence[str],
    prior_obs: float,
    as_of: dt.date,
    window_start: dt.date,
    window_end: dt.date,
    label: str = "",
) -> RegimeMoments:
    """Regime-conditional moments of daily **simple** returns (Spec 08 §7.2–7.4).

    Parameters
    ----------
    returns : (T, N) complete-case simple returns of the regime window.
    rf : (T,) daily simple risk-free rate known at each session (excess means).
    weights : (T, K) in-sample filtered probabilities of each session's month; rows sum to 1.
    q : (K,) predicted probabilities for the mixture.
    prior_obs : ν_0 = κ_0, pseudo-sessions of the normal–inverse-Wishart prior centred on
        the unconditional window estimates.

    Notes
    -----
    ``Σ_k = (ν_0 Σ_0 + n_eff,k Ŝ_k)/(ν_0 + n_eff,k)``; with ``K = 1`` (``w ≡ 1``) every
    ``Σ_k`` equals ``Σ_0`` and so does ``Σ_mix`` (property M1).
    """
    r = np.asarray(returns, dtype=np.float64)
    f = np.asarray(rf, dtype=np.float64)
    w = np.asarray(weights, dtype=np.float64)
    if r.ndim != 2 or w.ndim != 2 or w.shape[0] != r.shape[0] or f.shape != (r.shape[0],):
        raise ValueError("returns (T, N), rf (T,) and weights (T, K) must align")
    if not (np.isfinite(r).all() and np.isfinite(f).all() and np.isfinite(w).all()):
        raise ValueError("regime window must be complete (no NaN / inf)")
    if r.shape[0] < 2:
        raise ValueError("regime window needs at least 2 sessions")
    if (w < -1e-12).any() or not np.allclose(w.sum(axis=1), 1.0, atol=1e-9):
        raise ValueError("weights must be probabilities per session")
    if prior_obs < 0:
        raise ValueError("prior_obs must be >= 0")
    ex = r - f[:, None]
    mu0 = r.mean(axis=0)
    mu0_ex = ex.mean(axis=0)
    dev0 = r - mu0
    cov0 = symmetrize(dev0.T @ dev0 / (r.shape[0] - 1))
    mu_hat, s_hat, n_k, n_eff = _weighted(r, w)
    mu_hat_ex = mu_hat - (w.T @ f / np.where(n_k > 0, n_k, 1.0))[:, None]
    den = prior_obs + n_eff
    if (den <= 0).any():  # ν_0 = 0 and an empty regime: nothing to estimate from
        raise ValueError("a regime has no weight and prior_obs = 0")
    a = (n_eff / den)[:, None]
    mu = (1.0 - a) * mu0 + a * mu_hat
    mu_ex = (1.0 - a) * mu0_ex + a * mu_hat_ex
    cov = (prior_obs * cov0[None] + n_eff[:, None, None] * s_hat) / den[:, None, None]
    cov = np.stack([ensure_psd(c, warn_condition=False) for c in cov])  # K ≤ 6 states
    qv = np.asarray(q, dtype=np.float64)
    mu_mix, cov_mix = mixture_moments(mu, cov, qv)
    mu_ex_mix = qv @ mu_ex
    return RegimeMoments(
        as_of=as_of, assets=tuple(assets), window_start=window_start, window_end=window_end,
        n_obs=int(r.shape[0]), n_k=n_k, n_eff=n_eff, mu=mu, mu_excess=mu_ex, cov=cov,
        mu_uncond=mu0, mu_excess_uncond=mu0_ex, cov_uncond=cov0, q=qv, mu_mix=mu_mix,
        mu_excess_mix=mu_ex_mix, cov_mix=ensure_psd(cov_mix, warn_condition=False),
        prior_obs=float(prior_obs), label=label)
