"""Ex-post scoring of covariance estimates (Spec 04 §10.2, Q12).

**Look-ahead by design, isolated.** These functions take *future* returns to score
an estimate made at ``t``. They must never feed ``estimate_covariance`` or any
optimizer; they exist only for the Phase 2 report. Every function is pure and only
sees the arrays it is given.
"""

from __future__ import annotations

import numpy as np
import numpy.typing as npt
from scipy import stats
from scipy.linalg import LinAlgError, cho_factor, cho_solve

from quant_os.core.constants import TRADING_DAYS
from quant_os.core.errors import NumericalError
from quant_os.risk.covariance import Covariance

FloatArray = npt.NDArray[np.float64]


def _matrix(sigma: Covariance | npt.ArrayLike) -> tuple[FloatArray, bool]:
    if isinstance(sigma, Covariance):
        return np.asarray(sigma.matrix, dtype=np.float64), sigma.is_singular
    return np.asarray(sigma, dtype=np.float64), False


def realized_covariance(x_future: npt.ArrayLike) -> FloatArray:
    """Unbiased sample covariance (ddof = 1) of the evaluation block ``(H, N)``.

    Same scale as the estimators (Spec 04 §5.5), so losses compare like with like.
    """
    x = np.asarray(x_future, dtype=np.float64)
    if x.ndim != 2 or x.shape[0] < 2:
        raise ValueError(f"x_future must be (H >= 2, N), got shape {x.shape}")
    if not np.isfinite(x).all():
        raise ValueError("x_future contains non-finite values")
    c = x - x.mean(axis=0, keepdims=True)
    s = c.T @ c / (x.shape[0] - 1)
    return (s + s.T) / 2.0


def frobenius_loss(sigma_hat: Covariance | npt.ArrayLike, sigma_real: npt.ArrayLike) -> float:
    """Relative Frobenius loss ``‖Σ̂ − Σ_real‖_F / ‖Σ_real‖_F``."""
    a, _ = _matrix(sigma_hat)
    b = np.asarray(sigma_real, dtype=np.float64)
    if a.shape != b.shape:
        raise ValueError(f"shape mismatch {a.shape} vs {b.shape}")
    den = float(np.linalg.norm(b, "fro"))
    if den <= 0.0:
        raise ValueError("realized covariance is zero")
    return float(np.linalg.norm(a - b, "fro")) / den


def variance_forecast_ratio(
    weights: npt.ArrayLike, sigma_hat: Covariance | npt.ArrayLike, x_future: npt.ArrayLike
) -> float:
    """Realized over forecast portfolio variance: ``var(X_future w) / (wᵀΣ̂w)`` (ideal 1).

    The realized variance is the unbiased sample variance of the ``H`` portfolio
    returns ``X_future w`` (simple returns, so aggregation across assets is exact).
    """
    w = np.asarray(weights, dtype=np.float64)
    s, _ = _matrix(sigma_hat)
    x = np.asarray(x_future, dtype=np.float64)
    forecast = float(w @ s @ w)
    if forecast <= 0.0:
        raise ValueError("forecast portfolio variance is not positive")
    return float(np.var(x @ w, ddof=1)) / forecast


def gmv_weights(sigma: Covariance | npt.ArrayLike) -> FloatArray:
    """Global minimum-variance weights ``Σ⁻¹1 / 1ᵀΣ⁻¹1`` (Cholesky solve, no inverse).

    Unconstrained (shorting allowed): the classic Ledoit-Wolf yardstick for a
    covariance estimator, not an allocation proposal.

    Raises
    ------
    NumericalError
        Singular-by-construction input (detoned) or a matrix that is not positive
        definite.
    """
    s, singular = _matrix(sigma)
    if singular:
        raise NumericalError("GMV needs an invertible covariance; this one is singular by construction")
    ones = np.ones(s.shape[0])
    try:
        factor = cho_factor(s, lower=True, check_finite=True)
    except LinAlgError as exc:
        raise NumericalError(f"covariance is not positive definite: {exc}") from exc
    raw = cho_solve(factor, ones)
    return raw / raw.sum()


def realized_volatility(weights: npt.ArrayLike, x_future: npt.ArrayLike) -> float:
    """Annualized realized volatility ``√252 · std(X_future w)`` (Spec 00 §2)."""
    w = np.asarray(weights, dtype=np.float64)
    x = np.asarray(x_future, dtype=np.float64)
    return float(np.sqrt(TRADING_DAYS) * np.std(x @ w, ddof=1))


def turnover(w_prev: npt.ArrayLike, w_next: npt.ArrayLike) -> float:
    """One-way turnover ``½ Σ |w_next − w_prev|`` over the same asset order."""
    a = np.asarray(w_prev, dtype=np.float64)
    b = np.asarray(w_next, dtype=np.float64)
    if a.shape != b.shape:
        raise ValueError(f"shape mismatch {a.shape} vs {b.shape}")
    return 0.5 * float(np.abs(b - a).sum())


def var_exceedances(realized_losses: npt.ArrayLike, var: npt.ArrayLike) -> npt.NDArray[np.bool_]:
    """Exceedance indicator ``ℓ_{t+1} > VaR_t`` (Spec 05 Q12; ex-post, look-ahead by design)."""
    lo = np.asarray(realized_losses, dtype=np.float64)
    v = np.asarray(var, dtype=np.float64)
    if lo.shape != v.shape:
        raise ValueError("realized_losses and var must have the same shape")
    return lo > v


def kupiec_pof(n_exceed: int, n_obs: int, alpha: float) -> tuple[float, float]:
    """Kupiec (1995) proportion-of-failures LR test of ``P(ℓ > VaR_α) = 1 − α``.

    ``LR = −2 ln[(1−p)^{n−x} p^x] + 2 ln[(1−x/n)^{n−x} (x/n)^x]`` with ``p = 1 − α``,
    asymptotically ``χ²₁``. Returns ``(LR, p_value)``.
    """
    if not 0.0 < alpha < 1.0 or n_obs <= 0 or not 0 <= n_exceed <= n_obs:
        raise ValueError("need 0 < alpha < 1 and 0 <= n_exceed <= n_obs > 0")
    p = 1.0 - alpha
    x, n = float(n_exceed), float(n_obs)
    phat = x / n

    def _ll(q: float) -> float:
        out = 0.0
        if n - x > 0:
            out += (n - x) * np.log1p(-q) if q < 1.0 else -np.inf
        if x > 0:
            out += x * np.log(q) if q > 0.0 else -np.inf
        return float(out)

    lr = max(-2.0 * (_ll(p) - _ll(phat)), 0.0)
    return lr, float(stats.chi2.sf(lr, 1))
