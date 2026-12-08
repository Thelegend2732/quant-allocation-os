"""Ex-post scoring of covariance estimates (Spec 04 §10.2, Q12).

**Look-ahead by design, isolated.** These functions take *future* returns to score
an estimate made at ``t``. They must never feed ``estimate_covariance`` or any
optimizer; they exist only for the Phase 2 report. Every function is pure and only
sees the arrays it is given.
"""

from __future__ import annotations

import numpy as np
import numpy.typing as npt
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
