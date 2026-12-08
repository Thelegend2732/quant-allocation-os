"""Exponentially weighted covariance (Spec 04 §5.3; RiskMetrics 1996)."""

from __future__ import annotations

import numpy as np
import numpy.typing as npt
from pydantic import BaseModel, ConfigDict, model_validator

FloatArray = npt.NDArray[np.float64]


class EWMAResult(BaseModel):
    """EWMA estimate on one window.

    Attributes
    ----------
    matrix : ndarray (N, N)   Σ_EW (daily units, assume-centered)
    weights : ndarray (T,)    observation weights, row order of ``x`` (oldest first), sum 1
    n_eff : float             (Σw)² / Σw²
    decay : float             λ = 2^(−1/h)
    """

    model_config = ConfigDict(frozen=True, arbitrary_types_allowed=True)

    matrix: np.ndarray
    weights: np.ndarray
    n_eff: float
    decay: float

    @model_validator(mode="after")
    def _freeze(self) -> EWMAResult:
        self.matrix.flags.writeable = False
        self.weights.flags.writeable = False
        return self


def ewma_weights(n_obs: int, half_life: float) -> tuple[FloatArray, float]:
    """Normalized EWMA weights over a truncated window, oldest row first.

    ``λ = 2^(−1/h)``; the row ``k`` sessions before the last gets
    ``(1−λ)λ^k / (1 − λ^T)``. Returns ``(weights, λ)``.
    """
    if not half_life > 0.0:
        raise ValueError(f"half_life must be > 0, got {half_life}")
    if n_obs < 1:
        raise ValueError(f"n_obs must be >= 1, got {n_obs}")
    lam = 2.0 ** (-1.0 / half_life)
    age = np.arange(n_obs - 1, -1, -1, dtype=np.float64)  # oldest row has age T-1
    log_w = age * np.log(lam)
    w = np.exp(log_w - log_w.max())  # stable for tiny half-lives
    return w / w.sum(), lam


def ewma_covariance(x: npt.ArrayLike, *, half_life: float) -> EWMAResult:
    """``Σ_EW = Xᵀ diag(w) X`` with no demeaning (assume-centered, RiskMetrics).

    Parameters
    ----------
    x : array_like (T, N)
        Complete-case returns, rows in chronological order (last row = most recent).
    half_life : float
        Half-life in sessions, ``> 0``.

    Returns
    -------
    EWMAResult
        Matches ``skfolio.moments.EWCovariance(half_life, assume_centered=True,
        window_size=T)`` when every asset has ``T`` observations.
    """
    a = np.asarray(x, dtype=np.float64)
    if a.ndim != 2 or a.shape[0] < 1:
        raise ValueError(f"x must be a (T >= 1, N) array, got shape {a.shape}")
    if not np.isfinite(a).all():
        raise ValueError("x contains non-finite values")
    w, lam = ewma_weights(a.shape[0], half_life)
    m = a.T @ (w[:, None] * a)
    n_eff = float(1.0 / (w @ w))
    return EWMAResult(matrix=(m + m.T) / 2.0, weights=w, n_eff=n_eff, decay=lam)
