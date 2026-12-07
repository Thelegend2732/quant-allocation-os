"""Numerical guards shared by risk estimators and optimizers (Spec 00 §5)."""

from __future__ import annotations

import warnings

import numpy as np
import numpy.typing as npt

from quant_os.core.constants import CONDITION_NUMBER_WARN, PSD_REL_TOL
from quant_os.core.errors import NumericalError, NumericalWarning

FloatArray = npt.NDArray[np.float64]


def symmetrize(matrix: npt.ArrayLike) -> FloatArray:
    """Return ``(M + Mᵀ) / 2`` as a new float64 array."""
    m = np.asarray(matrix, dtype=np.float64)
    return (m + m.T) / 2.0


def condition_number(matrix: npt.ArrayLike) -> float:
    """Spectral condition number ``λ_max / λ_min`` of a symmetric matrix.

    Returns ``inf`` when ``λ_min <= 0`` (singular or not positive definite).
    """
    eig = np.linalg.eigvalsh(symmetrize(matrix))
    lo, hi = float(eig[0]), float(eig[-1])
    return hi / lo if lo > 0.0 else float("inf")


def ensure_psd(matrix: npt.ArrayLike, *, warn_condition: bool = True) -> FloatArray:
    """Validate and repair a covariance matrix per Spec 00 §5.

    1. Symmetrize ``Σ ← (Σ + Σᵀ)/2``.
    2. Eigen-decompose. If ``λ_min < −PSD_REL_TOL · λ_max`` raise; otherwise clip
       negative eigenvalues to 0, rebuild ``V diag(λ⁺) Vᵀ`` and symmetrize again.
       The matrix is only rebuilt when a negative eigenvalue exists, so an already
       PSD input is returned unchanged (up to symmetrization).
    3. If the condition number exceeds ``CONDITION_NUMBER_WARN`` emit a
       ``NumericalWarning`` (not fatal: callers that invert must check themselves).

    Parameters
    ----------
    matrix : array_like, shape (N, N)
        Square, finite matrix.
    warn_condition : bool
        Emit the conditioning warning.

    Returns
    -------
    numpy.ndarray of float64, shape (N, N)

    Raises
    ------
    ValueError
        Not square or not finite.
    NumericalError
        Negative eigenvalue beyond the relative tolerance.
    """
    m = np.asarray(matrix, dtype=np.float64)
    if m.ndim != 2 or m.shape[0] != m.shape[1]:
        raise ValueError(f"matrix must be square, got shape {m.shape}")
    if not np.isfinite(m).all():
        raise ValueError("matrix contains non-finite values")
    m = symmetrize(m)
    if m.shape[0] == 0:
        return m
    eig, vec = np.linalg.eigh(m)
    lo, hi = float(eig[0]), float(eig[-1])
    if lo < -PSD_REL_TOL * max(hi, 0.0):
        raise NumericalError(
            f"matrix is not PSD: min eigenvalue {lo:.3e} < -{PSD_REL_TOL:g} x max {hi:.3e}"
        )
    if lo < 0.0:
        m = symmetrize((vec * np.clip(eig, 0.0, None)) @ vec.T)
        lo = 0.0
    if warn_condition and hi > 0.0 and (lo <= 0.0 or hi / lo > CONDITION_NUMBER_WARN):
        cond = float("inf") if lo <= 0.0 else hi / lo
        warnings.warn(
            f"ill-conditioned covariance (condition number {cond:.3e})",
            NumericalWarning,
            stacklevel=2,
        )
    return m
