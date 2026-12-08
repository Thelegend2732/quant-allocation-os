"""Baseline allocators (Spec 06 §7.1): equal weight, inverse volatility, GMV."""

from __future__ import annotations

import cvxpy as cp
import numpy as np
import numpy.typing as npt

from quant_os.optimizers.base import SolverReport
from quant_os.optimizers.constraints import ResolvedConstraints, omega, solve, trivial_constraints

FloatArray = npt.NDArray[np.float64]


def normalized(cov: npt.ArrayLike) -> FloatArray:
    """``Σ / mean(diag Σ)`` — weights of every risk-only allocator are invariant to it,
    and solvers see O(1) numbers instead of daily variances ~1e-4."""
    s = np.asarray(cov, dtype=np.float64)
    return s / float(np.mean(np.diag(s)))


def psd_factor(cov: npt.ArrayLike) -> FloatArray:
    """``F`` with ``FᵀF = Σ`` from the eigendecomposition (valid for singular PSD ``Σ``)."""
    lam, v = np.linalg.eigh(np.asarray(cov, dtype=np.float64))
    return (v * np.sqrt(np.clip(lam, 0.0, None))).T


def equal_weight(n: int) -> FloatArray:
    """``w_i = 1/N'``."""
    return np.full(n, 1.0 / n)


def inverse_vol(cov: npt.ArrayLike) -> FloatArray:
    """``w_i = σ_i⁻¹ / Σ_j σ_j⁻¹`` (naive risk parity)."""
    inv = 1.0 / np.sqrt(np.diag(np.asarray(cov, dtype=np.float64)))
    return inv / inv.sum()


def gmv_long_only(cov: npt.ArrayLike, rc: ResolvedConstraints | None = None) -> tuple[FloatArray, SolverReport]:
    """``argmin_{w ∈ Ω} wᵀΣw`` as a QP (``sum_squares(F w)``; Spec 06 §7.1)."""
    s = normalized(cov)
    n = s.shape[0]
    rc = trivial_constraints([str(i) for i in range(n)]) if rc is None else rc
    w = cp.Variable(n)
    prob = cp.Problem(cp.Minimize(cp.sum_squares(psd_factor(s) @ w)), omega(w, rc))
    rep = solve(prob, "gmv")
    return np.asarray(w.value, dtype=np.float64), rep
