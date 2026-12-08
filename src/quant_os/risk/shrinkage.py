"""Linear shrinkage estimators: Ledoit-Wolf and OAS (Spec 04 §5.1–5.2).

All formulas act on the MLE sample covariance ``S = YᵀY/T`` (ddof = 0), as in the
papers and scikit-learn; ``estimate_covariance`` applies the ``T/(T−1)`` rescaling
of Spec 04 §5.5. Everything is matrix algebra: no loop over observations
(CLAUDE.md rule 2).
"""

from __future__ import annotations

import numpy as np
import numpy.typing as npt
from pydantic import BaseModel, ConfigDict, model_validator

from quant_os.risk.specs import LWTarget, OASTarget

FloatArray = npt.NDArray[np.float64]

# Spec 04 E9: S already equals the target when ‖S − F‖_F ≤ 1e-12·‖S‖_F (round-off
# leaves a ~1e-34 residual that would otherwise give an arbitrary δ ∈ [0, 1]).
_EQUAL_TARGET_REL = 1e-12


def _equals_target(dist2: float, s: FloatArray) -> bool:
    return dist2 <= _EQUAL_TARGET_REL**2 * float((s * s).sum())


class ShrinkageResult(BaseModel):
    """``matrix = δ·target + (1−δ)·S`` in ddof-0 units.

    Attributes
    ----------
    matrix : ndarray (N, N)       shrunk covariance (ddof = 0)
    shrinkage : float             δ ∈ [0, 1]
    target : str                  target name
    target_matrix : ndarray (N, N)
    """

    model_config = ConfigDict(frozen=True, arbitrary_types_allowed=True)

    matrix: np.ndarray
    shrinkage: float
    target: str
    target_matrix: np.ndarray

    @model_validator(mode="after")
    def _freeze(self) -> ShrinkageResult:
        self.matrix.flags.writeable = False
        self.target_matrix.flags.writeable = False
        return self


def _demeaned(x: npt.ArrayLike) -> tuple[FloatArray, FloatArray]:
    """``Y = X − 1μ̂`` and ``S = YᵀY/T`` (ddof = 0)."""
    a = np.asarray(x, dtype=np.float64)
    if a.ndim != 2 or a.shape[0] < 2 or a.shape[1] < 1:
        raise ValueError(f"x must be a (T >= 2, N >= 1) array, got shape {a.shape}")
    if not np.isfinite(a).all():
        raise ValueError("x contains non-finite values")
    y = a - a.mean(axis=0, keepdims=True)
    s = y.T @ y / a.shape[0]
    return y, (s + s.T) / 2.0


def _lw_identity(y: FloatArray, s: FloatArray) -> tuple[float, FloatArray]:
    """LW 2004 intensity toward ``μ̄I`` (scikit-learn ``LedoitWolf``).

    ``d² = ‖S − μ̄I‖²_F``, ``b̄² = (1/T²)Σ_t‖y_t y_tᵀ − S‖²_F``, ``δ = min(b̄², d²)/d²``,
    using ``Σ_t‖y_t y_tᵀ − S‖²_F = Σ_t‖y_t‖⁴ − T‖S‖²_F``.
    """
    t, n = y.shape
    mu = float(np.trace(s)) / n
    target = mu * np.eye(n)
    if n == 1:
        return 0.0, target
    d2 = float(((s - target) ** 2).sum())
    row_sq = (y * y).sum(axis=1)
    b2_bar = float((row_sq @ row_sq - t * (s * s).sum()) / t**2)
    if _equals_target(d2, s):
        return 0.0, target
    return min(max(b2_bar, 0.0), d2) / d2, target


def _lw_constant_correlation(y: FloatArray, s: FloatArray) -> tuple[float, FloatArray]:
    """LW 2003 intensity toward the constant-correlation target.

    ``π = ((Y∘2)ᵀ(Y∘2))/T − S∘S``, ``ϑ[i,j] = ((Y∘3)ᵀY)/T − s_ii s_ij``,
    ``ρ̂ = Σ_i π_ii + r̄ Σ_{i≠j} √(s_jj/s_ii) ϑ[i,j]``, ``γ̂ = ‖F − S‖²_F``,
    ``δ = clip((π̂ − ρ̂)/γ̂ / T, 0, 1)``.
    """
    t, n = y.shape
    var = np.diag(s).copy()
    sd = np.sqrt(var)
    if n == 1:
        return 0.0, s.copy()
    r = s / np.outer(sd, sd)
    r_bar = float((r.sum() - n) / (n * (n - 1)))
    target = r_bar * np.outer(sd, sd)
    np.fill_diagonal(target, var)
    y2 = y * y
    pi = y2.T @ y2 / t - s * s
    theta = (y2 * y).T @ y / t - var[:, None] * s
    ratio = sd[None, :] / sd[:, None]  # √(s_jj / s_ii)
    off = ~np.eye(n, dtype=bool)
    rho = float(np.trace(pi) + r_bar * (ratio * theta)[off].sum())
    gamma = float(((target - s) ** 2).sum())
    if _equals_target(gamma, s):
        return 0.0, target
    kappa = (float(pi.sum()) - rho) / gamma
    return float(min(1.0, max(0.0, kappa / t))), target


def _oas_identity(t: int, s: FloatArray) -> tuple[float, FloatArray]:
    """OAS intensity, scikit-learn formula (Spec 04 §5.2):
    ``δ = min(1, (tr(S²) + tr²(S)) / ((T+1)(tr(S²) − tr²(S)/N)))``.
    """
    n = s.shape[0]
    tr = float(np.trace(s))
    target = (tr / n) * np.eye(n)
    if n == 1:
        return 0.0, target
    tr2 = float((s * s).sum())  # tr(S²) for symmetric S
    den = (t + 1) * (tr2 - tr**2 / n)
    if den <= 0.0:
        return 1.0, target
    return min(1.0, (tr2 + tr**2) / den), target


def _standardized(y: FloatArray, s: FloatArray) -> tuple[FloatArray, FloatArray, FloatArray]:
    sd = np.sqrt(np.diag(s))
    if (sd <= 0.0).any():
        raise ValueError("zero-variance column: apply the degenerate guard first (Spec 04 §4)")
    z = y / sd
    r = s / np.outer(sd, sd)
    np.fill_diagonal(r, 1.0)
    return z, (r + r.T) / 2.0, sd


def _result(s: FloatArray, delta: float, target: FloatArray, name: str) -> ShrinkageResult:
    m = delta * target + (1.0 - delta) * s
    return ShrinkageResult(
        matrix=(m + m.T) / 2.0, shrinkage=float(delta), target=name, target_matrix=target
    )


def ledoit_wolf(x: npt.ArrayLike, *, target: LWTarget = "constant_correlation") -> ShrinkageResult:
    """Ledoit-Wolf shrinkage ``Σ = δ*F + (1 − δ*)S`` (Spec 04 §5.1).

    Parameters
    ----------
    x : array_like (T, N)
        Complete-case returns (decimals). Demeaned internally.
    target : {"identity", "diagonal", "constant_correlation"}
        ``identity``: ``F = μ̄I`` (LW 2004, scikit-learn). ``diagonal``: the identity
        rule on standardized returns, i.e. ``F = diag(S)`` with correlations shrunk to
        0. ``constant_correlation``: ``F_ij = r̄√(s_ii s_jj)`` (LW 2003).

    Returns
    -------
    ShrinkageResult
        In ddof-0 units. ``N = 1`` gives ``δ = 0``.
    """
    y, s = _demeaned(x)
    if target == "identity":
        delta, f = _lw_identity(y, s)
        return _result(s, delta, f, target)
    if target == "diagonal":
        z, r, sd = _standardized(y, s)
        delta, f_r = _lw_identity(z, r)
        scale = np.outer(sd, sd)
        return _result(s, delta, f_r * scale, target)
    if target == "constant_correlation":
        _standardized(y, s)  # zero-variance check
        delta, f = _lw_constant_correlation(y, s)
        return _result(s, delta, f, target)
    raise ValueError(f"unknown Ledoit-Wolf target {target!r}")


def oas(x: npt.ArrayLike, *, target: OASTarget = "diagonal") -> ShrinkageResult:
    """Oracle Approximating Shrinkage (Chen et al. 2010; scikit-learn formula, Spec 04 §5.2).

    Parameters
    ----------
    x : array_like (T, N)
    target : {"identity", "diagonal"}
        ``diagonal`` applies the identity rule to standardized returns.

    Returns
    -------
    ShrinkageResult
        In ddof-0 units. ``N = 1`` gives ``δ = 0``.
    """
    y, s = _demeaned(x)
    t = y.shape[0]
    if target == "identity":
        delta, f = _oas_identity(t, s)
        return _result(s, delta, f, target)
    if target == "diagonal":
        _, r, sd = _standardized(y, s)
        delta, f_r = _oas_identity(t, r)
        return _result(s, delta, f_r * np.outer(sd, sd), target)
    raise ValueError(f"unknown OAS target {target!r}")
