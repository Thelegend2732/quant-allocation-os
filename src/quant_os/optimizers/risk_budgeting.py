"""Risk budgeting / ERC by volatility or ES (Spec 06 §7.2).

(a) Unconstrained variance: Newton on the strictly convex
    ``f(y) = ½yᵀΣy − Σ b_i ln y_i`` (Spinu 2013), ``w = y/1ᵀy``.
(b) Constrained (any ``Ω``) and ES: the homogenized convex program
    ``min ρ(y) s.t. Σ b_i ln y_i ≥ 0, y ∈ k·Ω`` (Richard & Roncalli 2019; skfolio).
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass

import cvxpy as cp
import numpy as np
import numpy.typing as npt
from scipy import linalg

from quant_os.core.constants import RB_MAX_ITER, RB_TOL
from quant_os.core.errors import InfeasibleConstraintsError, OptimizationError
from quant_os.optimizers.base import SolverReport
from quant_os.optimizers.baselines import normalized, psd_factor
from quant_os.optimizers.constraints import ResolvedConstraints, omega, solve

FloatArray = npt.NDArray[np.float64]


@dataclass(frozen=True)
class RBSolution:
    weights: FloatArray
    iterations: int
    residual: float  # max_i |%RC_i − b_i|


def variance_contributions(cov: npt.ArrayLike, w: npt.ArrayLike) -> FloatArray:
    """``%RC_i = w_i (Σw)_i / wᵀΣw`` (sums to 1)."""
    s = np.asarray(cov, dtype=np.float64)
    x = np.asarray(w, dtype=np.float64)
    sw = s @ x
    return x * sw / float(x @ sw)


def risk_budgeting_newton(cov: npt.ArrayLike, budgets: npt.ArrayLike, *, tol: float = RB_TOL,
                          max_iter: int = RB_MAX_ITER) -> RBSolution:
    """Exact long-only risk-budgeting weights by damped Newton (Spec 06 §7.2a).

    ``∇f = Σy − b ⊘ y``, ``∇²f = Σ + diag(b ⊘ y²) ≻ 0``; start ``y₀ = √b ⊘ σ`` (the
    diagonal-Σ solution). Stops when ``max_i |%RC_i − b_i| ≤ tol``.

    Raises
    ------
    OptimizationError
        No convergence within ``max_iter`` Newton steps (solver iterations, not dates).
    """
    s = normalized(cov)
    b = np.asarray(budgets, dtype=np.float64)
    if s.shape != (b.size, b.size) or (b <= 0).any():
        raise ValueError("budgets must be positive with one entry per asset")
    if b.size == 1:
        return RBSolution(np.ones(1), 0, 0.0)

    def f(y: FloatArray) -> float:
        return 0.5 * float(y @ s @ y) - float(b @ np.log(y))

    y = np.sqrt(b) / np.sqrt(np.diag(s))
    res = np.inf
    # Newton iterations (solver internals, not a loop over observations).
    for it in range(max_iter + 1):
        w = y / y.sum()
        res = float(np.max(np.abs(variance_contributions(s, w) - b)))
        if res <= tol:
            return RBSolution(w, it, res)
        if it == max_iter:
            break
        g = s @ y - b / y
        h = s + np.diag(b / y**2)
        try:
            with warnings.catch_warnings():  # ill-conditioning surfaces as the error below
                warnings.simplefilter("ignore", linalg.LinAlgWarning)
                step = linalg.solve(h, g, assume_a="pos")
        except (linalg.LinAlgError, ValueError) as exc:  # rank-deficient Σ with large y
            raise OptimizationError(f"risk-budgeting Newton system singular ({exc})") from exc
        t, f0, slope = 1.0, f(y), float(g @ step)
        # Inside the quadratic-convergence region (Newton decrement λ² = gᵀH⁻¹g < 0.5) the
        # full step is taken: Armijo cannot resolve f-decreases below machine precision and
        # would stall at residuals ~1e-10 on ill-conditioned Σ (Spec 06 Rev 1).
        if slope < 0.5 and (y - step > 0).all():
            y = y - step
            continue
        while t > 1e-16:
            y_new = y - t * step
            if (y_new > 0).all() and f(y_new) <= f0 - 1e-4 * t * slope:
                break
            t *= 0.5
        else:  # no decrease possible: at machine precision
            break
        y = y_new
    w = y / y.sum()
    res = float(np.max(np.abs(variance_contributions(s, w) - b)))
    if res <= max(tol, 1e-11):
        return RBSolution(w, max_iter, res)
    raise OptimizationError(f"risk-budgeting Newton did not converge (residual {res:.3g})")


def _cvar_terms(y: cp.Expression, scen: FloatArray, alpha: float) -> tuple[cp.Expression, list]:
    """Rockafellar–Uryasev ``ζ + (1/((1−α)M)) Σ u_m`` with ``u ≥ −R y − ζ, u ≥ 0``."""
    m = scen.shape[0]
    zeta = cp.Variable()
    u = cp.Variable(m, nonneg=True)
    return zeta + cp.sum(u) / ((1.0 - alpha) * m), [u >= -scen @ y - zeta]


def risk_budgeting_cvx(
    budgets: npt.ArrayLike,
    rc: ResolvedConstraints,
    *,
    cov: npt.ArrayLike | None = None,
    scenarios: npt.ArrayLike | None = None,
    alpha: float = 0.95,
) -> tuple[FloatArray, SolverReport]:
    """Homogenized risk budgeting (Spec 06 §7.2b): volatility if ``cov`` else ES on ``scenarios``."""
    b = np.asarray(budgets, dtype=np.float64)
    if (rc.upper <= 0.0).any():
        raise InfeasibleConstraintsError("risk budgeting needs u_i > 0 for every eligible asset",
                                         ("upper bound 0 with a positive risk budget",))
    # Diagonal rescaling y = z / σ (σ = per-asset vol or scenario std): exact for the
    # homogenized program (b·log y = b·log z − const, Ω stays linear in z) and it removes the
    # 1:20 vol spread (SHY vs equities) that stalls CLARABEL at optimal_inaccurate on large
    # scenario sets (Spec 06 Rev 1).
    if cov is not None:
        s_n = normalized(cov)
        sig = np.sqrt(np.diag(s_n))
    else:
        r = np.asarray(scenarios, dtype=np.float64)
        r = r / float(np.mean(np.abs(r)))
        sig = r.std(axis=0)
    if (sig <= 0.0).any():
        raise OptimizationError("risk budgeting: zero-dispersion asset")
    z = cp.Variable(rc.n)  # z > 0 is implied by the log constraint
    y = cp.multiply(1.0 / sig, z)
    k = cp.Variable(nonneg=True)
    cons = [b @ cp.log(z) >= 0.0] + omega(y, rc, k)
    if cov is not None:
        obj: cp.Expression = cp.norm(psd_factor(s_n / np.outer(sig, sig)) @ z, 2)
    else:
        obj, extra = _cvar_terms(y, r, alpha)
        cons += extra
    rep = solve(cp.Problem(cp.Minimize(obj), cons), "risk budgeting")
    yv = np.asarray(z.value, dtype=np.float64) / sig
    return yv / yv.sum(), rep
