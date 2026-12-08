"""Minimum-CVaR and Mean-CVaR (Spec 06 §7.6; Rockafellar & Uryasev 2000/2002).

LP on ``M`` simple-return scenarios:
``min ζ + (1/((1−α)M)) Σ u_m + κ·½Σ t_i`` s.t. ``u ≥ −Rw − ζ``, ``u ≥ 0``,
``t ≥ |w − w̃|``, ``w ∈ Ω`` and optionally ``μᵀw ≥ r_min/252``.
"""

from __future__ import annotations

from dataclasses import dataclass

import cvxpy as cp
import numpy as np
import numpy.typing as npt

from quant_os.core.constants import FRONTIER_POINTS, TAIL_MIN_COUNT, TRADING_DAYS
from quant_os.core.errors import InfeasibleConstraintsError, InsufficientDataError
from quant_os.optimizers.base import SolverReport
from quant_os.optimizers.constraints import ResolvedConstraints, omega, solve

FloatArray = npt.NDArray[np.float64]


@dataclass(frozen=True)
class CVaRSolution:
    weights: FloatArray
    cvar: float  # optimal ζ + mean-excess term, in return units
    var: float  # ζ*
    report: SolverReport


def check_scenarios(m: int, alpha: float) -> None:
    """``(1−α)M ≥ TAIL_MIN_COUNT`` (Spec 06 §7.6, Spec 05 Q2)."""
    if (1.0 - alpha) * m < TAIL_MIN_COUNT - 1e-9:
        raise InsufficientDataError(
            f"(1-alpha)*M = {(1 - alpha) * m:.1f} < {TAIL_MIN_COUNT} tail scenarios "
            f"(alpha={alpha}, M={m})")


def cvar_weights(
    scenarios: npt.ArrayLike,
    rc: ResolvedConstraints,
    *,
    alpha: float = 0.95,
    mu: npt.ArrayLike | None = None,
    min_return: float | None = None,
    turnover_penalty: float = 0.0,
) -> CVaRSolution:
    """Solve the (Mean-)CVaR LP. ``min_return`` is annualized arithmetic (÷ 252 here)."""
    r = np.asarray(scenarios, dtype=np.float64)
    m, n = r.shape
    check_scenarios(m, alpha)
    scale = float(np.mean(np.abs(r)))  # weights are invariant; solver sees O(1) numbers
    rs = r / scale
    w = cp.Variable(n)
    zeta = cp.Variable()
    u = cp.Variable(m, nonneg=True)
    cons = [u >= -rs @ w - zeta] + omega(w, rc)
    obj = zeta + cp.sum(u) / ((1.0 - alpha) * m)
    if turnover_penalty > 0.0:
        if rc.w_ref is None:
            raise ValueError("turnover_penalty needs previous weights")
        t = cp.Variable(n, nonneg=True)
        cons += [t >= w - rc.w_ref, t >= rc.w_ref - w]
        obj = obj + turnover_penalty / scale * 0.5 * cp.sum(t)
    if min_return is not None:
        if mu is None:
            raise ValueError("min_return requires expected returns mu")
        mu_d = np.asarray(mu, dtype=np.float64)
        target = min_return / TRADING_DAYS
        cons.append(mu_d @ w >= target)
    try:
        rep = solve(cp.Problem(cp.Minimize(obj), cons), "cvar")
    except InfeasibleConstraintsError as exc:
        if min_return is not None:
            msg = f"min_return {min_return} unreachable within the constraints"
            raise InfeasibleConstraintsError(msg, (msg,)) from exc
        raise
    wv = np.asarray(w.value, dtype=np.float64)
    cv = float(zeta.value + np.sum(u.value) / ((1.0 - alpha) * m)) * scale
    return CVaRSolution(wv, cv, float(zeta.value) * scale, rep)


def max_return(mu: npt.ArrayLike, rc: ResolvedConstraints) -> float:
    """``max_{w ∈ Ω} μᵀw`` (daily)."""
    w = cp.Variable(rc.n)
    solve(cp.Problem(cp.Maximize(np.asarray(mu, dtype=np.float64) @ w), omega(w, rc)), "max return")
    return float(np.asarray(mu) @ np.asarray(w.value))


@dataclass(frozen=True)
class Frontier:
    returns_daily: FloatArray  # μᵀw per point
    cvar: FloatArray
    weights: FloatArray  # (P, N')


def efficient_frontier(scenarios: npt.ArrayLike, mu: npt.ArrayLike, rc: ResolvedConstraints, *,
                       alpha: float = 0.95, n_points: int = FRONTIER_POINTS) -> Frontier:
    """Mean-CVaR frontier from Min-CVaR to ``max μᵀw`` (≤ 20 points, non-temporal loop)."""
    mu_d = np.asarray(mu, dtype=np.float64)
    first = cvar_weights(scenarios, rc, alpha=alpha)
    lo, hi = float(mu_d @ first.weights), max_return(mu_d, rc)
    rets, cvs, ws = [lo], [first.cvar], [first.weights]
    if hi > lo + 1e-12:
        for target in np.linspace(lo, hi, n_points)[1:]:
            # shave 1e-9 relative off the last target so the LP stays strictly feasible
            tgt = target - 1e-9 * abs(target) if target == hi else target
            sol = cvar_weights(scenarios, rc, alpha=alpha, mu=mu_d, min_return=tgt * TRADING_DAYS)
            rets.append(float(mu_d @ sol.weights))
            cvs.append(sol.cvar)
            ws.append(sol.weights)
    return Frontier(np.array(rets), np.array(cvs), np.vstack(ws))
