"""Mean-variance optimization on the Spec 06 constraint engine (Spec 07 §8).

Three objectives over ``w ∈ 𝒲`` (box, groups, turnover — all native):

* utility       ``max μᵀw − (γ/2) wᵀΣw − κ·½‖w − w̃‖₁``
* min-variance  ``min wᵀΣw  s.t.  μ_bᵀw ≥ r_target/252``
* max-Sharpe    ``max μᵀw / √(wᵀΣw)`` via Charnes-Cooper: ``y = k w``,
                ``min yᵀΣy  s.t.  μᵀy = 1, y ∈ k·𝒲, k ≥ 0``

``μ`` is daily (excess for utility / Sharpe). Problems are solved on ``Σ̂ = Σ/s``
(``s`` = mean diagonal) and a rescaled ``μ``; minimizers are unchanged (§8, MV5).
"""

from __future__ import annotations

from dataclasses import dataclass

import cvxpy as cp
import numpy as np
import numpy.typing as npt
import scipy.linalg as sla

from quant_os.core.constants import FRONTIER_POINTS, MAX_SHARPE_K_FLOOR, TRADING_DAYS
from quant_os.core.errors import InfeasibleConstraintsError, OptimizationError
from quant_os.optimizers.base import SolverReport
from quant_os.optimizers.baselines import gmv_long_only, psd_factor
from quant_os.optimizers.constraints import ResolvedConstraints, in_omega, omega, solve
from quant_os.optimizers.cvar import max_return

FloatArray = npt.NDArray[np.float64]


def _prep(mu: npt.ArrayLike, cov: npt.ArrayLike) -> tuple[FloatArray, FloatArray, float]:
    m = np.asarray(mu, dtype=np.float64)
    s = np.asarray(cov, dtype=np.float64)
    if s.ndim != 2 or s.shape != (m.shape[0], m.shape[0]):
        raise ValueError("cov must be (N, N) and mu (N,)")
    if not (np.isfinite(m).all() and np.isfinite(s).all()):
        raise ValueError("mu / cov contain non-finite values")
    scale = float(np.mean(np.diag(s)))
    if not scale > 0.0:
        raise OptimizationError("covariance has zero diagonal")
    return m, s, scale


def _turnover_term(w: cp.Variable, rc: ResolvedConstraints, kappa: float) -> tuple[cp.Expression, list]:
    if kappa <= 0.0:
        return cp.Constant(0.0), []
    if rc.w_ref is None:
        raise ValueError("turnover_penalty needs previous weights")
    t = cp.Variable(rc.n, nonneg=True)
    return 0.5 * cp.sum(t), [t >= w - rc.w_ref, t >= rc.w_ref - w]


ACTIVE_TOL = 1e-8  # a constraint within this of its bound is treated as active by the polish


def polish_qp(h: FloatArray, c: FloatArray, rc: ResolvedConstraints, w: FloatArray,
              extra: tuple[FloatArray, float] | None = None) -> FloatArray:
    """Active-set polish of ``min ½wᵀHw − cᵀw`` over ``𝒲`` (no turnover) (Spec 07 Rev 1).

    Interior-point solutions are only ~√tol accurate when a bound is touched with a zero
    multiplier (e.g. ``w_eq`` exactly at a box limit). With the active set read off the
    solver's ``w``, the KKT system is solved exactly; the result replaces ``w`` only if it
    is feasible and its objective is no worse. ``extra = (a, b)`` adds ``aᵀw ≥ b``.
    """
    if rc.l1_cap is not None:
        return w
    n = rc.n
    at_lo = w <= rc.lower + ACTIVE_TOL
    at_hi = (w >= rc.upper - ACTIVE_TOL) & ~at_lo
    fixed = at_lo | at_hi
    rows: list[FloatArray] = [np.ones(n)]
    rhs: list[float] = [1.0]
    for g, lo, hi in zip(rc.group_matrix, rc.group_lower, rc.group_upper, strict=True):
        v = float(g @ w)
        if abs(v - hi) <= ACTIVE_TOL or abs(v - lo) <= ACTIVE_TOL:
            rows.append(g)
            rhs.append(hi if abs(v - hi) <= abs(v - lo) else lo)
    if extra is not None and abs(float(extra[0] @ w) - extra[1]) <= ACTIVE_TOL * max(1.0, abs(extra[1])):
        rows.append(extra[0])
        rhs.append(extra[1])
    free = ~fixed
    if not free.any():
        return w
    xb = np.where(at_lo, rc.lower, np.where(at_hi, rc.upper, 0.0))
    e = np.array(rows)
    ef = e[:, free]
    k = np.block([[h[np.ix_(free, free)], ef.T], [ef, np.zeros((ef.shape[0], ef.shape[0]))]])
    r = np.r_[c[free] - h[np.ix_(free, fixed)] @ xb[fixed], np.array(rhs) - e[:, fixed] @ xb[fixed]]
    try:
        sol = sla.lstsq(k, r)[0]
    except (np.linalg.LinAlgError, ValueError):
        return w
    x = xb.copy()
    x[free] = sol[: int(free.sum())]
    if not np.isfinite(x).all() or not in_omega(x, rc, 1e-12):
        return w
    if extra is not None and float(extra[0] @ x) < extra[1] - 1e-14 * max(1.0, abs(extra[1])):
        return w
    f = lambda z: 0.5 * z @ h @ z - c @ z  # noqa: E731
    return x if f(x) <= f(w) + 1e-15 * max(1.0, abs(f(w))) else w


def utility_weights(mu: npt.ArrayLike, cov: npt.ArrayLike, rc: ResolvedConstraints, gamma: float,
                    *, turnover_penalty: float = 0.0) -> tuple[FloatArray, SolverReport]:
    """``argmax_{w∈𝒲} μᵀw − (γ/2)wᵀΣw − κ·½‖w − w̃‖₁`` (Spec 07 §8.1).

    Solved as ``min a·½wᵀΣ̂w − b·μ̂ᵀw + (b/s)·κ·½1ᵀt`` with ``a/b = γ`` and
    ``max(a, b) = 1`` so neither extreme ``γ`` makes the objective badly scaled.
    """
    if not (gamma > 0.0 and np.isfinite(gamma)):
        raise ValueError("risk aversion γ must be finite and > 0")
    m, s, scale = _prep(mu, cov)
    a, b = (1.0, 1.0 / gamma) if gamma >= 1.0 else (gamma, 1.0)
    f = psd_factor(s / scale)
    w = cp.Variable(rc.n)
    pen, extra = _turnover_term(w, rc, turnover_penalty)
    obj = a * 0.5 * cp.sum_squares(f @ w) - b * (m / scale) @ w + b * turnover_penalty / scale * pen
    rep = solve(cp.Problem(cp.Minimize(obj), omega(w, rc) + extra), "mean-variance utility")
    x = np.asarray(w.value, dtype=np.float64)
    if turnover_penalty <= 0.0:
        x = polish_qp(a * (s / scale), b * (m / scale), rc, x)
    return x, rep


@dataclass(frozen=True)
class TargetSolution:
    weights: FloatArray
    report: SolverReport
    binding: bool  # μ_bᵀw at the target (else the GMV on 𝒲 already meets it)


def min_variance_target(mu_b: npt.ArrayLike, cov: npt.ArrayLike, rc: ResolvedConstraints,
                        target_daily: float, *, turnover_penalty: float = 0.0) -> TargetSolution:
    """``argmin_{w∈𝒲} wᵀΣw + κ·½‖w − w̃‖₁  s.t.  μ_bᵀw ≥ target`` (Spec 07 §8.2)."""
    m, s, scale = _prep(mu_b, cov)
    hi = max_return(m, rc)
    if target_daily > hi + 1e-15 * max(1.0, abs(hi)):
        msg = (f"target return {target_daily * TRADING_DAYS:.6g} (annualized) above the maximum "
               f"{hi * TRADING_DAYS:.6g} reachable within the constraints")
        raise InfeasibleConstraintsError(msg, (msg,))
    mscale = float(np.max(np.abs(m))) or 1.0
    f = psd_factor(s / scale)
    w = cp.Variable(rc.n)
    pen, extra = _turnover_term(w, rc, turnover_penalty)
    tgt = min(target_daily, hi - 1e-9 * abs(hi)) if target_daily >= hi else target_daily
    cons = omega(w, rc) + extra + [(m / mscale) @ w >= tgt / mscale]
    obj = cp.sum_squares(f @ w) + turnover_penalty / scale * pen
    rep = solve(cp.Problem(cp.Minimize(obj), cons), "min-variance target")
    x = np.asarray(w.value, dtype=np.float64)
    if turnover_penalty <= 0.0:
        x = polish_qp(2.0 * s / scale, np.zeros(rc.n), rc, x, extra=(m / mscale, tgt / mscale))
    binding = bool(m @ x <= target_daily + 1e-7 * max(abs(target_daily), float(np.max(np.abs(m)))))
    return TargetSolution(x, rep, binding)


@dataclass(frozen=True)
class SharpeSolution:
    weights: FloatArray
    report: SolverReport
    k: float


def max_sharpe_weights(mu: npt.ArrayLike, cov: npt.ArrayLike, rc: ResolvedConstraints) -> SharpeSolution:
    """Charnes-Cooper max-Sharpe on ``𝒲`` (Spec 07 §8.3); ``μ`` in excess of ``r_f``.

    Raises
    ------
    OptimizationError
        No feasible portfolio has a positive expected excess return (ratio undefined),
        or the homogenization scale ``k`` collapses (unbounded ``y``).
    """
    m, s, scale = _prep(mu, cov)
    if max_return(m, rc) <= 0.0:
        raise OptimizationError("no feasible portfolio has positive expected excess return; "
                                "max-Sharpe undefined (Spec 07 E7)")
    mhat = m / float(np.max(np.abs(m)))
    f = psd_factor(s / scale)
    y = cp.Variable(rc.n)
    k = cp.Variable(nonneg=True)
    cons = [mhat @ y == 1.0] + omega(y, rc, k)
    rep = solve(cp.Problem(cp.Minimize(cp.sum_squares(f @ y)), cons), "max-Sharpe")
    kv = float(k.value)
    if not kv > MAX_SHARPE_K_FLOOR:
        raise OptimizationError(f"max-Sharpe homogenization scale k = {kv:.3e} collapsed")
    return SharpeSolution(np.asarray(y.value, dtype=np.float64) / kv, rep, kv)


def sharpe_ratio(w: npt.ArrayLike, mu: npt.ArrayLike, cov: npt.ArrayLike) -> float:
    """Annualized ex-ante Sharpe ``√252·μᵀw/√(wᵀΣw)`` (``μ`` excess, daily)."""
    x = np.asarray(w, dtype=np.float64)
    var = float(x @ np.asarray(cov, dtype=np.float64) @ x)
    if not var > 0.0:
        return float("nan")
    return float(np.sqrt(TRADING_DAYS) * (np.asarray(mu) @ x) / np.sqrt(var))


@dataclass(frozen=True)
class MVFrontier:
    """Mean-variance frontier (daily inputs; annualized outputs)."""

    excess_ann: FloatArray
    vol_ann: FloatArray
    sharpe: FloatArray
    weights: FloatArray  # (P, N')
    tangency: FloatArray | None  # max-Sharpe weights, if defined
    tangency_point: tuple[float, float, float] | None  # (vol_ann, excess_ann, sharpe)


def mv_frontier(mu: npt.ArrayLike, cov: npt.ArrayLike, rc: ResolvedConstraints, *,
                n_points: int = FRONTIER_POINTS) -> MVFrontier:
    """Targets on an even grid from ``μᵀw_GMV(𝒲)`` to ``max_𝒲 μᵀw`` (≤ 20 QPs) + tangency."""
    m, s, _ = _prep(mu, cov)
    w0, _ = gmv_long_only(s, rc)
    lo, hi = float(m @ w0), max_return(m, rc)
    ws = [w0]
    if hi > lo + 1e-12 * max(1.0, abs(hi)):
        for tgt in np.linspace(lo, hi, n_points)[1:]:  # frontier points (non-temporal)
            ws.append(min_variance_target(m, s, rc, float(tgt)).weights)
    w_arr = np.vstack(ws)
    ex = w_arr @ m * TRADING_DAYS
    vol = np.sqrt(np.clip(np.einsum("pi,ij,pj->p", w_arr, s, w_arr), 0.0, None) * TRADING_DAYS)
    sr = np.where(vol > 0, ex / np.where(vol > 0, vol, 1.0), np.nan)
    tan, tp = None, None
    try:
        tan = max_sharpe_weights(m, s, rc).weights
        tv = float(np.sqrt(max(float(tan @ s @ tan), 0.0) * TRADING_DAYS))
        te = float(m @ tan * TRADING_DAYS)
        tp = (tv, te, te / tv if tv > 0 else float("nan"))
    except OptimizationError:
        pass
    return MVFrontier(ex, vol, sr, w_arr, tan, tp)
