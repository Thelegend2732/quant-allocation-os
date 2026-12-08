"""Constraint engine (Spec 06 §5): limits, feasibility, projection and finalization.

All limits are linear in ``w``, so the feasible set ``Ω`` is a polyhedron and every
allocator's problem stays LP / QP / SOCP / exponential cone. Bounds and group
limits are resolved on the **eligible** assets (canonical order) at the decision
date; turnover is measured against drifted pre-trade weights (§5.5).
"""

from __future__ import annotations

import time
import warnings
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Literal

import cvxpy as cp
import numpy as np
import numpy.typing as npt
from pydantic import BaseModel, ConfigDict, field_validator, model_validator

from quant_os.core.constants import (
    BINDING_TOL,
    CONSTRAINT_TOL,
    DEFAULT_SOLVER,
    WEIGHT_ZERO_THRESHOLD,
)
from quant_os.core.errors import (
    ConfigurationError,
    InfeasibleConstraintsError,
    NumericalWarning,
    OptimizationError,
)
from quant_os.data.registry import ASSET_GROUPS
from quant_os.optimizers.base import ConstraintReport, ConstraintStatus, SolverReport

FloatArray = npt.NDArray[np.float64]

# Clarabel tolerances: tighter than the defaults (1e-8) so that solutions meet
# CONSTRAINT_TOL after finalization and match closed forms to ~1e-8.
SOLVER_SETTINGS: dict[str, float] = {
    "tol_gap_abs": 1e-10,
    "tol_gap_rel": 1e-10,
    "tol_feas": 1e-10,
}
_TURNOVER_MARGIN = 1e-9  # absolute slack added to a relaxed cap (keeps the LP non-degenerate)
PROJECTION_FLOOR = 1e-4  # relative-deviation denominator floor (Spec 06 Rev 1): 1 bp


class GroupLimit(BaseModel):
    """``lower ≤ Σ_{i∈g} w_i ≤ upper`` over the eligible members of a group (Spec 06 §5.1)."""

    model_config = ConfigDict(frozen=True)

    by: Literal["asset_class", "asset_group", "assets"]
    value: str | tuple[str, ...]
    lower: float = 0.0
    upper: float = 1.0

    @model_validator(mode="after")
    def _check(self) -> GroupLimit:
        if not 0.0 <= self.lower <= self.upper <= 1.0:
            raise ValueError("group limits need 0 <= lower <= upper <= 1")
        if (self.by == "assets") != isinstance(self.value, tuple):
            raise ValueError("by='assets' takes a tuple of tickers; other modes a string")
        return self


class ConstraintSet(BaseModel):
    """Portfolio limits shared by every allocator (Spec 06 §5.1)."""

    model_config = ConfigDict(frozen=True)

    long_only: bool = True
    default_bounds: tuple[float, float] = (0.0, 1.0)
    bounds: dict[str, tuple[float, float]] = {}
    groups: dict[str, GroupLimit] = {}
    max_turnover: float | None = None
    name: str = "long_only"

    @field_validator("default_bounds")
    @classmethod
    def _db(cls, v: tuple[float, float]) -> tuple[float, float]:
        if not 0.0 <= v[0] <= v[1] <= 1.0:
            raise ValueError("bounds need 0 <= lower <= upper <= 1")
        return v

    @field_validator("bounds")
    @classmethod
    def _b(cls, v: dict[str, tuple[float, float]]) -> dict[str, tuple[float, float]]:
        for a, (lo, hi) in v.items():
            if not 0.0 <= lo <= hi <= 1.0:
                raise ValueError(f"bounds of {a} need 0 <= lower <= upper <= 1")
        return v

    @field_validator("max_turnover")
    @classmethod
    def _t(cls, v: float | None) -> float | None:
        if v is not None and not (v >= 0.0 and np.isfinite(v)):
            raise ValueError("max_turnover must be finite and >= 0")
        return v


def constraint_preset(name: Literal["long_only", "policy"]) -> ConstraintSet:
    """Presets of Spec 06 §6 (Q6)."""
    if name == "long_only":
        return ConstraintSet()
    if name == "policy":
        return ConstraintSet(
            name="policy",
            default_bounds=(0.0, 0.25),
            groups={
                "rates_short": GroupLimit(by="asset_class", value="rates_short", upper=0.10),
                "equity": GroupLimit(by="asset_group", value="equity", upper=0.60),
                "govt": GroupLimit(by="asset_group", value="govt", upper=0.60),
                "credit": GroupLimit(by="asset_group", value="credit", upper=0.35),
                "real_assets": GroupLimit(by="asset_group", value="real_assets", upper=0.25),
            },
            max_turnover=0.20,
        )
    raise ValueError(f"unknown preset {name!r}")


@dataclass(frozen=True)
class ResolvedConstraints:
    """``Ω`` on the eligible assets (canonical order), ready for a solver (§5.3)."""

    name: str
    assets: tuple[str, ...]
    lower: FloatArray
    upper: FloatArray
    group_names: tuple[str, ...]
    group_matrix: FloatArray  # (g, n) 0/1
    group_lower: FloatArray
    group_upper: FloatArray
    dropped: tuple[str, ...]
    w_ref: FloatArray | None  # drifted pre-trade weights on the eligible assets
    forced: float  # pre-trade weight on assets no longer eligible (forced sale)
    tau: float | None  # configured one-way cap
    l1_cap: float | None  # bound on Σ_E |w − w_ref| (= 2τ + s, possibly relaxed)
    relaxed: bool = False

    @property
    def n(self) -> int:
        return len(self.assets)

    @property
    def has_box(self) -> bool:
        return bool((self.lower > 0.0).any() or (self.upper < 1.0).any())

    @property
    def is_trivial(self) -> bool:
        """Only long-only + full investment (Spec 00 §5 plain clean-up applies)."""
        return not self.has_box and not self.group_names and self.l1_cap is None

    @property
    def effective_tau(self) -> float | None:
        if self.l1_cap is None:
            return None
        return max(0.0, (self.l1_cap - self.forced) / 2.0)

    def without_turnover(self) -> ResolvedConstraints:
        return ResolvedConstraints(self.name, self.assets, self.lower, self.upper,
                                   self.group_names, self.group_matrix, self.group_lower,
                                   self.group_upper, self.dropped, self.w_ref, self.forced,
                                   None, None, False)

    def with_cap(self, cap: float, relaxed: bool) -> ResolvedConstraints:
        return ResolvedConstraints(self.name, self.assets, self.lower, self.upper,
                                   self.group_names, self.group_matrix, self.group_lower,
                                   self.group_upper, self.dropped, self.w_ref, self.forced,
                                   self.tau, cap, relaxed)


def trivial_constraints(assets: Sequence[str]) -> ResolvedConstraints:
    """Long-only, fully invested ``Ω`` (used for NCO sub-problems)."""
    n = len(assets)
    return ResolvedConstraints("long_only", tuple(assets), np.zeros(n), np.ones(n), (),
                               np.zeros((0, n)), np.zeros(0), np.zeros(0), (), None, 0.0,
                               None, None)


def _members(limit: GroupLimit, eligible: Sequence[str], classes: Mapping[str, str]) -> list[str]:
    if limit.by == "assets":
        return [a for a in eligible if a in set(limit.value)]  # type: ignore[arg-type]
    missing = [a for a in eligible if a not in classes]
    if missing:
        raise ConfigurationError(f"asset_class unknown for {missing}: needed by group limits")
    if limit.by == "asset_class":
        return [a for a in eligible if classes[a] == limit.value]
    return [a for a in eligible if ASSET_GROUPS.get(classes[a]) == limit.value]


def resolve_constraints(
    constraints: ConstraintSet,
    eligible: Sequence[str],
    asset_classes: Mapping[str, str],
    *,
    universe: Sequence[str] | None = None,
    w_prev: npt.ArrayLike | None = None,
) -> ResolvedConstraints:
    """Express ``constraints`` on ``eligible`` (canonical order) without checking feasibility."""
    if not constraints.long_only:
        raise ConfigurationError("only long-only portfolios are supported (Spec 06 Q7)")
    el = tuple(eligible)
    n = len(el)
    lo = np.full(n, constraints.default_bounds[0])
    hi = np.full(n, constraints.default_bounds[1])
    for i, a in enumerate(el):
        if a in constraints.bounds:
            lo[i], hi[i] = constraints.bounds[a]
    names, rows, gl, gu, dropped = [], [], [], [], []
    for g, lim in constraints.groups.items():  # a handful of groups (non-temporal)
        mem = set(_members(lim, el, asset_classes))
        if not mem:
            dropped.append(g)
            continue
        names.append(g)
        rows.append([1.0 if a in mem else 0.0 for a in el])
        gl.append(lim.lower)
        gu.append(lim.upper)
    w_ref, forced, cap = None, 0.0, None
    if w_prev is not None:
        uni = tuple(universe) if universe is not None else el
        wp = np.asarray(w_prev, dtype=np.float64)
        if wp.shape != (len(uni),):
            raise ValueError("w_prev must be aligned with the universe")
        pos = {a: i for i, a in enumerate(uni)}
        w_ref = np.array([wp[pos[a]] for a in el], dtype=np.float64)
        forced = float(max(0.0, wp.sum() - w_ref.sum()))
        if constraints.max_turnover is not None:
            cap = 2.0 * constraints.max_turnover + forced
    return ResolvedConstraints(
        name=constraints.name, assets=el, lower=lo, upper=hi, group_names=tuple(names),
        group_matrix=np.array(rows, dtype=np.float64).reshape(len(rows), n),
        group_lower=np.array(gl, dtype=np.float64), group_upper=np.array(gu, dtype=np.float64),
        dropped=tuple(dropped), w_ref=w_ref, forced=forced,
        tau=constraints.max_turnover if w_prev is not None else None, l1_cap=cap,
    )


# ----------------------------------------------------------------------- cvxpy helpers


def omega(w: cp.Expression, rc: ResolvedConstraints, k: cp.Expression | float = 1.0) -> list:
    """cvxpy constraints for ``w ∈ k·Ω`` (``k = 1`` plain, ``k`` variable = homogenized)."""
    cons = [cp.sum(w) == k, w >= rc.lower * k]
    if (rc.upper < 1.0).any():
        cons.append(w <= rc.upper * k)
    if rc.group_names:
        cons += [rc.group_matrix @ w >= rc.group_lower * k, rc.group_matrix @ w <= rc.group_upper * k]
    if rc.l1_cap is not None and rc.w_ref is not None:
        t = cp.Variable(rc.n, nonneg=True)
        cons += [t >= w - rc.w_ref * k, t >= rc.w_ref * k - w, cp.sum(t) <= rc.l1_cap * k]
    return cons


def solve(problem: cp.Problem, what: str) -> SolverReport:
    """Solve with ``DEFAULT_SOLVER``; any final status other than ``optimal`` raises (Spec 00 §5).

    First pass at the tight ``SOLVER_SETTINGS``; if CLARABEL reports
    ``optimal_inaccurate`` there, one second pass at its default tolerances (1e-8) —
    same solver, same problem (Spec 06 Rev 1). Finalization then re-verifies every
    constraint at ``CONSTRAINT_TOL`` regardless of the pass used.
    """
    t0 = time.perf_counter()
    used = dict(SOLVER_SETTINGS)
    prob = problem
    for i, settings in enumerate((SOLVER_SETTINGS, {})):  # at most two passes (not a data loop)
        if i == 1:
            # A fresh Problem: re-solving the same object keeps the cached tight settings.
            # Variables are shared, so callers read the second-pass solution as usual.
            prob = cp.Problem(problem.objective, problem.constraints)
        used = dict(settings) or {"tol_gap_abs": 1e-8, "tol_gap_rel": 1e-8, "tol_feas": 1e-8}
        try:
            with warnings.catch_warnings():  # optimal_inaccurate is handled below, not warned
                warnings.filterwarnings("ignore", message="Solution may be inaccurate")
                prob.solve(solver=DEFAULT_SOLVER, **settings)
        except cp.SolverError as exc:
            raise OptimizationError(f"{what}: solver failure ({exc})") from exc
        if str(prob.status) != cp.OPTIMAL_INACCURATE:
            break
    problem = prob
    status = str(problem.status)
    if status in (cp.INFEASIBLE, cp.INFEASIBLE_INACCURATE):
        raise InfeasibleConstraintsError(f"{what}: problem infeasible", (f"{what}: {status}",))
    if status != cp.OPTIMAL:
        raise OptimizationError(f"{what}: solver status {status!r}")
    stats = problem.solver_stats
    return SolverReport(
        solver=DEFAULT_SOLVER, status=status,
        objective=None if problem.value is None else float(problem.value),
        iterations=getattr(stats, "num_iters", None),
        solve_time_s=time.perf_counter() - t0, tolerances=used,
    )


# --------------------------------------------------------------------------- membership


def violations(w: npt.ArrayLike, rc: ResolvedConstraints, tol: float = CONSTRAINT_TOL) -> list[str]:
    """Names of constraints that ``w`` (eligible, canonical order) violates beyond ``tol``."""
    x = np.asarray(w, dtype=np.float64)
    out: list[str] = []
    if abs(x.sum() - 1.0) > tol:
        out.append("budget")
    if (x < rc.lower - tol).any():
        out += [f"lower:{a}" for a, v in zip(rc.assets, x < rc.lower - tol, strict=True) if v]
    if (x > rc.upper + tol).any():
        out += [f"upper:{a}" for a, v in zip(rc.assets, x > rc.upper + tol, strict=True) if v]
    if rc.group_names:
        s = rc.group_matrix @ x
        out += [f"group:{g}" for g, v, lo, hi in zip(rc.group_names, s, rc.group_lower,
                                                      rc.group_upper, strict=True)
                if v < lo - tol or v > hi + tol]
    if rc.l1_cap is not None and rc.w_ref is not None:
        if float(np.abs(x - rc.w_ref).sum()) > rc.l1_cap + tol:
            out.append("turnover")
    return out


def in_omega(w: npt.ArrayLike, rc: ResolvedConstraints, tol: float = CONSTRAINT_TOL) -> bool:
    return not violations(w, rc, tol)


# -------------------------------------------------------------------------- feasibility


def _analytic_diagnosis(rc: ResolvedConstraints) -> list[str]:
    diag: list[str] = []
    if rc.lower.sum() > 1.0 + CONSTRAINT_TOL:
        diag.append(f"budget vs box: sum of lower bounds {rc.lower.sum():.6g} > 1")
    if rc.upper.sum() < 1.0 - CONSTRAINT_TOL:
        diag.append(f"budget vs box: sum of upper bounds {rc.upper.sum():.6g} < 1")
    for g, row, lo, hi in zip(rc.group_names, rc.group_matrix, rc.group_lower, rc.group_upper,
                              strict=True):
        if lo > hi:
            diag.append(f"group {g}: lower {lo} > upper {hi}")
        if row @ rc.lower > hi + CONSTRAINT_TOL:
            diag.append(f"group {g}: member lower bounds sum {row @ rc.lower:.6g} > upper {hi}")
        if row @ rc.upper < lo - CONSTRAINT_TOL:
            diag.append(f"group {g}: member upper bounds sum {row @ rc.upper:.6g} < lower {lo}")
    return diag


def _min_l1_distance(rc: ResolvedConstraints) -> float:
    """``min Σ_E |w − w_ref|`` over ``Ω`` without turnover (LP)."""
    base = rc.without_turnover()
    assert rc.w_ref is not None
    w = cp.Variable(rc.n)
    t = cp.Variable(rc.n, nonneg=True)
    prob = cp.Problem(cp.Minimize(cp.sum(t)), omega(w, base) + [t >= w - rc.w_ref, t >= rc.w_ref - w])
    solve(prob, "minimum turnover")
    return float(np.abs(np.asarray(w.value) - rc.w_ref).sum())


def check_feasibility(
    constraints: ConstraintSet,
    eligible: Sequence[str],
    asset_classes: Mapping[str, str],
    *,
    universe: Sequence[str] | None = None,
    w_prev: npt.ArrayLike | None = None,
) -> ResolvedConstraints:
    """Resolve, check and (for turnover only) relax ``Ω`` (Spec 06 §5.4–5.5).

    Raises
    ------
    InfeasibleConstraintsError
        Box / group limits admit no portfolio (analytic diagnosis, then a phase-1 LP
        when groups exist — box + budget alone are decided exactly by the analytic test).
    """
    rc = resolve_constraints(constraints, eligible, asset_classes, universe=universe, w_prev=w_prev)
    if rc.n == 0:
        raise InfeasibleConstraintsError("no eligible asset", ("empty universe",))
    diag = _analytic_diagnosis(rc)
    if diag:
        raise InfeasibleConstraintsError("; ".join(diag), tuple(diag))
    if rc.group_names:
        w = cp.Variable(rc.n)
        prob = cp.Problem(cp.Minimize(0), omega(w, rc.without_turnover()))
        try:
            solve(prob, "phase-1 feasibility")
        except InfeasibleConstraintsError as exc:
            msg = "group/box combination infeasible (phase-1 LP)"
            raise InfeasibleConstraintsError(msg, (msg,)) from exc
    if rc.l1_cap is not None and rc.w_ref is not None:
        start_ok = rc.forced <= 0.0 and in_omega(rc.w_ref / rc.w_ref.sum(), rc.without_turnover()) \
            and abs(rc.w_ref.sum() - 1.0) <= CONSTRAINT_TOL
        d_min = 0.0 if start_ok else _min_l1_distance(rc)
        if d_min > rc.l1_cap + 1e-12:
            warnings.warn(
                f"turnover cap {rc.tau} unreachable after drift/forced sales: relaxed to "
                f"{max(0.0, (d_min - rc.forced) / 2):.6g} (Spec 06 §5.5)",
                NumericalWarning, stacklevel=2)
            return rc.with_cap(d_min + _TURNOVER_MARGIN, relaxed=True)
    return rc


# --------------------------------------------------------------------------- projection


def project_weights(w0: npt.ArrayLike, rc: ResolvedConstraints) -> tuple[FloatArray, float, SolverReport | None]:
    """Nearest point of ``Ω`` in relative deviation ``‖(w − w⁰) ⊘ w⁰‖₂`` (Spec 06 §5.6),
    solved as the equivalent QP ``min ‖d ⊙ (w − w⁰)‖₂²`` with ``d ∝ 1/s``, ``s = max(w⁰, 1e-4)``.

    Returns ``w⁰`` itself (no solver call) when it already lies in ``Ω``. The
    denominator is floored at ``PROJECTION_FLOOR`` (1 bp): near-zero heuristic weights
    (e.g. NCO-GMV corners at 1e-9) would otherwise make the SOCP ill-conditioned, and
    moving a (near-)zero weight stays strongly penalized.
    """
    x0 = np.asarray(w0, dtype=np.float64)
    if in_omega(x0, rc):
        return x0, 0.0, None
    scale = np.maximum(x0, PROJECTION_FLOOR)
    # Same minimizer as ‖(w − w⁰) ⊘ s‖₂, posed as a QP with weights d = min(s)/s ∈ (0, 1]:
    # the SOCP form stalls at optimal_inaccurate when w⁰ is close to Ω, and raw 1/s² weights
    # (up to 1e8) swamp the budget row's feasibility tolerance. A second solve rescales the
    # objective by its first-pass optimum so it is O(1) at the solution and CLARABEL's
    # absolute gap tolerance is also a relative one (Spec 06 Rev 1).
    d = float(scale.min()) / scale
    w = cp.Variable(rc.n)
    rep = None
    for _ in range(2):  # two passes (scaling), not a data loop
        prob = cp.Problem(cp.Minimize(cp.sum_squares(cp.multiply(d, w - x0))), omega(w, rc))
        rep = solve(prob, "projection")
        opt = float(rep.objective) if rep.objective is not None else 0.0
        if not opt > 0.0 or 0.1 <= opt <= 10.0:
            break
        d = d / np.sqrt(opt)
    x = np.asarray(w.value, dtype=np.float64)
    return x, float(np.abs(x - x0).sum()), rep


# ------------------------------------------------------------------------- finalization


def _redistribute(x: FloatArray, rc: ResolvedConstraints) -> FloatArray:
    """Spread ``1 − Σx`` over assets with slack, proportionally (Spec 00 Rev 2 R1 step 3)."""
    x = x.copy()
    # Water-filling over at most n rounds (assets, not dates): each round saturates ≥ 1 asset
    # or places the whole residual.
    for _ in range(rc.n + 1):
        r = 1.0 - x.sum()
        if abs(r) <= 1e-15:
            break
        if r > 0:
            room = rc.upper - x
            cand = (room > 0) & (x > 0)
            if not cand.any():
                cand = room > 0
                share = room * cand
            else:
                share = x * cand
            if not cand.any():
                break
            add = r * share / share.sum()
            x = np.where(cand, np.minimum(x + add, rc.upper), x)
        else:
            room = x - rc.lower
            cand = room > 0
            if not cand.any():
                break
            x = np.where(cand, x + r * room / room.sum(), x)
    return x


def _restore(x: FloatArray, rc: ResolvedConstraints, zeroed: npt.NDArray[np.bool_]) -> FloatArray:
    """Step 3 fallback (Spec 06 Rev 1): nearest point of ``Ω`` with zeroed assets kept at 0.

    Proportional redistribution respects the boxes but can push a binding group or the
    turnover cap over its limit; the residual (≤ N'·1e-6) is then placed by the QP
    ``min ‖w − x‖₂²  s.t.  w ∈ Ω, w_Z = 0`` instead.
    """
    w = cp.Variable(rc.n)
    cons = omega(w, rc)
    if zeroed.any():
        cons.append(w[np.flatnonzero(zeroed)] == 0.0)
    solve(cp.Problem(cp.Minimize(cp.sum_squares(w - x) * 1e6), cons), "finalization")
    out = np.asarray(w.value, dtype=np.float64)
    out[zeroed] = 0.0
    out = np.clip(out, rc.lower, rc.upper)
    return out


def finalize_weights(w: npt.ArrayLike, rc: ResolvedConstraints) -> FloatArray:
    """Output-stage clean-up that never breaks a bound (Spec 00 Rev 2, Spec 06 §5.7).

    1. zero ``|w_i| < WEIGHT_ZERO_THRESHOLD`` unless ``l_i > 0``;
    2. clip to ``[l_i, u_i]``;
    3. redistribute the residual proportionally among assets with slack — or, when that
       would break a group or turnover limit, place it by the small QP of ``_restore``;
    4. verify every constraint within ``CONSTRAINT_TOL`` — else ``OptimizationError``.

    With only long-only + budget this is the plain Spec 00 §5 renormalization. An input
    already clean (nothing zeroed or clipped, ``|Σw − 1| ≤ 1e-12``) is returned unchanged.
    """
    x0 = np.asarray(w, dtype=np.float64)
    if x0.shape != (rc.n,) or not np.isfinite(x0).all():
        raise OptimizationError("weights must be finite and aligned with the eligible assets")
    tiny = (np.abs(x0) < WEIGHT_ZERO_THRESHOLD) & (rc.lower <= 0.0) & (x0 != 0.0)
    x = np.where(tiny, 0.0, x0)
    clipped = np.clip(x, rc.lower, rc.upper)
    changed = bool(tiny.any()) or not np.array_equal(clipped, x)
    x = clipped
    if changed or abs(x.sum() - 1.0) > 1e-12:
        if x.sum() <= 0.0:
            raise OptimizationError("all weights vanished at finalization")
        x = x / x.sum() if rc.is_trivial else _redistribute(x, rc)
        if not rc.is_trivial and violations(x, rc):
            x = _restore(x, rc, zeroed=(x == 0.0) & (rc.lower <= 0.0))
    bad = violations(x, rc)
    if bad or (x < 0.0).any():
        raise OptimizationError(f"finalized weights violate constraints: {bad or ['w >= 0']}")
    return x


# ------------------------------------------------------------------------------ report


def constraint_report(w: npt.ArrayLike, rc: ResolvedConstraints, *,
                      projection_distance: float = 0.0) -> ConstraintReport:
    """Value, bound, slack and binding flag of every non-trivial constraint (§4.4)."""
    x = np.asarray(w, dtype=np.float64)
    items: list[ConstraintStatus] = []

    def add(name: str, value: float, lo: float, hi: float, check_lo: bool) -> None:
        slack = hi - value if not check_lo else min(hi - value, value - lo)
        items.append(ConstraintStatus(name=name, value=value, lower=lo, upper=hi, slack=slack,
                                      binding=slack <= BINDING_TOL))

    for a, v, lo, hi in zip(rc.assets, x, rc.lower, rc.upper, strict=True):
        if hi < 1.0 or lo > 0.0:
            add(f"box:{a}", float(v), float(lo), float(hi), lo > 0.0)
    for g, row, lo, hi in zip(rc.group_names, rc.group_matrix, rc.group_lower, rc.group_upper,
                              strict=True):
        add(f"group:{g}", float(row @ x), float(lo), float(hi), lo > 0.0)
    if rc.l1_cap is not None and rc.w_ref is not None:
        add("turnover", float(np.abs(x - rc.w_ref).sum()), 0.0, float(rc.l1_cap), False)
    return ConstraintReport(
        preset=rc.name, items=tuple(items), dropped=rc.dropped,
        projection_distance=projection_distance, turnover_cap_relaxed=rc.relaxed,
        turnover_cap=rc.effective_tau,
    )


# ------------------------------------------------------------------------------- drift


def drift_weights(w_prev: npt.ArrayLike, growth: npt.ArrayLike) -> FloatArray:
    """Pre-trade weights ``w̃_i = w_i(1 + G_i) / Σ_j w_j(1 + G_j)`` (Spec 06 §5.5).

    ``growth`` is the cumulative simple return per asset since execution; NaN (no
    price, e.g. an asset that stopped trading) is treated as a frozen value (``G = 0``).
    """
    w = np.asarray(w_prev, dtype=np.float64)
    g = np.nan_to_num(np.asarray(growth, dtype=np.float64), nan=0.0)
    if w.shape != g.shape:
        raise ValueError("w_prev and growth must have the same shape")
    if (g <= -1.0).any():
        raise ValueError("cumulative simple returns must be > -1")
    v = w * (1.0 + g)
    return v / v.sum()


def full_turnover(w: npt.ArrayLike, w_prev: npt.ArrayLike) -> float:
    """One-way turnover ``½ Σ |w − w̃|`` over the full universe (forced trades included)."""
    return 0.5 * float(np.abs(np.asarray(w, dtype=np.float64) - np.asarray(w_prev, dtype=np.float64)).sum())
