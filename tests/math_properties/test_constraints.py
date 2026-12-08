"""Spec 06 §13.2 (C1–C6), §5.7 / Spec 00 Rev 2: constraint engine."""

from __future__ import annotations

import warnings

import cvxpy as cp
import numpy as np
import pytest
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st
from scipy.optimize import linprog, minimize

from quant_os.core.errors import (
    ConfigurationError,
    InfeasibleConstraintsError,
    NumericalWarning,
    OptimizationError,
)
from quant_os.data.registry import ASSET_CLASSES, ASSET_GROUPS
from quant_os.optimizers import (
    ConstraintSet,
    GroupLimit,
    check_feasibility,
    constraint_preset,
    drift_weights,
    finalize_weights,
    project_weights,
    resolve_constraints,
)
from quant_os.optimizers.constraints import (
    PROJECTION_FLOOR,
    constraint_report,
    full_turnover,
    in_omega,
    omega,
    solve,
    violations,
)
from tests.opt_helpers import CLASSES, TICKERS

SET = settings(max_examples=30, deadline=None, suppress_health_check=[HealthCheck.too_slow])


def _random_feasible_set(seed: int, n: int) -> tuple[ConstraintSet, tuple[str, ...], np.ndarray]:
    """Sample a feasible point first, then bounds and group limits around it (§13 generators)."""
    rng = np.random.default_rng(seed)
    assets = TICKERS[:n]
    x = rng.dirichlet(np.ones(n))
    lo = np.clip(x - rng.uniform(0, 0.2, n), 0, None) * (rng.uniform(size=n) < 0.5)
    hi = np.clip(x + rng.uniform(0, 0.2, n), None, 1.0)
    bounds = {a: (float(lo[i]), float(hi[i])) for i, a in enumerate(assets)}
    groups = {}
    for g in ("equity", "govt", "credit", "real_assets"):
        idx = [i for i, a in enumerate(assets) if ASSET_GROUPS[CLASSES[a]] == g]
        if idx:
            s = float(x[idx].sum())
            groups[g] = GroupLimit(by="asset_group", value=g, lower=max(0.0, s - rng.uniform(0, 0.1)),
                                   upper=min(1.0, s + rng.uniform(0, 0.1)))
    return ConstraintSet(bounds=bounds, groups=groups, name="random"), assets, x


def _phase1_lp(rc) -> bool:
    """Independent feasibility check with scipy HiGHS (C1)."""
    n = rc.n
    a_ub = np.vstack([rc.group_matrix, -rc.group_matrix]) if rc.group_names else None
    b_ub = np.concatenate([rc.group_upper, -rc.group_lower]) if rc.group_names else None
    res = linprog(np.zeros(n), A_ub=a_ub, b_ub=b_ub, A_eq=np.ones((1, n)), b_eq=[1.0],
                  bounds=list(zip(rc.lower, rc.upper, strict=True)), method="highs")
    return res.status == 0


# ------------------------------------------------------------------------------- C1


@SET
@given(seed=st.integers(0, 10_000), n=st.integers(2, 14), shrink=st.floats(0.0, 1.0))
def test_c1_checker_agrees_with_phase1_lp(seed: int, n: int, shrink: float) -> None:
    cs, assets, _ = _random_feasible_set(seed, n)
    # Shrink every upper bound: some sets become infeasible, the checker must agree.
    cs = cs.model_copy(update={"bounds": {a: (lo, max(lo, hi * shrink)) for a, (lo, hi) in cs.bounds.items()}})
    rc = resolve_constraints(cs, assets, CLASSES)
    lp_ok = _phase1_lp(rc)
    try:
        check_feasibility(cs, assets, CLASSES)
        ours = True
    except InfeasibleConstraintsError:
        ours = False
    assert ours == lp_ok


def test_c1_diagnosis_box_sum_below_one() -> None:
    cs = ConstraintSet(default_bounds=(0.0, 0.2))
    with pytest.raises(InfeasibleConstraintsError) as exc:
        check_feasibility(cs, TICKERS[:4], CLASSES)
    assert any("sum of upper bounds" in d for d in exc.value.diagnosis)


def test_c1_diagnosis_lower_bounds_above_one() -> None:
    cs = ConstraintSet(default_bounds=(0.3, 1.0))
    with pytest.raises(InfeasibleConstraintsError) as exc:
        check_feasibility(cs, TICKERS[:4], CLASSES)
    assert any("sum of lower bounds" in d for d in exc.value.diagnosis)


def test_c1_diagnosis_group_lower_above_member_uppers() -> None:
    cs = ConstraintSet(default_bounds=(0.0, 0.3),
                       groups={"eq": GroupLimit(by="asset_group", value="equity", lower=0.7)})
    with pytest.raises(InfeasibleConstraintsError) as exc:  # 2 equities × 0.3 < 0.7
        check_feasibility(cs, ("SPY", "IWM", "TLT", "IEF"), CLASSES)
    assert any("group eq" in d and "member upper" in d for d in exc.value.diagnosis)


def test_c1_group_lower_above_upper_rejected_at_construction() -> None:
    with pytest.raises(ValueError):
        GroupLimit(by="asset_group", value="equity", lower=0.6, upper=0.4)


def test_c1_overlapping_groups_only_lp_catches() -> None:
    """Each limit is satisfiable alone; together with the budget they are not."""
    cs = ConstraintSet(groups={
        "a": GroupLimit(by="assets", value=("SPY", "IWM"), lower=0.7),
        "b": GroupLimit(by="assets", value=("IWM", "TLT"), lower=0.7),
        "c": GroupLimit(by="assets", value=("IWM",), upper=0.1),
    })
    rc = resolve_constraints(cs, ("SPY", "IWM", "TLT"), CLASSES)
    assert not _phase1_lp(rc)
    with pytest.raises(InfeasibleConstraintsError) as exc:
        check_feasibility(cs, ("SPY", "IWM", "TLT"), CLASSES)
    assert "phase-1" in exc.value.diagnosis[0]


def test_c1_empty_eligible_set() -> None:
    with pytest.raises(InfeasibleConstraintsError):
        check_feasibility(ConstraintSet(), (), CLASSES)


def test_short_only_rejected() -> None:
    with pytest.raises(ConfigurationError):
        resolve_constraints(ConstraintSet(long_only=False), TICKERS[:3], CLASSES)


def test_unknown_asset_class_for_group_limits() -> None:
    cs = ConstraintSet(groups={"eq": GroupLimit(by="asset_group", value="equity", upper=0.5)})
    with pytest.raises(ConfigurationError):
        resolve_constraints(cs, ("SPY", "XXX"), CLASSES)


# ------------------------------------------------------------------------------- C2


def _slsqp_projection(x0: np.ndarray, rc, starts: list[np.ndarray]) -> float | None:
    """Best feasible objective found by SLSQP (test-local reference, C2) from ``starts``."""
    scale = np.maximum(x0, PROJECTION_FLOOR)

    def f(w: np.ndarray) -> float:
        return float((((w - x0) / scale) ** 2).sum())

    norm = max(f(starts[0]), 1e-12)  # O(1) objective for SLSQP's absolute tolerances
    cons = [{"type": "eq", "fun": lambda w: w.sum() - 1.0}]
    for row, lo, hi in zip(rc.group_matrix, rc.group_lower, rc.group_upper, strict=True):
        cons += [{"type": "ineq", "fun": lambda w, r=row, h=hi: h - r @ w},
                 {"type": "ineq", "fun": lambda w, r=row, lo_=lo: r @ w - lo_}]
    best = None
    for x_start in starts:  # two starting points
        res = minimize(lambda w: f(w) / norm, x_start, method="SLSQP",
                       bounds=list(zip(rc.lower, rc.upper, strict=True)), constraints=cons,
                       options={"ftol": 1e-15, "maxiter": 2000})
        if in_omega(res.x, rc, 1e-9):
            best = f(res.x) if best is None else min(best, f(res.x))
    return best


@SET
@given(seed=st.integers(0, 10_000), n=st.integers(2, 14))
def test_c2_projection_feasible_idempotent_optimal(seed: int, n: int) -> None:
    rng = np.random.default_rng(seed)
    cs = constraint_preset("policy").model_copy(update={"max_turnover": None})
    assets = TICKERS[:n]
    try:
        rc = check_feasibility(cs, assets, CLASSES)
    except InfeasibleConstraintsError:
        return  # too few assets for a 25% cap
    x0 = rng.dirichlet(np.full(n, 0.5))
    w, dist, _ = project_weights(x0, rc)
    assert in_omega(w, rc, 1e-8)
    assert dist == pytest.approx(np.abs(w - x0).sum())
    w2, dist2, rep2 = project_weights(w, rc)
    assert rep2 is None and dist2 == 0.0
    np.testing.assert_array_equal(w2, w)
    z = np.clip(x0, rc.lower, rc.upper)
    theirs = _slsqp_projection(x0, rc, [w, z / z.sum()])
    scale = np.maximum(x0, PROJECTION_FLOOR)
    ours = float((((w - x0) / scale) ** 2).sum())
    assert theirs is not None
    assert ours <= theirs * (1 + 1e-6) + 1e-12  # SLSQP cannot improve on the QP optimum


def test_c2_identity_on_feasible_input_is_exact() -> None:
    rc = check_feasibility(ConstraintSet(default_bounds=(0.0, 0.5)), TICKERS[:4], CLASSES)
    x0 = np.array([0.1, 0.2, 0.3, 0.4])
    w, dist, rep = project_weights(x0, rc)
    assert w is x0 or np.array_equal(w, x0)
    assert dist == 0.0 and rep is None


def test_c2_projection_handles_near_zero_weights() -> None:
    """Rev 1: NCO-GMV corners at 1e-20 with a binding cap stay solvable and feasible."""
    assets = ("DBC", "EEM", "EFA", "GLD", "IEF", "IWM", "LQD", "SHY", "SPY", "TIP", "TLT", "VNQ")
    x0 = np.full(12, 1e-20)
    x0[0], x0[7] = 1.4e-3, 1.0 - 1.4e-3 - 10e-20
    w_ref = np.full(12, 1 / 11)
    w_ref[0] = 0.0
    cs = constraint_preset("policy")
    rc = check_feasibility(cs, assets, CLASSES, universe=assets, w_prev=w_ref)
    w, _, rep = project_weights(x0, rc)
    assert rep is not None and rep.status == "optimal"
    assert in_omega(w, rc, 1e-8)


# ------------------------------------------------------------------------------- C3


def test_c3_zero_turnover_keeps_drifted_weights() -> None:
    assets = TICKERS[:5]
    w_ref = np.array([0.1, 0.2, 0.3, 0.15, 0.25])
    rc = check_feasibility(ConstraintSet(max_turnover=0.0), assets, CLASSES, w_prev=w_ref)
    w, _, _ = project_weights(np.full(5, 0.2), rc)
    np.testing.assert_allclose(finalize_weights(w, rc), w_ref, atol=1e-8)


def test_c3_large_cap_equals_uncapped() -> None:
    assets = TICKERS[:5]
    w_ref = np.array([0.1, 0.2, 0.3, 0.15, 0.25])
    x0 = np.array([0.5, 0.3, 0.1, 0.05, 0.05])
    base = ConstraintSet(default_bounds=(0.0, 0.4))
    rc_cap = check_feasibility(base.model_copy(update={"max_turnover": 1.0}), assets, CLASSES,
                               w_prev=w_ref)
    rc_free = check_feasibility(base, assets, CLASSES)
    np.testing.assert_allclose(project_weights(x0, rc_cap)[0], project_weights(x0, rc_free)[0],
                               atol=1e-8)


def test_c3_forced_sale_is_exempt() -> None:
    """An asset leaving the universe with weight s never makes τ = 0 infeasible."""
    universe = TICKERS[:4]
    w_prev = np.array([0.3, 0.3, 0.1, 0.3])  # EEM (index 3) leaves
    eligible = TICKERS[:3]
    with warnings.catch_warnings():
        warnings.simplefilter("error", NumericalWarning)
        rc = check_feasibility(ConstraintSet(max_turnover=0.0), eligible, CLASSES,
                               universe=universe, w_prev=w_prev)
    assert rc.forced == pytest.approx(0.3) and not rc.relaxed
    w, _, _ = project_weights(np.full(3, 1 / 3), rc)
    w = finalize_weights(w, rc)
    # The sale proceeds are spread; the eligible trades use exactly the forced mass.
    assert np.abs(w - rc.w_ref).sum() <= rc.l1_cap + 1e-8
    assert full_turnover(np.append(w, 0.0), w_prev) == pytest.approx(0.3, abs=1e-8)


# ------------------------------------------------------------------------------- C4


def test_c4_cap_relaxation_flag_and_warning() -> None:
    assets = TICKERS[:4]
    w_ref = np.array([0.7, 0.1, 0.1, 0.1])  # drifted above the new 40% cap by 30 pp
    cs = ConstraintSet(default_bounds=(0.0, 0.4), max_turnover=0.1)
    with pytest.warns(NumericalWarning, match="relaxed"):
        rc = check_feasibility(cs, assets, CLASSES, w_prev=w_ref)
    assert rc.relaxed
    assert rc.effective_tau == pytest.approx(0.3, abs=1e-8)
    w, _, _ = project_weights(np.full(4, 0.25), rc)
    w = finalize_weights(w, rc)
    assert 0.5 * np.abs(w - w_ref).sum() == pytest.approx(0.3, abs=1e-7)
    rep = constraint_report(w, rc)
    assert rep.turnover_cap_relaxed and "turnover" in rep.binding_names()


# ------------------------------------------------------------------------------- C5


def test_c5_drift_hand_example() -> None:
    w = np.array([0.5, 0.3, 0.2])
    r = np.array([[0.01, -0.02, 0.0], [0.03, 0.01, -0.01]])  # 2 sessions
    g = np.prod(1 + r, axis=0) - 1
    v = w * np.array([1.01 * 1.03, 0.98 * 1.01, 1.0 * 0.99])
    np.testing.assert_allclose(drift_weights(w, g), v / v.sum(), rtol=0, atol=1e-15)
    assert drift_weights(w, g).sum() == pytest.approx(1.0, abs=1e-15)
    np.testing.assert_array_equal(drift_weights(w, np.zeros(3)), w)


def test_c5_drift_nan_is_frozen_price() -> None:
    w = np.array([0.5, 0.5])
    np.testing.assert_allclose(drift_weights(w, np.array([np.nan, 0.1])),
                               drift_weights(w, np.array([0.0, 0.1])))
    with pytest.raises(ValueError):
        drift_weights(w, np.array([-1.0, 0.0]))


# ------------------------------------------------------------------------------- C6


def test_c6_membership_modes_resolve_identically() -> None:
    assets = ("SPY", "IWM", "TLT", "SHY", "GLD")
    by_group = ConstraintSet(groups={"g": GroupLimit(by="asset_group", value="equity", upper=0.5)})
    by_assets = ConstraintSet(groups={"g": GroupLimit(by="assets", value=("SPY", "IWM"), upper=0.5)})
    by_class = ConstraintSet(groups={
        "g": GroupLimit(by="asset_class", value="rates_short", upper=0.1)})
    a = resolve_constraints(by_group, assets, CLASSES)
    b = resolve_constraints(by_assets, assets, CLASSES)
    np.testing.assert_array_equal(a.group_matrix, b.group_matrix)
    c = resolve_constraints(by_class, assets, CLASSES)
    np.testing.assert_array_equal(c.group_matrix, [[0, 0, 0, 1, 0]])


def test_c6_empty_groups_dropped_and_reported() -> None:
    rc = check_feasibility(constraint_preset("policy").model_copy(update={"max_turnover": None}),
                           ("SPY", "IWM", "TLT", "IEF", "GLD"), CLASSES)
    assert set(rc.dropped) == {"rates_short", "credit"}
    assert constraint_report(np.full(5, 0.2), rc).dropped == rc.dropped


def test_c6_asset_groups_partition_asset_classes() -> None:
    assert set(ASSET_GROUPS) == set(ASSET_CLASSES)
    assert set(ASSET_GROUPS.values()) == {"equity", "govt", "credit", "real_assets"}


def test_policy_preset_feasible_on_the_14_etfs() -> None:
    rc = check_feasibility(constraint_preset("policy"), TICKERS, CLASSES)
    assert rc.n == 14 and not rc.dropped


# ------------------------------------------------------------------ §5.7 finalization (G2)


def test_finalize_never_breaks_a_binding_upper_bound() -> None:
    """Spec 00 Rev 2 regression: zeroing a dust weight next to binding caps."""
    rc = resolve_constraints(ConstraintSet(default_bounds=(0.0, 0.25)), TICKERS[:5], CLASSES)
    w = np.array([0.25, 0.25, 0.25, 0.25 - 5e-7, 5e-7])
    out = finalize_weights(w, rc)
    assert (out <= rc.upper + 1e-12).all() and abs(out.sum() - 1) <= 1e-12
    naive = np.where(w < 1e-6, 0.0, w)
    naive = naive / naive.sum()
    assert (naive > 0.25 + 1e-8).any()  # what plain renormalization would have done


@SET
@given(seed=st.integers(0, 10_000), n=st.integers(2, 14))
def test_finalize_output_in_omega(seed: int, n: int) -> None:
    cs, assets, x = _random_feasible_set(seed, n)
    rc = check_feasibility(cs.model_copy(update={"groups": {}}), assets, CLASSES)
    rng = np.random.default_rng(seed)
    noisy = np.clip(x + rng.normal(0, 1e-7, n), rc.lower, rc.upper)
    noisy[rng.integers(n)] = 3e-7  # dust
    try:
        out = finalize_weights(noisy, rc)
    except OptimizationError:
        return  # dust removal left the box infeasible: correctly refused
    assert in_omega(out, rc, 1e-8) and (out >= 0).all()


def test_finalize_trivial_is_plain_renormalization_and_identity_when_clean() -> None:
    rc = resolve_constraints(ConstraintSet(), TICKERS[:3], CLASSES)
    clean = np.array([0.2, 0.3, 0.5])
    assert finalize_weights(clean, rc) is not None
    np.testing.assert_array_equal(finalize_weights(clean, rc), clean)
    w = np.array([0.5, 0.5 - 4e-7, 4e-7])
    np.testing.assert_allclose(finalize_weights(w, rc), np.array([0.5, 0.5 - 4e-7, 0]) / (1 - 4e-7))


def test_finalize_rejects_garbage() -> None:
    rc = resolve_constraints(ConstraintSet(), TICKERS[:3], CLASSES)
    with pytest.raises(OptimizationError):
        finalize_weights(np.array([np.nan, 0.5, 0.5]), rc)
    with pytest.raises(OptimizationError):
        finalize_weights(np.zeros(3), rc)
    with pytest.raises(OptimizationError):
        finalize_weights(np.ones(2), rc)


# ---------------------------------------------------------------------------- solver


def test_solver_infeasible_and_nonoptimal_raise() -> None:
    x = cp.Variable(2)
    with pytest.raises(InfeasibleConstraintsError):
        solve(cp.Problem(cp.Minimize(0), [x >= 1, cp.sum(x) == 1]), "t")
    with pytest.raises(OptimizationError):
        solve(cp.Problem(cp.Minimize(-cp.sum(x)), [x >= 0]), "t")  # unbounded


def test_omega_homogenized_scales() -> None:
    rc = resolve_constraints(ConstraintSet(default_bounds=(0.1, 0.6)), TICKERS[:3], CLASSES)
    y = cp.Variable(3)
    k = cp.Variable(nonneg=True)
    prob = cp.Problem(cp.Minimize(cp.sum_squares(y)), omega(y, rc, k) + [k == 2.0])
    solve(prob, "t")
    assert violations(np.asarray(y.value) / 2.0, rc, 1e-8) == []


def test_finalize_respects_binding_groups_and_turnover() -> None:
    """Rev 1 regression (GMV under policy): dust removal next to binding group caps."""
    assets = ("SHY", "IEF", "TLT", "SPY", "LQD")
    cs = ConstraintSet(
        groups={"rates_short": GroupLimit(by="asset_class", value="rates_short", upper=0.10),
                "govt": GroupLimit(by="asset_group", value="govt", upper=0.60)},
        max_turnover=0.25, name="g")
    w_ref = np.array([0.1, 0.3, 0.2, 0.2, 0.2])
    rc = check_feasibility(cs, assets, CLASSES, w_prev=w_ref)
    # govt binding at 0.6, SHY at 0.1, L1 turnover at its cap 0.5, SPY dust 4e-7.
    w = np.array([0.1, 0.35, 0.15, 4e-7, 0.4 - 4e-7])
    w[4] = 1.0 - w[:4].sum()
    out = finalize_weights(w, rc)
    assert out[3] == 0.0
    assert violations(out, rc) == []
    assert rc.group_matrix[1] @ out <= 0.6 + 1e-8
    assert np.abs(out - w_ref).sum() <= rc.l1_cap + 1e-8
