"""Spec 07 §13.3 (MV1–MV10): mean-variance optimizers on the Spec 06 engine."""

from __future__ import annotations

import warnings

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from scipy.optimize import linprog

from quant_os.core.constants import TRADING_DAYS
from quant_os.core.errors import InfeasibleConstraintsError, OptimizationError
from quant_os.data.registry import REFERENCE_WEIGHTS
from quant_os.optimizers import (
    ConstraintSet,
    EquilibriumSpec,
    GMVSpec,
    MeanVarianceSpec,
    OptimizationInputs,
    allocate,
    build_return_model,
    check_feasibility,
    constraint_preset,
    gmv_long_only,
    max_sharpe_weights,
    min_variance_target,
    mv_frontier,
    sharpe_ratio,
    utility_weights,
)
from quant_os.optimizers.constraints import in_omega, trivial_constraints
from quant_os.optimizers.return_model import ReturnModel
from tests.opt_helpers import CLASSES, TICKERS, covariance, random_cov, ticker_cov

A = tuple(sorted(TICKERS))


def rc_of(n: int):
    return trivial_constraints([f"A{i}" for i in range(n)])


def interior_case(n: int = 5, seed: int = 0):
    """Σ and μ whose budget-only optima are strictly long-only (closed forms apply)."""
    s = random_cov(n, seed, vols=np.linspace(0.008, 0.012, n))
    w0 = np.full(n, 1 / n) + np.random.default_rng(seed).uniform(-0.03, 0.03, n)
    w0 /= w0.sum()
    mu = 3.0 * s @ w0  # equilibrium-like μ with a positive tangency
    return s, mu


def inputs_with(rm: ReturnModel, assets=A, w_prev=None) -> OptimizationInputs:
    cov = covariance(rm.cov_prior, assets)
    return OptimizationInputs(as_of=None, universe=assets, cov=cov, mu=rm.mu_total,
                              asset_classes={a: CLASSES[a] for a in assets}, returns=rm,
                              w_prev=w_prev)


def eq_model(assets=A, rf: float = 1e-4) -> ReturnModel:
    return build_return_model(EquilibriumSpec(), covariance(ticker_cov(assets), assets), rf)


# ------------------------------------------------------------------------- closed forms


def test_mv1_utility_closed_form() -> None:
    s, mu = interior_case()
    g = 3.0
    w, _ = utility_weights(mu, s, rc_of(5), g)
    one = np.ones(5)
    si = np.linalg.solve
    eta = (one @ si(s, mu) - g) / (one @ si(s, one))
    np.testing.assert_allclose(w, si(s, mu - eta * one) / g, atol=1e-8)


def test_mv1_tangency_closed_form() -> None:
    s, mu = interior_case(seed=2)
    w = max_sharpe_weights(mu, s, rc_of(5)).weights
    t = np.linalg.solve(s, mu)
    np.testing.assert_allclose(w, t / t.sum(), atol=1e-8)


def test_mv1_merton_min_variance_target() -> None:
    s, mu = interior_case(seed=4)
    one = np.ones(5)
    si = np.linalg.solve
    a, b, c = one @ si(s, one), one @ si(s, mu), mu @ si(s, mu)
    d = a * c - b * b
    r = b / a * 1.002  # just above GMV return: interior solution
    lam, gam = (c - b * r) / d, (a * r - b) / d
    closed = lam * si(s, one) + gam * si(s, mu)
    assert (closed > 0).all()
    sol = min_variance_target(mu, s, rc_of(5), r)
    np.testing.assert_allclose(sol.weights, closed, atol=1e-8)
    assert sol.binding


# -------------------------------------------------------------------- no-view consistency


@pytest.mark.parametrize("preset", ["long_only", "policy"])
def test_mv2_no_view_recovers_equilibrium_with_prior_cov(preset: str) -> None:
    rm = eq_model()
    r = allocate(inputs_with(rm), MeanVarianceSpec(cov_source="prior"), constraint_preset(preset))
    ref = np.array([REFERENCE_WEIGHTS[a] for a in A])
    np.testing.assert_allclose(r.weights, ref, atol=1e-8)


def test_mv2_no_view_posterior_cov_is_gmv_mixture() -> None:
    s, mu = interior_case(6, 5)
    a = tuple(f"A{i}" for i in range(6))
    w_eq = np.linalg.solve(s, mu) / np.linalg.solve(s, mu).sum()
    delta = 2.5
    pi = delta * s @ w_eq
    tau = 0.05
    w, _ = utility_weights(pi, (1 + tau) * s, rc_of(6), delta)
    gmv = np.linalg.solve(s, np.ones(6))
    gmv /= gmv.sum()
    expected = (w_eq + tau * gmv) / (1 + tau)
    assert (expected > 0).all()
    np.testing.assert_allclose(w, expected, atol=1e-8)
    del a


# ---------------------------------------------------------------------- extreme aversion


def test_mv3_extreme_risk_aversion() -> None:
    s = ticker_cov(A)
    mu = 0.0004 * np.linspace(0.2, 1.0, len(A))
    rc = check_feasibility(constraint_preset("policy"), A, CLASSES)
    w_big, _ = utility_weights(mu, s, rc, 1e8)
    w_gmv, _ = utility_weights(np.zeros(len(A)), s, rc, 1.0)  # exact (polished) GMV on Ω
    np.testing.assert_allclose(w_big, w_gmv, atol=1e-6)
    w_cvx, _ = gmv_long_only(s, rc)  # Spec 06 GMV (interior point, unpolished)
    assert w_gmv @ s @ w_gmv <= w_cvx @ s @ w_cvx * (1 + 1e-9)
    np.testing.assert_allclose(w_cvx, w_gmv, atol=1e-5)
    w_small, _ = utility_weights(mu, s, rc, 1e-4)
    # HiGHS LP: max μᵀw on the policy set
    g = rc.group_matrix
    lp = linprog(-mu, A_ub=np.vstack([g, -g]), b_ub=np.r_[rc.group_upper, -rc.group_lower],
                 A_eq=np.ones((1, len(A))), b_eq=[1.0], bounds=list(zip(rc.lower, rc.upper, strict=True)),
                 method="highs")
    assert mu @ w_small == pytest.approx(-lp.fun, rel=1e-6)
    with pytest.raises(ValueError):
        utility_weights(mu, s, rc, 0.0)


# ------------------------------------------------------------------------- invariances


def test_mv4_cash_invariance() -> None:
    s, mu = interior_case(seed=6)
    rc = rc_of(5)
    w1, _ = utility_weights(mu, s, rc, 2.0)
    w2, _ = utility_weights(mu + 3e-4, s, rc, 2.0)
    np.testing.assert_allclose(w1, w2, atol=1e-8)
    t1 = min_variance_target(mu, s, rc, float(mu.mean())).weights
    t2 = min_variance_target(mu + 3e-4, s, rc, float(mu.mean()) + 3e-4).weights
    np.testing.assert_allclose(t1, t2, atol=1e-8)
    m1 = max_sharpe_weights(mu, s, rc).weights
    m2 = max_sharpe_weights(mu - 0.2 * mu.min(), s, rc).weights
    t = np.linalg.solve(s, mu - 0.2 * mu.min())
    np.testing.assert_allclose(m2, t / t.sum(), atol=1e-8)
    assert np.abs(m1 - m2).max() > 1e-4  # max-Sharpe is not cash invariant (as it must not be)


@settings(max_examples=15, deadline=None)
@given(seed=st.integers(0, 10_000), c=st.floats(1e-3, 1e3))
def test_mv5_scale_invariance(seed: int, c: float) -> None:
    s = random_cov(6, seed)
    mu = 0.5 * s @ np.full(6, 1 / 6) + 1e-5
    rc = rc_of(6)
    w1, _ = utility_weights(mu, s, rc, 2.0)
    w2, _ = utility_weights(c * mu, c * s, rc, 2.0)
    np.testing.assert_allclose(w1, w2, atol=1e-7)
    m1 = max_sharpe_weights(mu, s, rc).weights
    np.testing.assert_allclose(max_sharpe_weights(c * mu, c * s, rc).weights, m1, atol=1e-7)
    np.testing.assert_allclose(max_sharpe_weights(c * mu, s, rc).weights, m1, atol=1e-7)
    tgt = float(mu.mean())
    np.testing.assert_allclose(min_variance_target(c * mu, c * s, rc, c * tgt).weights,
                               min_variance_target(mu, s, rc, tgt).weights, atol=1e-7)


# -------------------------------------------------------------------- constraint compliance


def _random_constraints(seed: int) -> ConstraintSet:
    from quant_os.optimizers import GroupLimit

    rng = np.random.default_rng(seed)
    return ConstraintSet(name="rand", default_bounds=(0.0, float(rng.uniform(0.15, 0.4))),
                         groups={"equity": GroupLimit(by="asset_group", value="equity",
                                                      upper=float(rng.uniform(0.3, 0.6))),
                                 "govt": GroupLimit(by="asset_group", value="govt",
                                                    lower=float(rng.uniform(0.05, 0.2)), upper=0.7)},
                         max_turnover=float(rng.uniform(0.05, 0.3)))


@settings(max_examples=12, deadline=None)
@given(seed=st.integers(0, 10_000))
@pytest.mark.parametrize("objective", ["utility", "min_variance", "max_sharpe"])
def test_mv6_strict_constraint_compliance(objective: str, seed: int) -> None:
    rm = eq_model()
    w_prev = np.random.default_rng(seed).dirichlet(np.ones(len(A)))
    cs = _random_constraints(seed)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        rc = check_feasibility(cs, A, CLASSES, universe=A, w_prev=w_prev)
        target = None
        if objective == "min_variance":
            from quant_os.optimizers.cvar import max_return

            target = 0.5 * max_return(rm.mu_excess, rc) * TRADING_DAYS
        spec = MeanVarianceSpec(objective=objective, target_return=target)  # type: ignore[arg-type]
        r = allocate(inputs_with(rm, w_prev=w_prev), spec, cs)
    assert in_omega(r.weights, rc, 1e-8)


# ------------------------------------------------------------------------------ optimality


@settings(max_examples=10, deadline=None)
@given(seed=st.integers(0, 10_000))
def test_mv7_optimality(seed: int) -> None:
    s = ticker_cov(A, seed=seed)
    mu = 0.0003 * np.random.default_rng(seed).uniform(0.1, 1.0, len(A))
    rc = check_feasibility(constraint_preset("policy"), A, CLASSES)
    g = 2.5
    w, _ = utility_weights(mu, s, rc, g)
    u = lambda x: mu @ x - g / 2 * x @ s @ x  # noqa: E731
    tan = max_sharpe_weights(mu, s, rc).weights
    rng = np.random.default_rng(seed + 1)
    from quant_os.optimizers import project_weights

    for _ in range(200):  # random feasible portfolios (non-temporal)
        x, _, _ = project_weights(rng.dirichlet(np.ones(len(A))), rc)
        assert u(w) >= u(x) - 1e-12
        assert sharpe_ratio(tan, mu, s) >= sharpe_ratio(x, mu, s) - 1e-7


def test_mv7_frontier_shape() -> None:
    s = ticker_cov(A)
    mu = 0.0003 * np.linspace(0.1, 1.0, len(A))
    rc = check_feasibility(constraint_preset("long_only"), A, CLASSES)
    f = mv_frontier(mu, s, rc, n_points=12)
    assert np.all(np.diff(f.excess_ann) > 0)
    assert np.all(np.diff(f.vol_ann) >= -1e-9)
    assert f.tangency_point is not None
    assert f.tangency_point[2] >= np.nanmax(f.sharpe) - 1e-7


# ---------------------------------------------------------------------- errors / edge cases


def test_mv8_ill_posed_and_infeasible() -> None:
    s, mu = interior_case()
    rc = rc_of(5)
    with pytest.raises(OptimizationError):
        max_sharpe_weights(-np.abs(mu), s, rc)
    with pytest.raises(InfeasibleConstraintsError):
        min_variance_target(mu, s, rc, float(mu.max()) * 1.01)
    low = min_variance_target(mu, s, rc, float(mu.min()) - 1e-3)
    w_gmv, _ = gmv_long_only(s, rc)
    np.testing.assert_allclose(low.weights, w_gmv, atol=1e-7)
    assert not low.binding


def test_mv9_turnover_penalty() -> None:
    s = ticker_cov(A)
    mu = 0.0003 * np.linspace(0.1, 1.0, len(A))
    w_prev = np.full(len(A), 1 / len(A))
    rc = check_feasibility(constraint_preset("long_only"), A, CLASSES, universe=A, w_prev=w_prev)
    w0, _ = utility_weights(mu, s, rc, 2.5)
    w_big, _ = utility_weights(mu, s, rc, 2.5, turnover_penalty=1.0)
    np.testing.assert_allclose(w_big, w_prev, atol=1e-6)  # w̃ ∈ Ω ⇒ projection is w̃ itself
    assert np.abs(w0 - w_prev).sum() > 0.1
    with pytest.raises(ValueError):
        MeanVarianceSpec(objective="max_sharpe", turnover_penalty=0.1)


@pytest.mark.parametrize("objective", ["utility", "min_variance", "max_sharpe"])
def test_mv10_contract_properties(objective: str) -> None:
    rm = eq_model()
    spec = MeanVarianceSpec(objective=objective,  # type: ignore[arg-type]
                            target_return=0.01 if objective == "min_variance" else None)
    r = allocate(inputs_with(rm), spec, constraint_preset("long_only"))
    assert abs(r.weights.sum() - 1) <= 1e-8 and (r.weights >= 0).all()
    assert r.expected is not None and r.expected.return_model == rm.label
    assert r.expected.portfolio_total_ann == pytest.approx(
        r.expected.portfolio_excess_ann + rm.rf_daily * TRADING_DAYS)
    # G3 permutation invariance (canonical sort)
    perm = A[::-1]
    idx = [A.index(a) for a in perm]
    rm_p = ReturnModel(as_of=None, kind=rm.kind, assets=perm, mu_excess=rm.mu_excess[idx],
                       rf_daily=rm.rf_daily, cov_prior=rm.cov_prior[np.ix_(idx, idx)],
                       cov_posterior=rm.cov_posterior[np.ix_(idx, idx)], delta=rm.delta, label=rm.label)
    rp = allocate(inputs_with(rm_p, perm), spec, constraint_preset("long_only"))
    np.testing.assert_allclose(rp.weight_map()["SPY"], r.weight_map()["SPY"], atol=1e-12)
    np.testing.assert_allclose([rp.weight_map()[a] for a in A], r.weights, atol=1e-12)


def test_mv10_tight_box_is_equal_weight() -> None:
    rm = eq_model()
    n = len(A)
    cs = ConstraintSet(name="tight", default_bounds=(1 / n, 1 / n))
    for spec in (MeanVarianceSpec(), MeanVarianceSpec(objective="max_sharpe")):  # two specs
        r = allocate(inputs_with(rm), spec, cs)
        np.testing.assert_allclose(r.weights, 1 / n, atol=1e-8)


def test_mean_variance_requires_return_model() -> None:
    cov = covariance(ticker_cov(A), A)
    inp = OptimizationInputs(universe=A, cov=cov, asset_classes=dict(CLASSES))
    with pytest.raises(ValueError, match="requires inputs.returns"):
        allocate(inp, MeanVarianceSpec())
    assert allocate(inp, GMVSpec()).expected is None  # Spec 06 path unchanged (I4)


def test_inputs_reject_inconsistent_return_model() -> None:
    rm = eq_model()
    cov = covariance(rm.cov_prior, A)
    with pytest.raises(ValueError):
        OptimizationInputs(universe=A, cov=cov, mu=rm.mu_excess, returns=rm)  # mu must be total
    with pytest.raises(ValueError):
        OptimizationInputs(universe=A, cov=covariance(2 * rm.cov_prior, A), mu=rm.mu_total, returns=rm)


def test_historical_model_needs_explicit_gamma() -> None:
    from quant_os.optimizers import HistoricalMeanSpec

    cov = covariance(ticker_cov(A), A)
    rm = build_return_model(HistoricalMeanSpec(), cov, 1e-4,
                            historical_mu_excess=np.full(len(A), 2e-4))
    with pytest.raises(ValueError, match="risk_aversion"):
        allocate(inputs_with(rm), MeanVarianceSpec())
    r = allocate(inputs_with(rm), MeanVarianceSpec(risk_aversion=5.0))
    assert r.extras["gamma"] == 5.0
