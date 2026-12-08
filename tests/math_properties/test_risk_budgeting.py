"""Spec 06 §13.3 (RB1–RB7): risk budgeting / ERC by volatility and ES."""

from __future__ import annotations

import numpy as np
import pytest
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

import quant_os.optimizers.risk_budgeting as rbm
from quant_os.core.errors import OptimizationError
from quant_os.optimizers import (
    ConstraintSet,
    RiskBudgetSpec,
    allocate,
    check_feasibility,
    risk_budgeting_cvx,
    risk_budgeting_newton,
    variance_contributions,
)
from quant_os.optimizers.constraints import in_omega, trivial_constraints
from quant_os.risk.tail import component_es, historical_var_es
from tests.opt_helpers import CLASSES, TICKERS, gaussian_scenarios, inputs, random_corr, random_cov

SET = settings(max_examples=40, deadline=None, suppress_health_check=[HealthCheck.too_slow])


@SET
@given(seed=st.integers(0, 10_000), n=st.integers(2, 15), custom=st.booleans())
def test_rb1_newton_matches_budgets(seed: int, n: int, custom: bool) -> None:
    s = random_cov(n, seed)
    b = np.random.default_rng(seed).dirichlet(np.ones(n)) if custom else np.full(n, 1 / n)
    sol = risk_budgeting_newton(s, b)
    rc = variance_contributions(s, sol.weights)
    assert np.max(np.abs(rc - b)) <= 1e-10
    assert abs(sol.weights.sum() - 1) <= 1e-12 and (sol.weights > 0).all()
    if not custom:
        abs_rc = sol.weights * (s @ sol.weights)
        np.testing.assert_allclose(abs_rc / abs_rc.mean(), 1.0, rtol=1e-10)


def test_rb1_newton_on_ill_conditioned_sigma() -> None:
    """Rev 1 regression: SHY-like vol 1/20 of the bond block, ρ ≈ 0.95 within bonds."""
    vols = np.array([0.0004, 0.004, 0.009, 0.012, 0.016])
    c = np.full((5, 5), 0.95)
    c[3:, :3] = c[:3, 3:] = -0.3
    c[3, 4] = c[4, 3] = 0.9
    np.fill_diagonal(c, 1.0)
    s = c * vols[:, None] * vols[None, :]
    sol = risk_budgeting_newton(s, np.full(5, 0.2))
    assert sol.residual <= 1e-10


def test_rb2_diagonal_closed_form() -> None:
    vols = np.array([0.001, 0.005, 0.01, 0.02])
    b = np.array([0.1, 0.2, 0.3, 0.4])
    w = risk_budgeting_newton(np.diag(vols**2), b).weights
    expected = np.sqrt(b) / vols
    np.testing.assert_allclose(w, expected / expected.sum(), rtol=1e-12)


@pytest.mark.parametrize("rho", [-0.2, 0.0, 0.3, 0.9])
def test_rb2_constant_correlation_erc_is_inverse_vol(rho: float) -> None:
    vols = np.array([0.001, 0.004, 0.01, 0.02, 0.015])
    c = np.full((5, 5), rho)
    np.fill_diagonal(c, 1.0)
    w = risk_budgeting_newton(c * np.outer(vols, vols), np.full(5, 0.2)).weights
    np.testing.assert_allclose(w, (1 / vols) / (1 / vols).sum(), rtol=1e-10)


@pytest.mark.parametrize("rho", [-0.95, -0.3, 0.0, 0.6, 0.99])
def test_rb2_two_assets(rho: float) -> None:
    s1, s2 = 0.002, 0.015
    s = np.array([[s1**2, rho * s1 * s2], [rho * s1 * s2, s2**2]])
    w = risk_budgeting_newton(s, np.array([0.5, 0.5])).weights
    assert w[0] == pytest.approx(s2 / (s1 + s2), abs=1e-12)


def test_rb3_identical_assets_and_budget_permutation() -> None:
    s = random_cov(5, 3)
    s[4, :] = s[3, :]
    s[:, 4] = s[:, 3]
    s[4, 4] = s[3, 3] * (1 + 1e-12)  # identical pair (numerically PSD)
    w = risk_budgeting_newton(s, np.full(5, 0.2)).weights
    assert w[3] == pytest.approx(w[4], rel=1e-8)
    s = random_cov(6, 4)
    b = np.array([0.05, 0.1, 0.15, 0.2, 0.2, 0.3])
    p = np.random.default_rng(1).permutation(6)
    w = risk_budgeting_newton(s, b).weights
    wp = risk_budgeting_newton(s[np.ix_(p, p)], b[p]).weights
    np.testing.assert_allclose(wp, w[p], rtol=1e-10)


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_rb4_homogenized_equals_newton_when_nothing_binds(seed: int) -> None:
    n = 8
    s = random_cov(n, seed)
    b = np.random.default_rng(seed).dirichlet(np.ones(n) * 3)
    w_newton = risk_budgeting_newton(s, b).weights
    w_cvx, rep = risk_budgeting_cvx(b, trivial_constraints([str(i) for i in range(n)]), cov=s)
    assert rep.status == "optimal"
    # Rev 1: exponential-cone accuracy ~1e-6 in weights (error ~ √gap); spec draft said 1e-7.
    np.testing.assert_allclose(w_cvx, w_newton, atol=2e-6)


def test_rb5_binding_box_reports_deviation() -> None:
    assets = ("SHY", "IEF", "TLT", "SPY", "EFA")
    vols = np.array([0.0008, 0.004, 0.009, 0.012, 0.013])
    s = random_corr(5, 7) * np.outer(vols, vols)
    free = risk_budgeting_newton(s, np.full(5, 0.2)).weights
    assert free[0] > 0.3  # ERC loads the cash-like asset
    cs = ConstraintSet(bounds={"SHY": (0.0, 0.1)}, name="cap_shy")
    res = allocate(inputs(s, assets), RiskBudgetSpec(), cs)
    w = np.array([res.weight_map()[a] for a in res.eligible])
    rc = check_feasibility(cs, res.eligible, CLASSES)
    assert in_omega(w, rc, 1e-8)
    assert res.weight_map()["SHY"] == pytest.approx(0.1, abs=1e-8)
    assert res.extras["rb_solver"] == "homogenized"
    assert res.extras["rb_deviation"] > 1e-3


def test_rb6_es_risk_budgeting_on_smooth_scenarios() -> None:
    n = 5
    s = random_cov(n, 11, vols=np.array([0.001, 0.004, 0.008, 0.012, 0.015]))
    r = gaussian_scenarios(s, 5000, 3)
    b = np.full(n, 1 / n)
    w, rep = risk_budgeting_cvx(b, trivial_constraints([str(i) for i in range(n)]), scenarios=r,
                                alpha=0.95)
    assert rep.status == "optimal"
    ces = component_es(r, w, 0.95)
    es = historical_var_es(r @ w, 0.95).es
    assert ces.sum() == pytest.approx(es, abs=1e-10)
    assert np.max(np.abs(ces / es - b)) <= 0.02


def test_rb6_es_scale_invariance() -> None:
    s = random_cov(4, 2)
    r = gaussian_scenarios(s, 2000, 5)
    rc = trivial_constraints(list("abcd"))
    w1, _ = risk_budgeting_cvx(np.full(4, 0.25), rc, scenarios=r)
    w2, _ = risk_budgeting_cvx(np.full(4, 0.25), rc, scenarios=r * 37.0)
    np.testing.assert_allclose(w1, w2, atol=2e-6)  # exponential-cone accuracy (Rev 1)


def test_rb7_non_convergence_raises(monkeypatch) -> None:
    s = random_cov(10, 5)
    with pytest.raises(OptimizationError, match="did not converge"):
        rbm.risk_budgeting_newton(s, np.full(10, 0.1), max_iter=1)


def test_rb_input_validation() -> None:
    with pytest.raises(ValueError):
        risk_budgeting_newton(np.eye(3), np.array([0.5, 0.5, 0.0]))
    with pytest.raises(ValueError):
        risk_budgeting_newton(np.eye(3), np.array([0.5, 0.5]))
    with pytest.raises(ValueError):
        RiskBudgetSpec(budgets={"SPY": 0.0})
    assert risk_budgeting_newton(np.eye(1) * 1e-4, np.ones(1)).weights.tolist() == [1.0]


def test_rb_custom_budgets_through_allocate() -> None:
    assets = TICKERS[:4]
    s = random_cov(4, 8)
    budgets = {"SPY": 0.4, "IWM": 0.3, "EFA": 0.2, "EEM": 0.1}
    res = allocate(inputs(s, assets), RiskBudgetSpec(budgets=budgets))
    b = np.array([budgets[a] for a in res.eligible])
    rcv = np.array([res.risk_contributions[res.assets.index(a)] for a in res.eligible])
    np.testing.assert_allclose(rcv, b, atol=1e-9)
    with pytest.raises(ValueError, match="missing"):
        allocate(inputs(s, assets), RiskBudgetSpec(budgets={"SPY": 1.0}))


def test_rb_es_large_scenario_set_with_cash_like_asset() -> None:
    """Rev 1 regression: 20,000 t(4) scenarios, SHY-like vol 1/20 of equities (diag rescaling)."""
    from tests.opt_helpers import ticker_cov

    s = ticker_cov()
    r = gaussian_scenarios(s, 20_000, 11, nu=4.0)
    w, rep = risk_budgeting_cvx(np.full(14, 1 / 14), trivial_constraints(list(TICKERS)),
                                scenarios=r, alpha=0.95)
    assert rep.status == "optimal"
    ces = component_es(r, w, 0.95)
    assert np.max(np.abs(ces / ces.sum() - 1 / 14)) <= 0.01
