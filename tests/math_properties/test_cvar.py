"""Spec 06 §13.5 (V1–V7): Minimum-CVaR and Mean-CVaR."""

from __future__ import annotations

import numpy as np
import pytest
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from quant_os.core.errors import InfeasibleConstraintsError, InsufficientDataError
from quant_os.optimizers import (
    ConstraintSet,
    CVaRSpec,
    check_feasibility,
    cvar_weights,
    efficient_frontier,
    project_weights,
)
from quant_os.optimizers.constraints import trivial_constraints
from quant_os.risk.tail import historical_var_es
from tests.opt_helpers import CLASSES, TICKERS, gaussian_scenarios, random_cov

SET = settings(max_examples=20, deadline=None, suppress_health_check=[HealthCheck.too_slow])
N = 5
S = random_cov(N, 21, vols=np.array([0.0008, 0.004, 0.009, 0.012, 0.016]))
R = gaussian_scenarios(S, 1500, 7, nu=4.0)
RC = trivial_constraints(list(TICKERS[:N]))


def test_v1_objective_equals_historical_es() -> None:
    sol = cvar_weights(R, RC, alpha=0.95)
    assert sol.cvar == pytest.approx(historical_var_es(R @ sol.weights, 0.95).es, abs=1e-8)
    assert sol.report.status == "optimal"


@SET
@given(seed=st.integers(0, 10_000))
def test_v2_optimal_against_random_feasible_portfolios(seed: int) -> None:
    sol = cvar_weights(R, RC, alpha=0.95)
    es_star = historical_var_es(R @ sol.weights, 0.95).es
    w = np.random.default_rng(seed).dirichlet(np.ones(N) * 0.5, size=10)
    es = np.array([historical_var_es(R @ x, 0.95).es for x in w])  # 10 portfolios
    assert (es_star <= es + 1e-9).all()


def test_v3_extreme_alpha_is_minimax() -> None:
    r = R[:500]
    alpha = 1 - 25 / 500  # (1−α)M = 25 is the smallest admissible tail
    sol = cvar_weights(r, RC, alpha=alpha)
    assert sol.cvar == pytest.approx(historical_var_es(r @ sol.weights, alpha).es, abs=1e-8)
    single = cvar_weights(R[:, :1], trivial_constraints(["SPY"]), alpha=0.95)
    np.testing.assert_allclose(single.weights, [1.0], atol=1e-9)


def test_v4_frontier_monotone_and_target_above_max() -> None:
    mu = np.array([0.5, 1.0, 2.0, 3.0, 4.0]) * 1e-4
    fr = efficient_frontier(R, mu, RC, alpha=0.95, n_points=8)
    assert (np.diff(fr.returns_daily) >= -1e-12).all()
    assert (np.diff(fr.cvar) >= -1e-9).all()
    first = cvar_weights(R, RC, alpha=0.95)
    assert fr.cvar[0] == pytest.approx(first.cvar, abs=1e-10)
    with pytest.raises(InfeasibleConstraintsError, match="unreachable"):
        cvar_weights(R, RC, alpha=0.95, mu=mu, min_return=mu.max() * 252 * 1.01)


def test_v4_negative_mu_with_positive_target_infeasible() -> None:
    with pytest.raises(InfeasibleConstraintsError):
        cvar_weights(R, RC, mu=np.full(N, -1e-4), min_return=0.02)
    with pytest.raises(ValueError, match="requires"):
        cvar_weights(R, RC, min_return=0.02)


def test_v5_turnover_penalty_limits() -> None:
    w_ref = np.array([0.3, 0.1, 0.2, 0.2, 0.2])
    cs = ConstraintSet(default_bounds=(0.0, 0.25), max_turnover=1.0)
    rc = check_feasibility(cs, TICKERS[:N], CLASSES, w_prev=w_ref)
    free = cvar_weights(R, rc, alpha=0.95)
    zero = cvar_weights(R, rc, alpha=0.95, turnover_penalty=0.0)
    np.testing.assert_allclose(free.weights, zero.weights, atol=1e-9)
    heavy = cvar_weights(R, rc, alpha=0.95, turnover_penalty=1e3)
    target = project_weights(w_ref, rc.without_turnover())[0]
    # κ → ∞ minimizes ½Σ|w − w̃| over Ω: the nearest point in L1 (here: SHY-like asset cut to 25%).
    assert 0.5 * np.abs(heavy.weights - w_ref).sum() == pytest.approx(
        0.5 * np.abs(target - w_ref).sum(), abs=1e-6)
    assert 0.5 * np.abs(free.weights - w_ref).sum() > 0.5 * np.abs(heavy.weights - w_ref).sum()
    with pytest.raises(ValueError, match="previous"):
        cvar_weights(R, RC, turnover_penalty=1.0)


def test_v6_too_few_scenarios() -> None:
    with pytest.raises(InsufficientDataError):
        cvar_weights(R[:400], RC, alpha=0.95)  # (1−α)M = 20 < 25
    with pytest.raises(ValueError):
        CVaRSpec(alpha=1.0)
    with pytest.raises(ValueError):
        CVaRSpec(turnover_penalty=-1.0)


@pytest.mark.parametrize("c", [1e-4, -5e-4, 2e-3])
def test_v7_cash_translation(c: float) -> None:
    base = cvar_weights(R, RC, alpha=0.95)
    shifted = cvar_weights(R + c, RC, alpha=0.95)
    assert shifted.cvar == pytest.approx(base.cvar - c, abs=1e-8)
    np.testing.assert_allclose(shifted.weights, base.weights, atol=1e-6)


def test_scale_invariance_of_weights() -> None:
    a = cvar_weights(R, RC, alpha=0.95)
    b = cvar_weights(R * 100.0, RC, alpha=0.95)
    np.testing.assert_allclose(a.weights, b.weights, atol=1e-7)
    assert b.cvar == pytest.approx(100 * a.cvar, rel=1e-7)
