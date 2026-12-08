"""Spec 06 §13.8: cross-check the allocators against skfolio, scipy and a local CCD (dev-only)."""

from __future__ import annotations

import warnings

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from scipy.cluster.hierarchy import cut_tree, leaves_list, linkage
from scipy.optimize import linprog
from scipy.spatial.distance import squareform

from quant_os.optimizers import (
    ConstraintSet,
    GroupLimit,
    check_feasibility,
    cvar_weights,
    gmv_long_only,
    herc_weights,
    optimal_n_clusters,
    nco_weights,
    risk_budgeting_newton,
    variance_contributions,
)
from quant_os.optimizers.clustering import ClusterTree
from quant_os.optimizers.constraints import trivial_constraints
from quant_os.optimizers.risk_budgeting import risk_budgeting_cvx
from quant_os.risk.tail import historical_var_es
from tests.opt_helpers import CLASSES, TICKERS

skfolio = pytest.importorskip("skfolio")
from skfolio import RiskMeasure  # noqa: E402
from skfolio.cluster import HierarchicalClustering, LinkageMethod  # noqa: E402
from skfolio.distance import PearsonDistance  # noqa: E402
from skfolio.optimization import (  # noqa: E402
    HierarchicalEqualRiskContribution,
    MeanRisk,
    NestedClustersOptimization,
    ObjectiveFunction,
    RiskBudgeting,
)


TIGHT = {"tol_gap_abs": 1e-10, "tol_gap_rel": 1e-10, "tol_feas": 1e-10}  # skfolio defaults are looser
# Variance QPs: skfolio's weights sit 4e-6..2e-5 from ours even at TIGHT, while ours have the
# lower objective and match the exact CCD to 1e-10. Weights are compared at SK_VAR_TOL and the
# objective must be no worse (Spec 06 Rev 1; the exact references are CCD and HiGHS).
SK_VAR_TOL = 5e-5


def returns(seed: int, t: int, n: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    vol = 0.01 * np.exp(rng.uniform(-1.5, 1, n))
    f = rng.normal(size=(t, 2)) @ rng.normal(size=(2, n)) * 0.6
    return (f + rng.normal(size=(t, n))) / np.sqrt(1.36) * vol


def _fit(model, x: np.ndarray) -> np.ndarray:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return np.asarray(model.fit(x).weights_)


def ccd_erc(s: np.ndarray, b: np.ndarray, iters: int = 5000) -> np.ndarray:
    """Cyclical coordinate descent for risk budgeting (Griveau-Billion et al. 2013)."""
    n = s.shape[0]
    x = np.full(n, 1.0 / n)
    for _ in range(iters):  # solver sweeps (not dates)
        for i in range(n):  # coordinates
            sigma_x = np.sqrt(x @ s @ x)
            c = s[i] @ x - s[i, i] * x[i]
            x[i] = (-c + np.sqrt(c * c + 4 * s[i, i] * b[i] * sigma_x)) / (2 * s[i, i])
    return x / x.sum()


# ---------------------------------------------------------------------- risk budgeting


@settings(max_examples=15, deadline=None)
@given(seed=st.integers(0, 2**32 - 1), n=st.integers(2, 10))
def test_erc_newton_vs_ccd(seed: int, n: int) -> None:
    s = np.cov(returns(seed, 500, n), rowvar=False)
    b = np.random.default_rng(seed).dirichlet(np.ones(n) * 2)
    np.testing.assert_allclose(risk_budgeting_newton(s, b).weights, ccd_erc(s, b), rtol=0, atol=1e-10)


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_rb_variance_vs_skfolio(seed: int) -> None:
    x = returns(seed, 500, 7)
    b = np.random.default_rng(seed).dirichlet(np.ones(7) * 2)
    ref = _fit(RiskBudgeting(risk_measure=RiskMeasure.VARIANCE, risk_budget=b, solver_params=TIGHT), x)
    s = np.cov(x, rowvar=False)
    ours = risk_budgeting_newton(s, b).weights
    np.testing.assert_allclose(ours, ref, rtol=0, atol=SK_VAR_TOL)
    dev = np.abs(variance_contributions(s, ours) - b).max()
    assert dev <= np.abs(variance_contributions(s, ref) - b).max() + 1e-15


@pytest.mark.parametrize("seed", [0, 1])
def test_rb_es_vs_skfolio(seed: int) -> None:
    x = returns(seed, 1000, 5)
    b = np.full(5, 0.2)
    ref = _fit(RiskBudgeting(risk_measure=RiskMeasure.CVAR, cvar_beta=0.95, risk_budget=b,
                             solver_params=TIGHT), x)
    ours, _ = risk_budgeting_cvx(b, trivial_constraints(list("abcde")), scenarios=x, alpha=0.95)
    np.testing.assert_allclose(ours, ref, rtol=0, atol=1e-5)


# ------------------------------------------------------------------------- min-CVaR / GMV


def _cvar_lp_highs(r: np.ndarray, alpha: float) -> float:
    """Rockafellar–Uryasev LP in scipy HiGHS: variables (w, ζ, u)."""
    m, n = r.shape
    c = np.concatenate([np.zeros(n), [1.0], np.full(m, 1.0 / ((1 - alpha) * m))])
    a_ub = np.hstack([-r, -np.ones((m, 1)), -np.eye(m)])  # −Rw − ζ − u ≤ 0
    a_eq = np.concatenate([np.ones(n), [0.0], np.zeros(m)])[None, :]
    bounds = [(0, 1)] * n + [(None, None)] + [(0, None)] * m
    res = linprog(c, A_ub=a_ub, b_ub=np.zeros(m), A_eq=a_eq, b_eq=[1.0], bounds=bounds,
                  method="highs")
    assert res.status == 0
    return float(res.fun)


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_min_cvar_vs_highs_and_skfolio(seed: int) -> None:
    x = returns(seed, 1200, 6)
    ours = cvar_weights(x, trivial_constraints(list("abcdef")), alpha=0.95)
    assert ours.cvar == pytest.approx(_cvar_lp_highs(x, 0.95), abs=1e-8)
    ref = _fit(MeanRisk(objective_function=ObjectiveFunction.MINIMIZE_RISK,
                        risk_measure=RiskMeasure.CVAR, cvar_beta=0.95), x)
    assert historical_var_es(x @ ref, 0.95).es == pytest.approx(ours.cvar, abs=1e-7)


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_gmv_vs_skfolio(seed: int) -> None:
    x = returns(seed, 500, 8)
    ref = _fit(MeanRisk(objective_function=ObjectiveFunction.MINIMIZE_RISK,
                        risk_measure=RiskMeasure.VARIANCE, solver_params=TIGHT), x)
    s = np.cov(x, rowvar=False)
    ours, _ = gmv_long_only(s)
    assert ours @ s @ ours <= ref @ s @ ref * (1 + 1e-9)
    np.testing.assert_allclose(ours, ref, rtol=0, atol=SK_VAR_TOL)


def test_constrained_min_cvar_vs_skfolio() -> None:
    """Box, group and turnover limits: same objective as skfolio's constrained MeanRisk."""
    names = ("SPY", "EFA", "TLT", "IEF", "GLD", "LQD")
    x = returns(3, 1200, 6)
    prev = np.array([0.3, 0.1, 0.2, 0.1, 0.1, 0.2])
    cs = ConstraintSet(default_bounds=(0.0, 0.4),
                       groups={"equity": GroupLimit(by="asset_group", value="equity", upper=0.35)},
                       max_turnover=0.15)
    rc = check_feasibility(cs, names, CLASSES, w_prev=prev)
    ours = cvar_weights(x, rc, alpha=0.95)
    groups = [["equity" if CLASSES[a] in ("equity_us", "equity_dm_ex_us") else "other" for a in names]]
    ref = _fit(MeanRisk(objective_function=ObjectiveFunction.MINIMIZE_RISK,
                        risk_measure=RiskMeasure.CVAR, cvar_beta=0.95, min_weights=0.0,
                        max_weights=0.4, groups=groups, linear_constraints=["equity <= 0.35"],
                        previous_weights=prev, max_turnover=0.15), x)
    # skfolio's max_turnover caps each |w_i − w̃_i|; ours caps the sum. Compare objectives of
    # the common feasible point set only through our own ES at skfolio's weights if feasible.
    es_ref = historical_var_es(x @ ref, 0.95).es
    if 0.5 * np.abs(ref - prev).sum() <= 0.15 + 1e-6:
        assert ours.cvar <= es_ref + 1e-6
    unconstrained = check_feasibility(cs.model_copy(update={"max_turnover": None}), names, CLASSES)
    ours_nt = cvar_weights(x, unconstrained, alpha=0.95)
    ref_nt = _fit(MeanRisk(objective_function=ObjectiveFunction.MINIMIZE_RISK,
                           risk_measure=RiskMeasure.CVAR, cvar_beta=0.95, min_weights=0.0,
                           max_weights=0.4, groups=groups, linear_constraints=["equity <= 0.35"]), x)
    assert historical_var_es(x @ ref_nt, 0.95).es == pytest.approx(ours_nt.cvar, abs=1e-6)


# ------------------------------------------------------------------------- HERC / NCO


def _pearson_ward_tree(x: np.ndarray) -> ClusterTree:
    """skfolio's tree: Ward on ``d = √(½(1 − ρ))`` (Euclidean-embeddable), k* by two-order gap.

    Our ``build_tree`` refuses Ward on a plain correlation distance (Spec 02 guard), so the
    reference test builds the same tree directly and checks the allocation step.
    """
    c = np.corrcoef(x, rowvar=False)
    d = np.sqrt(np.clip(0.5 * (1 - c), 0, None))
    np.fill_diagonal(d, 0.0)
    z = linkage(squareform(d, checks=False), method="ward")
    k = optimal_n_clusters(d, z)
    labels = np.asarray(cut_tree(z, n_clusters=k)[:, 0], dtype=np.intp)
    return ClusterTree(z, d, leaves_list(z), labels, k)


@pytest.mark.parametrize("seed", [0, 1, 2, 3])
@pytest.mark.parametrize("measure", ["variance", "es"])
def test_herc_vs_skfolio(seed: int, measure: str) -> None:
    x = returns(seed, 1000, 9)
    rm = RiskMeasure.VARIANCE if measure == "variance" else RiskMeasure.CVAR
    model = HierarchicalEqualRiskContribution(
        risk_measure=rm, distance_estimator=PearsonDistance(),
        hierarchical_clustering_estimator=HierarchicalClustering(linkage_method=LinkageMethod.WARD))
    ref = _fit(model, x)
    ours = herc_weights(_pearson_ward_tree(x), risk_measure=measure, cov=np.cov(x, rowvar=False),
                        scenarios=x, alpha=0.95)
    np.testing.assert_allclose(ours, ref, rtol=0, atol=1e-8)


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_nco_vs_skfolio(seed: int) -> None:
    x = returns(seed, 600, 9)
    inner = MeanRisk(solver_params=TIGHT)
    model = NestedClustersOptimization(
        inner_estimator=inner, outer_estimator=MeanRisk(solver_params=TIGHT),
        distance_estimator=PearsonDistance(),
        clustering_estimator=HierarchicalClustering(linkage_method=LinkageMethod.WARD), cv="ignore")
    ref = _fit(model, x)
    ours, _ = nco_weights(_pearson_ward_tree(x), np.cov(x, rowvar=False))
    np.testing.assert_allclose(ours, ref, rtol=0, atol=SK_VAR_TOL)


def test_tickers_fixture_is_the_registry() -> None:
    assert set(TICKERS) == set(CLASSES)
