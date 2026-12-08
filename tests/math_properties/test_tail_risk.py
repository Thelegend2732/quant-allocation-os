"""Spec 05 §11.5 R1–R7: VaR / ES estimators, coherence, Euler and log/simple handling."""

from __future__ import annotations

import numpy as np
import pytest
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st
from scipy import stats

from quant_os.core.errors import NumericalWarning
from quant_os.risk import (
    CopulaSpec,
    GaussianCopulaFit,
    MarginSpec,
    StudentTCopulaFit,
    TailRiskSpec,
    component_es,
    fit_margins,
    gaussian_var_es,
    historical_var_es,
    simulated_var_es,
    tail_risk,
    tail_risk_many,
)
from quant_os.risk.evaluation import kupiec_pof, var_exceedances
from tests.tail_helpers import equicorr, log_window, names, t_sample

PROP = settings(max_examples=40, deadline=None, suppress_health_check=[HealthCheck.too_slow])
returns = st.lists(st.floats(-0.2, 0.2, allow_nan=False), min_size=5, max_size=300)


@PROP
@given(x=returns, a1=st.floats(0.5, 0.98), da=st.floats(0.001, 0.019))
def test_r1_es_dominates_var_and_monotone(x: list[float], a1: float, da: float) -> None:
    r = np.array(x)
    lo, hi = historical_var_es(r, a1), historical_var_es(r, a1 + da)
    assert lo.es >= lo.var - 1e-15 and hi.es >= hi.var - 1e-15
    assert hi.es >= lo.es - 1e-15 and hi.var >= lo.var - 1e-15


@PROP
@given(x=returns, seed=st.integers(0, 1000), alpha=st.sampled_from([0.9, 0.95, 0.975, 0.99]),
       c=st.floats(0.01, 100.0), shift=st.floats(-0.1, 0.1))
def test_r2_coherence(x: list[float], seed: int, alpha: float, c: float, shift: float) -> None:
    l1 = np.array(x)
    l2 = np.random.default_rng(seed).permutation(l1) * 0.7 + 0.01
    es = lambda v: historical_var_es(v, alpha, kind="losses").es  # noqa: E731
    assert es(l1 + l2) <= es(l1) + es(l2) + 1e-12
    assert es(c * l1) == pytest.approx(c * es(l1), rel=1e-12, abs=1e-15)
    assert es(l1 + shift) == pytest.approx(es(l1) + shift, rel=1e-12, abs=1e-12)
    assert es(np.maximum(l1, l2)) >= es(l1) - 1e-12  # monotonicity on the same scenarios


def test_r2_tail_conditional_expectation_is_not_subadditive() -> None:
    """Why the Acerbi–Tasche form (Spec 05 Rev 1 R3): ``E[ℓ | ℓ ≥ VaR]`` (TCE) breaks
    subadditivity with ties; our ES does not. (The plain mean of the ⌈m⌉ worst losses is a
    coherent ES at level ⌈m⌉/T, so it is *not* the counter-example the spec named.)"""
    alpha = 0.7  # T = 4 → m = 1.2
    x = np.array([3.0, 2, 2, 1])
    y = np.array([1.0, 0, 0, 0])

    def tce(v: np.ndarray) -> float:
        var = historical_var_es(v, alpha, kind="losses").var
        return float(v[v >= var].mean())

    assert tce(x + y) > tce(x) + tce(y)  # 2.667 > 2.333 + 0.25
    es = lambda v: historical_var_es(v, alpha, kind="losses").es  # noqa: E731
    assert es(x + y) <= es(x) + es(y) + 1e-12  # equality here (comonotone tails)
    assert es(x) == pytest.approx((3 + 0.2 * 2) / 1.2)


def test_r3_hand_example() -> None:
    """T = 10, α = 0.75 → m = 2.5: VaR = ℓ_(3) = 7, ES = (10 + 8 + 0.5·7)/2.5 = 8.6."""
    losses = np.array([1.0, 10, 3, 8, 2, 7, 0, 5, 4, 6])
    r = historical_var_es(-losses, 0.75)
    assert r.var == 7.0 and r.es == pytest.approx(8.6, abs=1e-12)
    assert historical_var_es(losses, 0.75, kind="losses").es == pytest.approx(8.6, abs=1e-12)
    one = historical_var_es(np.array([-0.05]), 0.99)
    assert one.var == one.es == 0.05
    with pytest.raises(ValueError):
        historical_var_es(np.array([np.nan, 1.0]), 0.95)
    with pytest.raises(ValueError):
        historical_var_es(np.array([0.1]), 1.0)


def test_r4_gaussian_closed_form_vs_simulation() -> None:
    mu, sigma = 0.0004, 0.011
    for alpha in (0.95, 0.99):
        g = gaussian_var_es(mu, sigma, alpha)
        assert g.var == pytest.approx(-mu + sigma * stats.norm.ppf(alpha))
    # Gaussian copula + Gaussian margins (two identical assets → portfolio is Gaussian).
    x = np.random.default_rng(0).normal(mu, sigma, size=(200_000, 1))
    fit = GaussianCopulaFit(corr=np.eye(1), method="normal_scores", repair_distance=0.0,
                            assets=("A00",), n_obs=1, loglik=0.0, aic=0.0)
    m = fit_margins(log_window(x), MarginSpec(kind="empirical"))
    for alpha in (0.95, 0.99):
        sim = simulated_var_es(fit, m, np.ones(1), alpha, n_paths=1_000_000, seed=1)
        ref = historical_var_es(np.expm1(x[:, 0]), alpha)
        assert abs(sim.es - ref.es) < 3 * sim.mc_se + 3e-4
        g = gaussian_var_es(mu, sigma, alpha)
        assert abs(sim.es - g.es) / g.es < 0.02


@PROP
@given(seed=st.integers(0, 1000), n=st.integers(1, 6), alpha=st.sampled_from([0.95, 0.99]))
def test_r5_euler_sums_to_es(seed: int, n: int, alpha: float) -> None:
    rng = np.random.default_rng(seed)
    s = rng.standard_t(4, size=(2000, n)) * 0.01
    w = rng.dirichlet(np.ones(n))
    ces = component_es(s, w, alpha)
    es = historical_var_es(s @ w, alpha).es
    assert ces.sum() == pytest.approx(es, rel=1e-12, abs=1e-15)
    np.testing.assert_allclose(component_es(s, 3 * w, alpha), 3 * ces, rtol=1e-12, atol=1e-15)
    if n == 1:
        assert ces[0] == pytest.approx(historical_var_es(s[:, 0] * w[0], alpha).es)


def _window(t: int = 1500, n: int = 3, seed: int = 0):
    return log_window(0.01 * t_sample(t, equicorr(n, 0.5), 4.0, seed))


def test_r5_tail_risk_report_euler_and_shared_simulation() -> None:
    win = _window()
    w = np.array([0.5, 0.3, 0.2])
    spec = TailRiskSpec(n_paths=20_000)
    rep = tail_risk(win, w, spec)
    for (method, alpha), ces in rep.component_es.items():
        assert ces.sum() == pytest.approx(rep.get(method, alpha).es, rel=1e-12)
    many = tail_risk_many(win, {"p": w, "q": np.full(3, 1 / 3)}, spec)
    assert many["p"].results == rep.results  # identical numbers with the same seed
    methods = {r.method for r in rep.results}
    assert methods == {"historical", "gaussian", "copula_student_t"}
    assert all(r.mc_se is not None and r.mc_se > 0 for r in rep.results
               if r.method.startswith("copula"))
    with pytest.warns(NumericalWarning, match="sum"):
        tail_risk(win, w * 2, TailRiskSpec(n_paths=1000, methods=("historical",)))
    with pytest.raises(ValueError):
        tail_risk(win, np.ones(2), spec)


def test_r6_simple_conversion_per_asset() -> None:
    fit = GaussianCopulaFit(corr=np.eye(1), method="normal_scores", repair_distance=0.0,
                            assets=("A00",), n_obs=1, loglik=0.0, aic=0.0)
    x = 0.03 * np.random.default_rng(3).standard_t(3, size=(5000, 1))
    m = fit_margins(log_window(x))
    sim = simulated_var_es(fit, m, np.ones(1), 0.99, n_paths=200_000, seed=2)
    from quant_os.risk import simulate_returns
    r = simulate_returns(fit, m, 200_000, seed=2)[:, 0]
    assert sim.es == pytest.approx(historical_var_es(np.expm1(r), 0.99).es, rel=1e-12)
    assert sim.es != pytest.approx(historical_var_es(r, 0.99).es, rel=1e-3)
    # Two assets: aggregating log returns with weights is not the portfolio simple return.
    win = _window(2000, 2, 5)
    rep = tail_risk(win, np.array([0.5, 0.5]), TailRiskSpec(n_paths=50_000))
    wrong = historical_var_es(win.values @ np.array([0.5, 0.5]), 0.99).es
    assert rep.get("historical", 0.99).es != pytest.approx(wrong, rel=1e-6)


def test_r7_tail_dependence_raises_es() -> None:
    """Same correlation and margins; t(3) copula ⇒ larger ES99 than the Gaussian copula."""
    corr = equicorr(4, 0.5)
    x = 0.01 * np.random.default_rng(9).standard_normal((5000, 4))
    m = fit_margins(log_window(x))
    common = dict(repair_distance=0.0, assets=names(4), n_obs=5000, loglik=0.0, aic=0.0)
    g = GaussianCopulaFit(corr=corr, method="kendall", **common)
    t = StudentTCopulaFit(corr=corr, nu=3.0, nu_at_bound=None, solver_status="", **common)
    w = np.full(4, 0.25)
    es_g = simulated_var_es(g, m, w, 0.99, n_paths=200_000, seed=4)
    es_t = simulated_var_es(t, m, w, 0.99, n_paths=200_000, seed=4)
    assert es_t.es > es_g.es + 3 * (es_t.mc_se + es_g.mc_se)


def test_tail_risk_single_asset_and_copula_spec() -> None:
    win = _window(1500, 1, 1)
    rep = tail_risk(win, np.ones(1), TailRiskSpec(n_paths=5000))
    assert {r.method for r in rep.results} == {"historical", "gaussian", "copula_margin_only"}
    rep_g = tail_risk(_window(), np.full(3, 1 / 3),
                      TailRiskSpec(n_paths=5000, methods=("copula",),
                                   copula=CopulaSpec(family="gaussian", corr_method="normal_scores")))
    assert rep_g.results[0].method == "copula_gaussian"
    with pytest.raises(TypeError):
        tail_risk(log_window(np.zeros((10, 1)) + 0.01, kind="simple"), np.ones(1))


def test_kupiec_and_exceedances() -> None:
    lr, p = kupiec_pof(10, 1000, 0.99)
    assert lr == pytest.approx(0.0, abs=1e-12) and p == pytest.approx(1.0)
    lr2, p2 = kupiec_pof(25, 1000, 0.99)
    assert lr2 > 10 and p2 < 0.01
    assert kupiec_pof(0, 250, 0.99)[0] == pytest.approx(-2 * 250 * np.log(0.99))
    np.testing.assert_array_equal(var_exceedances(np.array([0.01, 0.03]), np.array([0.02, 0.02])),
                                  [False, True])
    with pytest.raises(ValueError):
        kupiec_pof(5, 3, 0.99)
