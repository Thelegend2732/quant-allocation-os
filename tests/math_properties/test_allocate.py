"""Spec 06 §13.1 (G1–G8) and §13.6 (D1–D10) through ``allocate``, every spec × preset."""

from __future__ import annotations

import numpy as np
import pytest

from quant_os.core.errors import (
    DegenerateAssetError,
    InfeasibleConstraintsError,
    InsufficientDataError,
    NumericalWarning,
    OptimizationError,
)
from quant_os.optimizers import (
    ConstraintSet,
    CVaRSpec,
    EqualWeightSpec,
    GMVSpec,
    HRPSpec,
    OptimizationInputs,
    RiskBudgetSpec,
    ScenarioSet,
    allocate,
    as_allocation,
    check_feasibility,
    constraint_preset,
    hrp_weights,
)
from quant_os.optimizers.constraints import violations
from tests.opt_helpers import (
    CLASSES,
    SPECS,
    TICKERS,
    covariance,
    gaussian_scenarios,
    inputs,
    random_cov,
    ticker_cov,
    ticker_inputs,
)

PRESETS = {"long_only": constraint_preset("long_only"), "policy": constraint_preset("policy")}
CASES = [(k, p) for k in SPECS for p in PRESETS]
SOLVER_TOL = {"ew": 1e-12, "iv": 1e-12, "hrp": 1e-12, "herc": 1e-12, "gmv": 1e-7, "erc": 3e-6,
              "rb_es": 3e-6, "nco": 1e-7, "min_cvar": 1e-6}
BASE = ticker_inputs()
W_PREV = np.random.default_rng(3).dirichlet(np.ones(14) * 2)


def _eligible_weights(res, assets):
    m = res.weight_map()
    return np.array([m[a] for a in assets])


# ------------------------------------------------------------------------------ G1/G2


@pytest.mark.parametrize(("key", "preset"), CASES)
def test_g1_g2_budget_sign_and_strict_compliance(key: str, preset: str) -> None:
    inp = BASE.model_copy(update={"w_prev": W_PREV})
    res = allocate(inp, SPECS[key], PRESETS[preset])
    w = res.weights
    assert np.isfinite(w).all() and (w >= 0).all() and abs(w.sum() - 1) <= 1e-8
    assert res.assets == TICKERS and res.method == SPECS[key].label()
    rc = check_feasibility(PRESETS[preset], res.eligible, CLASSES, universe=TICKERS, w_prev=W_PREV)
    assert violations(_eligible_weights(res, res.eligible), rc, 1e-8) == []
    assert res.turnover == pytest.approx(0.5 * np.abs(w - W_PREV).sum())
    if preset == "policy":
        assert res.weight_map()["SHY"] <= 0.10 + 1e-8
        assert res.constraints.turnover_cap is not None


@pytest.mark.parametrize("key", list(SPECS))
def test_g1_ineligible_assets_exactly_zero(key: str) -> None:
    s = ticker_cov(TICKERS[:6])
    r = gaussian_scenarios(s, 1000, 1)
    uni = (*TICKERS[:6], "HYG")  # HYG has no data in the window
    res = allocate(inputs(s, TICKERS[:6], scenarios=r, universe=uni), SPECS[key])
    assert res.weight_map()["HYG"] == 0.0 and res.excluded["HYG"] == "not_in_inputs"
    assert res.risk_contributions[-1] == 0.0


@pytest.mark.parametrize("key", ["herc", "erc", "gmv", "rb_es", "min_cvar"])
def test_scenario_coverage_exclusion(key: str) -> None:
    """§4.3: Σ-eligible but missing from the scenario window ⇒ excluded for scenario allocators."""
    s = ticker_cov(TICKERS[:6])
    r = gaussian_scenarios(s[:5, :5], 1000, 1)
    res = allocate(inputs(s, TICKERS[:6], scenarios=r, scenario_assets=TICKERS[:5]), SPECS[key])
    if SPECS[key].needs_scenarios:
        assert res.excluded[TICKERS[5]] == "scenario_window_coverage"
        assert res.weight_map()[TICKERS[5]] == 0.0
    else:
        assert TICKERS[5] in res.eligible
        assert res.extras.get("weight_dropped", 0.0) == pytest.approx(res.weight_map()[TICKERS[5]])


# ------------------------------------------------------------------------------- G3


@pytest.mark.parametrize(("key", "preset"), CASES)
def test_g3_permutation_invariance(key: str, preset: str) -> None:
    p = np.random.default_rng(5).permutation(14)
    names = tuple(TICKERS[i] for i in p)
    s, r = BASE.cov.matrix, BASE.scenarios.values
    inp = inputs(s[np.ix_(p, p)], names, scenarios=r[:, p], w_prev=W_PREV[p])
    a = allocate(BASE.model_copy(update={"w_prev": W_PREV}), SPECS[key], PRESETS[preset])
    b = allocate(inp, SPECS[key], PRESETS[preset])
    assert a.weight_map() == b.weight_map()  # exact: canonical sort


# ------------------------------------------------------------------------------- G4


@pytest.mark.parametrize("c", [1e-3, 5.0])
@pytest.mark.parametrize(("key", "preset"), CASES)
def test_g4_scale_invariance(key: str, preset: str, c: float) -> None:
    a = allocate(BASE, SPECS[key], PRESETS[preset])
    scaled = inputs(BASE.cov.matrix * c, scenarios=BASE.scenarios.values * c)
    b = allocate(scaled, SPECS[key], PRESETS[preset])
    np.testing.assert_allclose(b.weights, a.weights, rtol=0, atol=SOLVER_TOL[key])


# ------------------------------------------------------------------------------- G5


@pytest.mark.parametrize("key", list(SPECS))
def test_g5_constraint_neutrality(key: str) -> None:
    loose = ConstraintSet(default_bounds=(0.0, 0.9999), name="loose")
    a = allocate(BASE, SPECS[key])
    b = allocate(BASE, SPECS[key], loose)
    if a.weights.max() < 0.9999:
        if key in {"ew", "iv", "hrp", "herc", "nco"}:
            np.testing.assert_array_equal(a.weights, b.weights)  # projection short-circuit
        else:
            np.testing.assert_allclose(a.weights, b.weights, atol=max(SOLVER_TOL[key], 1e-8) * 10)


def test_g5_long_only_hrp_is_hrp_bitwise() -> None:
    res = allocate(BASE, HRPSpec())
    ref = hrp_weights(BASE.cov)
    np.testing.assert_array_equal(res.weights, ref.weights)
    adapted = as_allocation(ref, BASE)
    np.testing.assert_array_equal(adapted.weights, res.weights)
    assert adapted.method == res.method


# ------------------------------------------------------------------------------- G6


@pytest.mark.parametrize("key", list(SPECS))
def test_g6_tight_box_is_equal_weight(key: str) -> None:
    n = 6
    s = ticker_cov(TICKERS[:n])
    r = gaussian_scenarios(s, 1000, 2)
    box = ConstraintSet(default_bounds=(1 / n, 1 / n), name="tight")
    res = allocate(inputs(s, TICKERS[:n], scenarios=r), SPECS[key], box)
    np.testing.assert_allclose(res.weights, 1 / n, atol=1e-8)


# ------------------------------------------------------------------------------- G7


@pytest.mark.parametrize(("key", "preset"), CASES)
def test_g7_contributions_and_es_ordering(key: str, preset: str) -> None:
    res = allocate(BASE, SPECS[key], PRESETS[preset])
    assert res.risk_contributions.sum() == pytest.approx(1.0, abs=1e-10)
    assert res.es_contributions.sum() == pytest.approx(1.0, abs=1e-10)
    assert res.es99_contributions.sum() == pytest.approx(1.0, abs=1e-10)
    assert res.ex_ante.es_99 >= res.ex_ante.es_95 > 0
    assert 1.0 <= res.ex_ante.effective_bets <= 14 + 1e-9
    assert 1.0 <= res.ex_ante.effective_n <= 14 + 1e-9
    assert res.ex_ante.vol_ann == pytest.approx(res.ex_ante.vol_daily * np.sqrt(252))


# ------------------------------------------------------------------------------- G8


@pytest.mark.parametrize("seed", [0, 1, 2, 3])
def test_g8_vol_ordering(seed: int) -> None:
    s = random_cov(10, seed)
    inp = inputs(s, TICKERS[:10])
    vol = {k: allocate(inp, SPECS[k]).ex_ante.vol_daily for k in ("gmv", "erc", "ew")}
    assert vol["gmv"] <= vol["erc"] * (1 + 1e-9) <= vol["ew"] * (1 + 1e-9)


# --------------------------------------------------------------------- dirty data (§13.6)


@pytest.mark.parametrize("key", list(SPECS))
def test_d2_identical_pair(key: str) -> None:
    s = ticker_cov(TICKERS[:5])
    s = np.vstack([s, s[3]])
    s = np.column_stack([s, s[:, 3]])
    s[5, 5] = s[3, 3]
    names = (*TICKERS[:5], "HYG")
    r = gaussian_scenarios(ticker_cov(TICKERS[:5]), 1000, 3)
    r = np.column_stack([r, r[:, 3]])
    res = allocate(inputs(s, names, scenarios=r), SPECS[key])
    assert abs(res.weights.sum() - 1) <= 1e-8 and (res.weights >= 0).all()
    if key in {"ew", "iv", "erc"}:
        m = res.weight_map()
        assert m["EEM"] == pytest.approx(m["HYG"], rel=1e-7)


@pytest.mark.parametrize("key", list(SPECS))
def test_d3_near_collinear_and_d4_rank_deficient(key: str) -> None:
    rng = np.random.default_rng(4)
    x = rng.normal(0, 0.01, (6, 8))  # T' = 6 < N' = 8: singular Σ, not flagged
    x[:, 7] = x[:, 6] + rng.normal(0, 1e-9, 6)
    s = np.cov(x, rowvar=False)
    r = gaussian_scenarios(random_cov(8, 4), 1000, 4)
    if key == "gmv":
        with pytest.warns(NumericalWarning, match="non-unique"):
            res = allocate(inputs(s, TICKERS[:8], scenarios=r), SPECS[key])
    else:
        res = allocate(inputs(s, TICKERS[:8], scenarios=r), SPECS[key])
    assert np.isfinite(res.weights).all() and abs(res.weights.sum() - 1) <= 1e-8


@pytest.mark.parametrize("key", [k for k in SPECS if k != "ew"])
def test_d4_is_singular_rejected(key: str) -> None:
    with pytest.raises(OptimizationError, match="singular"):
        allocate(inputs(ticker_cov(TICKERS[:5]), TICKERS[:5], is_singular=True,
                        scenarios=gaussian_scenarios(ticker_cov(TICKERS[:5]), 600)), SPECS[key])


def test_d4_is_singular_allowed_for_equal_weight() -> None:
    res = allocate(inputs(ticker_cov(TICKERS[:5]), TICKERS[:5], is_singular=True), EqualWeightSpec())
    np.testing.assert_allclose(res.weights, 0.2)


def test_d5_too_few_scenarios() -> None:
    s = ticker_cov(TICKERS[:4])
    with pytest.raises(InsufficientDataError):
        allocate(inputs(s, TICKERS[:4], scenarios=gaussian_scenarios(s, 400)), CVaRSpec())
    with pytest.raises(ValueError, match="needs a scenario set"):
        allocate(inputs(s, TICKERS[:4]), CVaRSpec())


@pytest.mark.parametrize("key", list(SPECS))
def test_d6_single_and_two_assets(key: str) -> None:
    s = ticker_cov(("SPY",))
    one = allocate(inputs(s, ("SPY",), scenarios=gaussian_scenarios(s, 600)), SPECS[key])
    assert one.weights.tolist() == [1.0]
    with pytest.raises(InfeasibleConstraintsError):
        allocate(inputs(s, ("SPY",), scenarios=gaussian_scenarios(s, 600)), SPECS[key],
                 ConstraintSet(default_bounds=(0.0, 0.5)))
    s2 = ticker_cov(("SHY", "SPY"))
    two = allocate(inputs(s2, ("SHY", "SPY"), scenarios=gaussian_scenarios(s2, 2000, nu=6.0)),
                   SPECS[key]).weight_map()
    v = np.sqrt(np.diag(s2))
    if key in {"iv", "erc"}:
        assert two["SHY"] == pytest.approx(v[1] / v.sum(), rel=1e-9)  # E3: ERC ∝ 1/σ
    if key in {"hrp", "herc"}:
        assert two["SHY"] == pytest.approx(v[1] ** 2 / (v**2).sum(), rel=1e-9)  # E3: ∝ 1/σ²


def test_e1_no_eligible_asset() -> None:
    inp = OptimizationInputs(universe=("SPY",), cov=covariance(np.zeros((0, 0)), ()),
                             asset_classes=CLASSES)
    with pytest.raises(InsufficientDataError):
        allocate(inp, EqualWeightSpec())


@pytest.mark.parametrize("key", list(SPECS))
def test_d7_constant_series(key: str) -> None:
    s = ticker_cov(TICKERS[:4])
    s[2, :] = s[:, 2] = 0.0
    with pytest.raises(DegenerateAssetError):
        allocate(inputs(s, TICKERS[:4], scenarios=gaussian_scenarios(ticker_cov(TICKERS[:4]), 600)),
                 SPECS[key])


@pytest.mark.parametrize("key", [k for k in SPECS if SPECS[k].needs_scenarios])
def test_d7_constant_scenario_column(key: str) -> None:
    s = ticker_cov(TICKERS[:4])
    r = gaussian_scenarios(s, 1000)
    r[:, 1] = 0.0
    with pytest.raises(DegenerateAssetError):
        allocate(inputs(s, TICKERS[:4], scenarios=r), SPECS[key])


@pytest.mark.parametrize(("key", "preset"), CASES)
def test_d8_shy_like_asset_with_zero_returns(key: str, preset: str) -> None:
    s = ticker_cov()
    r = gaussian_scenarios(s, 1500, 9, nu=4.0)
    shy = TICKERS.index("SHY")
    r[np.random.default_rng(9).uniform(size=1500) < 0.1, shy] = 0.0  # ties at zero (E15)
    res = allocate(inputs(s, scenarios=r), SPECS[key], PRESETS[preset])
    assert abs(res.weights.sum() - 1) <= 1e-8
    if preset == "policy":
        assert res.weight_map()["SHY"] <= 0.1 + 1e-8


def test_d9_non_finite_inputs_rejected() -> None:
    s = ticker_cov(TICKERS[:3])
    bad = s.copy()
    bad[0, 0] = np.inf
    with pytest.raises(ValueError):
        inputs(bad, TICKERS[:3])
    r = gaussian_scenarios(s, 600)
    r[5, 1] = np.nan
    with pytest.raises(ValueError):
        ScenarioSet(values=r, assets=TICKERS[:3])
    with pytest.raises(ValueError):
        inputs(s, TICKERS[:3], mu=np.array([np.nan, 0, 0]))
    with pytest.raises(ValueError):
        inputs(s, TICKERS[:3], w_prev=np.array([0.5, 0.6, -0.1]))
    with pytest.raises(ValueError):
        ScenarioSet(values=np.full((10, 1), -1.0), assets=("SPY",))


@pytest.mark.parametrize("key", list(SPECS))
def test_d10_infeasible_constraints(key: str) -> None:
    cs = ConstraintSet(default_bounds=(0.0, 0.05), name="too_tight")  # 14 × 5% < 100%
    with pytest.raises(InfeasibleConstraintsError) as exc:
        allocate(BASE, SPECS[key], cs)
    assert exc.value.diagnosis


def test_mean_cvar_through_allocate() -> None:
    mu = np.linspace(0.5, 4.0, 14) * 1e-4
    inp = BASE.model_copy(update={"mu": mu})
    lo = allocate(inp, CVaRSpec())
    hi = allocate(inp, CVaRSpec(min_return=0.06))
    assert hi.ex_ante.es_95 >= lo.ex_ante.es_95 - 1e-10
    pos = {a: i for i, a in enumerate(BASE.cov.assets)}
    m = hi.weight_map()
    assert sum(mu[pos[a]] * m[a] for a in TICKERS) >= 0.06 / 252 - 1e-10


def test_turnover_cap_binds_in_history_step() -> None:
    inp = BASE.model_copy(update={"w_prev": np.full(14, 1 / 14)})
    res = allocate(inp, GMVSpec(), constraint_preset("policy"))
    assert res.turnover <= 0.20 + 1e-8
    assert "turnover" in res.constraints.binding_names()


def test_risk_budget_result_reports_deviation() -> None:
    res = allocate(BASE, RiskBudgetSpec())
    assert res.extras["rb_solver"] == "newton" and res.extras["rb_deviation"] <= 1e-10
