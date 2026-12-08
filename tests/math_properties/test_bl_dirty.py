"""Spec 07 §13.4 (D2–D10): Black-Litterman and mean-variance on dirty inputs."""

from __future__ import annotations

import warnings

import numpy as np
import pytest

from quant_os.core.errors import InfeasibleConstraintsError, NumericalWarning, OptimizationError
from quant_os.optimizers import (
    BlackLittermanSpec,
    ConstraintSet,
    EquilibriumSpec,
    GroupLimit,
    Leg,
    MeanVarianceSpec,
    OptimizationInputs,
    PriorSpec,
    ViewCandidate,
    allocate,
    black_litterman,
    build_pick_matrix,
    build_return_model,
)
from quant_os.optimizers.return_model import ReturnModel
from tests.opt_helpers import CLASSES, TICKERS, covariance, ticker_cov


def inputs_for(rm: ReturnModel, assets) -> OptimizationInputs:
    return OptimizationInputs(universe=tuple(assets), cov=covariance(rm.cov_prior, tuple(assets)),
                              mu=rm.mu_total, returns=rm,
                              asset_classes={a: CLASSES.get(a, "equity_us") for a in assets})


def test_d2_identical_assets() -> None:
    a = ("SPY", "IVV", "TLT")
    v = np.array([0.01, 0.01, 0.008])
    c = np.array([[1, 1, -0.3], [1, 1, -0.3], [-0.3, -0.3, 1]])
    s = c * v[:, None] * v[None, :]
    rm = build_return_model(EquilibriumSpec(prior=PriorSpec(weights="equal")), covariance(s, a), 0.0)
    assert rm.bl is not None
    np.testing.assert_allclose(rm.mu_excess[0], rm.mu_excess[1], rtol=1e-14)
    twin = ViewCandidate("twin", "relative", Leg(assets=("SPY",)), Leg(assets=("IVV",)), "static",
                         None, q_ann=0.01)
    ps = build_pick_matrix([twin], a, np.full(3, 1 / 3), s, 0.05)
    assert ps.dropped == {"twin": "degenerate_view_portfolio"}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", NumericalWarning)
        r = allocate(inputs_for(rm, a), MeanVarianceSpec(cov_source="prior"))
    assert abs(r.weights.sum() - 1) < 1e-8
    assert r.weights[0] + r.weights[1] == pytest.approx(2 / 3, abs=1e-6)


def test_d3_near_collinear_pair_is_finite() -> None:
    a = TICKERS
    rng = np.random.default_rng(1)
    x = rng.multivariate_normal(np.zeros(len(a)), ticker_cov(a), size=400)
    i, j = a.index("SPY"), a.index("IWM")
    x[:, j] = 1.3 * x[:, i] + 1e-6 * rng.normal(size=400)  # ρ ≈ 1 − 1e-8
    s = np.cov(x, rowvar=False)
    rm = build_return_model(BlackLittermanSpec(), covariance(s, a), 1e-4)
    for obj in ("utility", "max_sharpe"):  # two objectives
        r = allocate(inputs_for(rm, a), MeanVarianceSpec(objective=obj))  # type: ignore[arg-type]
        assert np.isfinite(r.weights).all()


def test_d4_singular_sample_cov_warns_and_detoned_rejected() -> None:
    rng = np.random.default_rng(0)
    a = TICKERS[:8]
    x = rng.normal(0, 0.01, size=(6, 8))  # T' = 6 < N' = 8
    s = np.cov(x, rowvar=False)
    rm = build_return_model(EquilibriumSpec(prior=PriorSpec(weights="equal")), covariance(s, a), 0.0)
    with pytest.warns(NumericalWarning):
        r = allocate(inputs_for(rm, a), MeanVarianceSpec(cov_source="prior"))
    assert abs(r.weights.sum() - 1) < 1e-8
    with pytest.raises(OptimizationError):
        build_return_model(EquilibriumSpec(), covariance(ticker_cov(), TICKERS, is_singular=True), 0.0)


def test_d6_single_and_two_assets() -> None:
    a1 = ("SPY",)
    rm = build_return_model(EquilibriumSpec(), covariance(np.array([[1e-4]]), a1), 0.0)
    for obj in ("utility", "max_sharpe"):  # two objectives
        r = allocate(inputs_for(rm, a1), MeanVarianceSpec(objective=obj))  # type: ignore[arg-type]
        assert r.weights.tolist() == [1.0]
    neg = ReturnModel(as_of=None, kind="historical", assets=a1, mu_excess=np.array([-1e-4]),
                      rf_daily=0.0, cov_prior=np.array([[1e-4]]), label="h")
    with pytest.raises(OptimizationError):
        allocate(inputs_for(neg, a1), MeanVarianceSpec(objective="max_sharpe"))
    a2 = ("SPY", "TLT")
    s = np.array([[1.44e-4, -2e-5], [-2e-5, 8.1e-5]])
    rm2 = build_return_model(EquilibriumSpec(), covariance(s, a2), 0.0)
    r = allocate(inputs_for(rm2, a2), MeanVarianceSpec(cov_source="prior"))
    w_ref = np.array([0.25, 0.06]) / 0.31
    np.testing.assert_allclose([r.weight_map()[x] for x in a2], w_ref, atol=1e-8)


def test_d8_shy_not_dominant_under_equilibrium() -> None:
    """§9: MV(Π) holds SHY near its reference weight, unlike GMV (~ all SHY)."""
    from quant_os.optimizers import GMVSpec

    a = TICKERS
    rm = build_return_model(EquilibriumSpec(), covariance(ticker_cov(a), a), 1e-4)
    r = allocate(inputs_for(rm, a), MeanVarianceSpec())
    g = allocate(inputs_for(rm, a), GMVSpec())
    assert r.weight_map()["SHY"] < 0.15
    assert g.weight_map()["SHY"] > 0.5


def test_d9_non_finite_inputs_rejected() -> None:
    a = TICKERS
    s = ticker_cov(a)
    with pytest.raises(ValueError):
        ReturnModel(as_of=None, kind="historical", assets=a, mu_excess=np.full(len(a), np.nan),
                    rf_daily=0.0, cov_prior=s)
    with pytest.raises(ValueError):
        ViewCandidate  # noqa: B018 - schema check below
        from quant_os.optimizers import ViewSpec
        import datetime as dt

        ViewSpec(name="x", kind="absolute", long=Leg(assets=("SPY",)), q_ann=float("inf"),
                 effective_from=dt.date(2024, 1, 1))
    with pytest.raises(ValueError):
        black_litterman(s, np.full(len(a), np.inf), 2.5, 0.05,
                        build_pick_matrix([], a, np.full(len(a), 1 / len(a)), s, 0.05))


def test_d10_infeasible_constraints_and_targets() -> None:
    a = TICKERS
    rm = build_return_model(EquilibriumSpec(), covariance(ticker_cov(a), a), 0.0)
    bad = ConstraintSet(name="bad", default_bounds=(0.0, 0.05))  # 14 × 5% < 100%
    with pytest.raises(InfeasibleConstraintsError):
        allocate(inputs_for(rm, a), MeanVarianceSpec(), bad)
    with pytest.raises(InfeasibleConstraintsError):
        allocate(inputs_for(rm, a), MeanVarianceSpec(objective="min_variance", target_return=5.0))
    grp = ConstraintSet(name="g", groups={"eq": GroupLimit(by="asset_group", value="equity", lower=0.9)},
                        default_bounds=(0.0, 0.2))
    with pytest.raises(InfeasibleConstraintsError):
        allocate(inputs_for(rm, a), MeanVarianceSpec(objective="max_sharpe"), grp)
