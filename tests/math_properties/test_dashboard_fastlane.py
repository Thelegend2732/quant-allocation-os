"""Spec 12 T7: fast-lane wrappers on dirty inputs (CLAUDE.md rule 4) and basic properties."""

from __future__ import annotations

import datetime as dt
import warnings
from pathlib import Path

import numpy as np
import polars as pl
import pytest
from hypothesis import given, settings
from hypothesis import strategies as hst

from quant_os.api.dashboard import ArtifactIndex, load_backtest, load_fast_lane
from quant_os.core.errors import NumericalError
from quant_os.viz.summary import (
    ALLOCATORS,
    FastLaneInputs,
    custom_episodes,
    custom_horizon_risk,
    custom_replay,
    custom_reverse,
    custom_shock,
    single_date_allocation,
    subperiod_backtest,
    validate_weights,
)
from tests.integration.dashboard_fixture import AS_OF, build_reports


@pytest.fixture(scope="module")
def fl(tmp_path_factory: pytest.TempPathFactory) -> FastLaneInputs:
    root = build_reports(tmp_path_factory.mktemp("fl") / "reports")
    return load_fast_lane(ArtifactIndex.scan(root))


@pytest.fixture(scope="module")
def daily(tmp_path_factory: pytest.TempPathFactory) -> pl.DataFrame:
    root = build_reports(tmp_path_factory.mktemp("bt") / "reports")
    return load_backtest(ArtifactIndex.scan(root), str(AS_OF))


def test_t7_validate_weights_dirty() -> None:
    ok = np.full(4, 0.25)
    assert np.allclose(validate_weights(ok, 4), ok)
    for bad, msg in (([0.5, 0.5, np.nan, 0.0], "finite"), ([0.6, 0.6, -0.2, 0.0], "≥ 0"), ([0.3] * 4, "sum"),
                     ([0.5, 0.5], "4 entries"), ([np.inf, 0, 0, 0], "finite")):
        with pytest.raises(ValueError, match=msg):
            validate_weights(bad, 4)
    assert np.allclose(validate_weights([1, 1, 1, 1], 4, normalize=True), ok)
    with pytest.raises(ValueError, match="zero"):
        validate_weights([0, 0, 0, 0], 4, normalize=True)
    assert np.allclose(validate_weights([1.2, -0.2, 0, 0], 4, long_only=False), [1.2, -0.2, 0, 0])


@settings(max_examples=40, deadline=None)
@given(raw=hst.lists(hst.floats(min_value=0.0, max_value=10.0), min_size=14, max_size=14))
def test_t7_normalized_weights_sum_to_one(raw: list[float]) -> None:
    if sum(raw) < 1e-9:
        return
    assert abs(validate_weights(raw, 14, normalize=True).sum() - 1.0) < 1e-12


def test_t7_shock_dirty(fl: FastLaneInputs) -> None:
    w = fl.portfolios["60/40"]
    with pytest.raises(ValueError, match="at least one"):
        custom_shock(fl, w, {}, "Σ_stress")
    with pytest.raises(ValueError):
        custom_shock(fl, w, {"SPY": -1.0}, "Σ_stress")  # E5 of Spec 09: shocked return must be > −1
    with pytest.raises(ValueError):
        custom_shock(fl, w, {"XYZ": -0.1}, "Σ_stress")
    with pytest.raises(KeyError):
        custom_shock(fl, w, {"SPY": -0.1}, "Σ_unknown")
    r = custom_shock(fl, w, {"SPY": -0.2}, "Σ_stress")
    assert np.isclose(r.asset_returns[fl.assets.index("SPY")], -0.2) and r.pnl_band[0] <= r.pnl <= r.pnl_band[1]


def test_t7_reverse_dirty(fl: FastLaneInputs) -> None:
    w = fl.portfolios["60/40"]
    for loss in (0.0, 1.0, -0.1):
        with pytest.raises(ValueError, match="threshold"):
            custom_reverse(fl, w, loss, "Σ_stress")
    singular = fl.model_copy(update={"sigmas": {**fl.sigmas, "Σ_stress": np.zeros((14, 14))}})
    with pytest.raises(NumericalError):
        custom_reverse(singular, w, 0.1, "Σ_stress")
    nan_cov = fl.sigmas["Σ_t"].copy()
    nan_cov[0, 1] = np.nan
    with pytest.raises(ValueError):
        custom_reverse(fl.model_copy(update={"sigmas": {**fl.sigmas, "Σ_t": nan_cov}}), w, 0.1, "Σ_t")
    a, b = custom_reverse(fl, w, 0.1, "Σ_stress"), custom_reverse(fl, w, 0.2, "Σ_stress")
    assert b.distance > a.distance > 0  # monotone in the loss threshold


def test_t7_single_asset_universe() -> None:
    s = np.busday_offset(np.datetime64("2005-01-03"), np.arange(5600), roll="forward").astype("datetime64[D]")
    one = FastLaneInputs(as_of=dt.date(2026, 12, 9), t=dt.date(2026, 11, 30), assets=("SPY",),
                         sigmas={"Σ_t": np.array([[1e-4]])}, sessions=s,
                         simple=np.random.default_rng(1).normal(0, 0.01, (s.size, 1)), rf=np.zeros(s.size),
                         portfolios={"SPY": np.ones(1)}, headline=("SPY",), oi_cov=np.array([[1e-4]]),
                         oi_cov_assets=("SPY",), oi_cov_n_obs=252, oi_universe=("SPY",), oi_corr=None,
                         oi_scenarios=None, oi_scenario_assets=(), oi_scenario_n_obs=0, asset_classes={})
    r = custom_shock(one, [1.0], {"SPY": -0.1}, "Σ_t")
    assert np.isclose(r.pnl, -0.1)
    assert custom_reverse(one, [1.0], 0.1, "Σ_t").distance > 0
    with pytest.raises(ValueError, match="no cached FHS"):
        custom_horizon_risk(one, [1.0])


def test_t7_replay_constant_and_short(fl: FastLaneInputs) -> None:
    w = fl.portfolios["60/40"]
    with pytest.raises(ValueError, match="two months"):
        custom_replay(fl, w, dt.date(2026, 11, 1), fl.t)
    flat = fl.model_copy(update={"simple": np.zeros_like(fl.simple)})  # zero-variance series
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        df, st = custom_replay(flat, w, dt.date(2020, 1, 1), fl.t, cost_bps=0.0)
    assert st["vol"] == 0.0 and np.isnan(st["sharpe"]) and st["max_drawdown"] == 0.0
    df, st = custom_replay(fl, w, dt.date(2020, 1, 1), fl.t, rebalance="buy_and_hold")
    assert df["wealth"].len() > 0 and np.isfinite(st["cagr"])


def test_t7_horizon_risk_and_episodes(fl: FastLaneInputs) -> None:
    w = fl.portfolios["60/40"]
    hr = custom_horizon_risk(fl, w)
    assert all(x.es >= x.var for x in hr)
    eps = custom_episodes(fl, w)
    assert len(eps) == 8 and all(np.isfinite(e.cum_return) for e in eps)


def test_t7_subperiod_backtest(daily: pl.DataFrame) -> None:
    d = daily["date"].unique().sort()
    full = subperiod_backtest(daily, "60/40", "fhs_regime", 0.99, d[0], d[-1])
    assert full["n"] == d.len() and np.isnan(full["z2_p"]) and 0 <= full["kupiec_p"] <= 1
    with pytest.raises(ValueError, match="too short"):
        subperiod_backtest(daily, "60/40", "fhs_regime", 0.99, d[0], d[5])


@pytest.mark.parametrize("method", ALLOCATORS)
def test_t7_single_date_allocation(fl: FastLaneInputs, method: str) -> None:
    for preset in ("long_only", "policy"):
        res = single_date_allocation(fl, method, preset)  # type: ignore[arg-type]
        assert abs(res.weights.sum() - 1.0) < 1e-6 and res.weights.min() >= -1e-8
    with pytest.raises(ValueError, match="method"):
        single_date_allocation(fl, "MV", "policy")


def test_t7_no_file_access_in_pure_module() -> None:
    src = Path("src/quant_os/viz/summary.py").read_text(encoding="utf-8")
    assert "open(" not in src and "read_csv" not in src and "np.load" not in src
