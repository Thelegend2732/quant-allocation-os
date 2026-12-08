"""Spec 06 §13.7 (I1–I4): point-in-time allocation pipeline on the fixture DuckDB."""

from __future__ import annotations

import datetime as dt
import warnings

import numpy as np
import plotly.graph_objects as go
import polars as pl
import pytest

from quant_os.api import (
    allocation,
    allocation_ex_post,
    allocation_histories,
    allocation_history,
    growth_since,
    hrp_allocation,
    optimization_inputs,
)
from quant_os.api.hrp import _db_sessions
from quant_os.core.errors import InsufficientDataError
from quant_os.data import ingest_prices
from quant_os.data.loaders import load_returns
from quant_os.optimizers import (
    CVaRSpec,
    EqualWeightSpec,
    GMVSpec,
    HERCSpec,
    HRPSpec,
    InverseVolSpec,
    NCOSpec,
    RiskBudgetSpec,
    constraint_preset,
    drift_weights,
)
from quant_os.viz import optimizers as vz
from tests.conftest import TICKERS, WINDOW, make_payload

START, END = WINDOW
T = dt.date(2020, 6, 30)
SW = 300  # scenario window that fits the 2-year fixture; (1 − 0.9)·300 = 30 ≥ 25 tail points
KW = {"scenario_window": SW}
SPECS = {
    "ew": EqualWeightSpec(), "iv": InverseVolSpec(), "gmv": GMVSpec(), "hrp": HRPSpec(),
    "herc": HERCSpec(), "erc": RiskBudgetSpec(), "rb_es": RiskBudgetSpec(risk_measure="es", alpha=0.9),
    "nco": NCOSpec(), "min_cvar": CVaRSpec(alpha=0.9),
}
PRESETS = {"long_only": constraint_preset("long_only"), "policy": constraint_preset("policy")}


@pytest.fixture
def loaded(fake_tiingo, provider, settings):
    ingest_prices(TICKERS, START, END, provider, settings=settings)
    return fake_tiingo


def _histories(settings):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return allocation_histories(TICKERS, dt.date(2020, 1, 1), END, SPECS, PRESETS,
                                    settings=settings, **KW)


def test_inputs_and_single_allocation(loaded, settings) -> None:
    inp = optimization_inputs(TICKERS, T, settings=settings, **KW)
    assert inp.universe == TICKERS and inp.cov.n_obs == 252
    assert inp.scenarios is not None and inp.scenarios.values.shape == (SW, 5)
    assert inp.asset_classes["SPY"] == "equity_us"
    for key, spec in SPECS.items():  # 9 allocators (non-temporal)
        res = allocation(TICKERS, T, spec, PRESETS["policy"], settings=settings, **KW)
        assert abs(res.weights.sum() - 1) <= 1e-8, key
        assert res.as_of == T and res.params["preset"] == "policy"


def test_i1_no_look_ahead_including_drift(loaded, provider, settings, sessions) -> None:
    """CLAUDE.md rule 3: rewriting prices after T leaves every decision ≤ T unchanged,
    including the drifted pre-trade weights and the turnover they imply."""
    single = {k: allocation(TICKERS, T, s, PRESETS["policy"], settings=settings, **KW).weights
              for k, s in SPECS.items()}
    before = _histories(settings)
    for i, t in enumerate(TICKERS):
        loaded.data[t] = make_payload(sessions, seed=i, start_price=50.0 + 25 * i, perturb_after=T)
    ingest_prices(TICKERS, START, END, provider, settings=settings)
    after = _histories(settings)
    for k, s in SPECS.items():
        again = allocation(TICKERS, T, s, PRESETS["policy"], settings=settings, **KW).weights
        np.testing.assert_array_equal(single[k], again)
    changed = 0
    for key, h in before.items():
        h2 = after[key]
        past = h.dates <= np.datetime64(T)
        assert past.sum() >= 1
        np.testing.assert_array_equal(h.dates, h2.dates)
        np.testing.assert_array_equal(h.weights[past], h2.weights[past])
        np.testing.assert_array_equal(h.turnover[past], h2.turnover[past])
        changed += int(not np.allclose(h.weights[~past], h2.weights[~past]))
    assert changed > 0  # the perturbation is real


def test_growth_and_drift_use_only_known_returns(loaded, settings) -> None:
    sessions = _db_sessions(settings)
    decided, t = dt.date(2020, 5, 29), T
    g = growth_since(TICKERS, decided, t, settings, sessions)
    arr = sessions.to_numpy()
    i = int(np.searchsorted(arr, np.datetime64(decided, "D"), side="right"))
    first = sessions[i + 1]  # returns after the execution close (decided + 1 session)
    panel = load_returns(TICKERS, first, t, kind="simple", as_of=t, settings=settings)
    np.testing.assert_allclose(g, np.prod(1 + panel.values, axis=0) - 1, rtol=1e-14)
    assert panel.dates.astype("datetime64[D]").max() <= np.datetime64(t)
    assert growth_since(TICKERS, t, t, settings, sessions).tolist() == [0.0] * 5
    h = allocation_history(TICKERS, dt.date(2020, 1, 1), END, GMVSpec(), PRESETS["policy"],
                           settings=settings)
    k = int(np.flatnonzero(h.dates == np.datetime64(T))[0])
    prev = h.dates[k - 1].astype(dt.date)
    w_tilde = drift_weights(h.weights[k - 1], growth_since(TICKERS, prev, T, settings, sessions))
    assert h.turnover[k] == pytest.approx(0.5 * np.abs(h.weights[k] - w_tilde).sum(), abs=1e-12)
    assert np.isnan(h.turnover[0])
    assert np.nanmax(h.turnover) <= 0.20 + 1e-8


def test_history_contract_and_frames(loaded, settings) -> None:
    hist = _histories(settings)
    assert set(hist) == {(k, p) for k in SPECS for p in PRESETS}
    h = hist[("erc", "policy")]
    assert h.dates.shape == (12,) and h.weights.shape == (12, 5)
    assert h.to_frame().columns == ["date", *TICKERS]
    long = h.frame()
    assert {"weight", "rc_var", "ces_share", "ces99_share", "turnover", "binding"} <= set(long.columns)
    assert long.height == 60
    summ = h.summary_frame()
    assert summ.height == 12 and summ["effective_bets"].min() >= 1.0
    ex = allocation_ex_post({k: hist[k] for k in [("ew", "long_only"), ("gmv", "policy")]},
                            horizon=21, settings=settings)
    assert {"realized_vol", "ex_ante_vol", "vfr"} <= set(ex.columns)
    assert ex.filter(pl.col("date") == dt.date(2020, 12, 31)).height == 0  # no future block


def test_i2_late_entrant_windows(fake_tiingo, provider, settings) -> None:
    """VNQ lists 2019-07-01: Σ-eligible after 252 returns, scenario-eligible after SW."""
    fake_tiingo.data["VNQ"] = fake_tiingo.data["VNQ"].filter(
        pl.col("date").str.slice(0, 10) >= "2019-07-01")
    ingest_prices(TICKERS, START, END, provider, settings=settings)
    early = allocation(TICKERS, dt.date(2020, 3, 31), GMVSpec(), settings=settings, **KW)
    assert early.excluded == {"VNQ": "coverage"} and early.weight_map()["VNQ"] == 0.0
    mid_d = dt.date(2020, 7, 31)
    mid_sigma = allocation(TICKERS, mid_d, GMVSpec(), settings=settings, **KW)
    assert "VNQ" in mid_sigma.eligible
    mid_scen = allocation(TICKERS, mid_d, CVaRSpec(alpha=0.9), settings=settings, **KW)
    assert mid_scen.excluded == {"VNQ": "scenario_window_coverage"}
    late = allocation(TICKERS, dt.date(2020, 10, 30), CVaRSpec(alpha=0.9), settings=settings, **KW)
    assert "VNQ" in late.eligible
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        hist = allocation_histories(TICKERS, dt.date(2020, 1, 1), END,
                                    {"gmv": GMVSpec(), "cvar": CVaRSpec(alpha=0.9)},
                                    PRESETS, settings=settings, **KW)
    entry = hist[("gmv", "policy")]
    vnq = TICKERS.index("VNQ")
    first_in = int(np.flatnonzero(entry.weights[:, vnq] > 0)[0])
    assert entry.turnover[first_in] <= 0.20 + 1e-8  # entry month capped under policy


def test_scenario_allocator_waits_for_its_window(loaded, settings) -> None:
    with pytest.raises(InsufficientDataError):
        allocation(TICKERS, dt.date(2020, 1, 31), CVaRSpec(alpha=0.9), settings=settings,
                   scenario_window=400)
    inp = optimization_inputs(TICKERS, dt.date(2020, 1, 31), settings=settings, scenario_window=400)
    assert inp.scenarios is None  # Σ-only allocators still run


def test_i3_hrp_backward_compatible_bitwise(loaded, settings) -> None:
    ref = hrp_allocation(TICKERS, T, settings=settings)
    ours = allocation(TICKERS, T, HRPSpec(), settings=settings, scenarios="none")
    np.testing.assert_array_equal(ours.weights, ref.weights)
    assert ours.extras["order"] == ref.order


def test_i4_copula_scenarios_reproducible(loaded, settings) -> None:
    # 400 sessions: GPD margins need ≥ 30 exceedances per tail (Spec 05).
    kw = {"scenarios": "copula", "scenario_window": 400, "n_paths": 2000, "settings": settings}
    a = optimization_inputs(TICKERS, END, **kw)
    b = optimization_inputs(TICKERS, END, **kw)
    assert a.scenarios.kind == "copula" and a.scenarios.values.shape == (2000, 5)
    np.testing.assert_array_equal(a.scenarios.values, b.scenarios.values)
    c = optimization_inputs(TICKERS, END, **{**kw, "seed": 7})
    assert not np.array_equal(a.scenarios.values, c.scenarios.values)
    r1 = allocation(TICKERS, END, CVaRSpec(), **kw)
    r2 = allocation(TICKERS, END, CVaRSpec(), **kw)
    np.testing.assert_array_equal(r1.weights, r2.weights)


def test_figures_build(loaded, settings) -> None:
    hist = _histories(settings)
    last = {k: h.results[-1] for k, h in hist.items()}
    groups = {"SPY": "equity", "EFA": "equity", "TLT": "govt", "GLD": "real_assets",
              "VNQ": "real_assets"}
    figs = [
        vz.weights_comparison_figure(last, groups),
        vz.risk_decomposition_figure(last, groups, "policy"),
        vz.weights_history_figure(hist, groups, "policy"),
        vz.turnover_figure(hist),
        vz.concentration_figure(hist, cash_asset="TLT"),
        vz.ex_ante_risk_figure(hist),
        vz.constraint_activity_figure(hist),
    ]
    assert all(isinstance(f, go.Figure) and f.data for f in figs)
