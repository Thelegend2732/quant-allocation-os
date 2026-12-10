"""Spec 12 T3, T6 on the real ``reports/`` tree (slow; skipped when the artifacts are absent).

T3: every fast-lane number the app shows reproduces the corresponding Spec 09 / Phase 5 CSV row.
T6: each fast-lane call finishes in ≤ 2 s after the cache is loaded.
"""

from __future__ import annotations

import datetime as dt
import time
from pathlib import Path

import numpy as np
import polars as pl
import pytest

from quant_os.api.dashboard import ArtifactIndex, load_backtest, load_fast_lane, load_table
from quant_os.simulation.shocks import SHOCKS
from quant_os.viz.summary import (
    FastLaneInputs,
    custom_episodes,
    custom_horizon_risk,
    custom_replay,
    custom_reverse,
    custom_shock,
    single_date_allocation,
    subperiod_backtest,
)

REPORTS = Path(__file__).resolve().parents[2] / "reports"
pytestmark = [pytest.mark.slow]


@pytest.fixture(scope="module")
def idx() -> ArtifactIndex:
    i = ArtifactIndex.scan(REPORTS)
    if not i.stress_caches or not i.artifacts["stress_shocks"].present:
        pytest.skip("real Spec 09 artifacts not built (scripts/run_stress_phase4.py)")
    return i


@pytest.fixture(scope="module")
def fl(idx: ArtifactIndex) -> FastLaneInputs:
    return load_fast_lane(idx)


def test_t3_shocks_reproduce_csv(idx: ArtifactIndex, fl: FastLaneInputs) -> None:
    csv = load_table(idx, "stress_shocks").filter(pl.col("headline"))
    for sh in SHOCKS:  # 8 named shocks (non-temporal)
        for cov in ("Σ_stress", "Σ_t", "Σ_calm", "Σ_mix"):
            for p in ("60/40", "(a) ERC policy"):
                want = csv.filter((pl.col("shock") == sh.key) & (pl.col("cov") == cov) & (pl.col("portfolio") == p))
                got = custom_shock(fl, fl.portfolios[p], dict(zip(sh.assets, sh.returns, strict=True)), cov)
                assert got.pnl == pytest.approx(want["pnl"][0], abs=1e-10)


def test_t3_reverse_reproduces_csv(idx: ArtifactIndex, fl: FastLaneInputs) -> None:
    csv = load_table(idx, "stress_reverse").filter(pl.col("headline"))
    for r in csv.iter_rows(named=True):  # 8 portfolios × losses × Σ sources (non-temporal)
        got = custom_reverse(fl, fl.portfolios[r["portfolio"]], r["loss"], r["cov"])
        assert got.distance == pytest.approx(r["distance"], rel=1e-8)


def test_t3_horizon_risk_reproduces_csv(idx: ArtifactIndex, fl: FastLaneInputs) -> None:
    csv = load_table(idx, "stress_horizon_risk").filter(pl.col("model") == "fhs")
    for p in ("60/40", "(a) ERC policy"):
        for x in custom_horizon_risk(fl, fl.portfolios[p]):
            want = csv.filter((pl.col("portfolio") == p) & (pl.col("h") == x.h) & (pl.col("alpha") == x.alpha))
            assert x.es == pytest.approx(want["es"][0], rel=1e-5)  # float32 path cache
            assert x.var == pytest.approx(want["var"][0], rel=1e-5)


def test_t3_episodes_reproduce_csv(idx: ArtifactIndex, fl: FastLaneInputs) -> None:
    csv = load_table(idx, "stress_episodes")
    for p in ("60/40", "(a) ERC policy"):
        for e in custom_episodes(fl, fl.portfolios[p]):
            want = csv.filter((pl.col("portfolio") == p) & (pl.col("episode") == e.episode))
            assert e.cum_return == pytest.approx(want["cum_return"][0], abs=1e-10)


def test_t3_replay_reproduces_60_40(idx: ArtifactIndex, fl: FastLaneInputs) -> None:
    s = load_table(idx, "performance_summary").filter((pl.col("strategy") == "60/40") & (pl.col("sample") == "common"))
    # the replay starts at the first decision (month-end) in the window and fills at t+1: start at the
    # decision date preceding the CSV's first return session
    decision = s["start"][0] - dt.timedelta(days=4)
    _, st = custom_replay(fl, fl.portfolios["60/40"], decision, s["end"][0], cost_bps=10.0)
    assert st["sharpe"] == pytest.approx(s["sharpe"][0], abs=1e-3)
    assert st["max_drawdown"] == pytest.approx(s["mdd"][0], abs=0.01)


@pytest.mark.parametrize(("method", "preset"), [("ERC", "policy"), ("HRP", "policy"), ("GMV", "long_only")])
def test_t3_allocation_reproduces_pit_weights(fl: FastLaneInputs, method: str, preset: str) -> None:
    name = {("ERC", "policy"): "a) Σ window | ERC | policy", ("HRP", "policy"): "a) Σ window | HRP | policy",
            ("GMV", "long_only"): "a) Σ window | GMV | long_only"}[(method, preset)]
    if name not in fl.portfolios:
        pytest.skip(f"{name} not cached")
    res = single_date_allocation(fl, method, preset)  # type: ignore[arg-type]
    assert np.abs(res.weights - fl.portfolios[name]).max() < 1e-5


def test_t6_latency(idx: ArtifactIndex, fl: FastLaneInputs) -> None:
    w = fl.portfolios["60/40"]
    daily = load_backtest(idx, str(fl.as_of))
    d = daily["date"].unique().sort()
    calls = {
        "shock": lambda: custom_shock(fl, w, {"SPY": -0.3, "TLT": 0.05}, "Σ_stress"),
        "reverse": lambda: custom_reverse(fl, w, 0.15, "Σ_t"),
        "episodes": lambda: custom_episodes(fl, w),
        "horizon_risk": lambda: custom_horizon_risk(fl, w),
        "replay": lambda: custom_replay(fl, w, dt.date(2011, 1, 1), fl.t),
        "subperiod": lambda: subperiod_backtest(daily, "60/40", "fhs_regime", 0.99, d[0], d[-1]),
        "allocate": lambda: single_date_allocation(fl, "Min-CVaR 95", "policy"),
    }
    slow = {}
    for k, f in calls.items():  # seven fast-lane operations (non-temporal)
        t0 = time.perf_counter()
        f()
        slow[k] = time.perf_counter() - t0
    assert max(slow.values()) <= 2.0, slow
