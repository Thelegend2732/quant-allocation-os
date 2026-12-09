"""Spec 10 §12: cache round trip (A4), benchmarks, PIT regime labels (L3), reconciliation with Phase 4 (R6)."""

from __future__ import annotations

import datetime as dt
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import polars as pl
import pytest

from quant_os.api.backtest import (
    ASSETS,
    DEFAULT_CACHE_DIR,
    _history_rows,
    _regime_rows,
    cache_path,
    load_regimes,
    load_schedules,
    phase4_cache,
    static_schedule,
)
from quant_os.backtest.conditional import regime_labels

SESS = np.arange(np.datetime64("2010-01-01"), np.datetime64("2010-01-01") + 300).astype("datetime64[D]")
AS_OF = dt.date(2026, 12, 9)
REPO = Path(__file__).resolve().parents[2]


def _fake_history(method: str, preset: str, k: int = 5, seed: int = 0) -> SimpleNamespace:
    rng = np.random.default_rng(seed)
    w = rng.dirichlet(np.ones(len(ASSETS)), size=k)
    res = tuple(SimpleNamespace(ex_ante=SimpleNamespace(vol_ann=0.05 + i / 100), extras={"vt_scale": 0.7})
                for i in range(k))
    return SimpleNamespace(dates=SESS[:k * 20:20], weights=w, results=res, turnover=np.r_[np.nan, np.ones(k - 1) / 10],
                           method=method, preset=preset, assets=ASSETS)


def test_cache_round_trip(tmp_path: Path) -> None:
    h1, h2 = _fake_history("ERC", "policy"), _fake_history("GMV", "long_only", seed=1)
    pl.concat([_history_rows("b) Σ_mix", "monthly", h1), _history_rows("b) Σ_mix", "annual", h2)]).write_parquet(
        tmp_path / "schedules.parquet")
    rh = SimpleNamespace(dates=SESS[:5], filtered=np.eye(3)[[0, 1, 2, 2, 0]], predicted=np.full((5, 3), 1 / 3))
    pl.concat([_regime_rows("monthly", rh), _regime_rows("annual", rh)]).write_parquet(tmp_path / "regimes.parquet")
    s = load_schedules(tmp_path)
    a = s[("b) Σ_mix", "ERC", "policy", "monthly")]
    np.testing.assert_array_equal(a.weights, h1.weights)
    np.testing.assert_allclose(a.ex_ante_vol, [0.05, 0.06, 0.07, 0.08, 0.09])
    assert s[("b) Σ_mix", "GMV", "long_only", "annual")].label.endswith("annual refit")
    r = load_regimes(tmp_path)
    np.testing.assert_array_equal(r["monthly"][1], rh.filtered)


def test_cache_only_without_cache_raises(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        phase4_cache(AS_OF, tmp_path, cache_only=True, log=lambda *_: None)


def test_cache_path_is_git_ignored() -> None:
    gi = (REPO / ".gitignore").read_text(encoding="utf-8").splitlines()
    assert "reports/" in gi and "*.parquet" in gi
    assert DEFAULT_CACHE_DIR.parts[0] == "reports"
    assert cache_path(AS_OF, DEFAULT_CACHE_DIR) != cache_path(dt.date(2026, 11, 30), DEFAULT_CACHE_DIR)


def test_static_schedule_eligibility_and_no_lookahead() -> None:
    r = np.random.default_rng(0).normal(0, 0.01, (300, len(ASSETS)))
    hyg = ASSETS.index("HYG")
    r[:100, hyg] = np.nan
    dates = SESS[[50, 150]]
    ew = static_schedule("EW", dates, SESS, r, None)
    assert ew.weights[0, hyg] == 0.0 and ew.weights[0].sum() == pytest.approx(1.0)
    assert ew.weights[1, hyg] == pytest.approx(1 / len(ASSETS))
    r2 = r.copy()
    r2[151:] = 0.5  # perturb everything after the last decision
    np.testing.assert_array_equal(static_schedule("EW", dates, SESS, r2, None).weights, ew.weights)
    s = static_schedule("60/40", dates, SESS, r, {"SPY": 0.6, "IEF": 0.4})
    assert s.weights[0, ASSETS.index("SPY")] == pytest.approx(0.6)


def test_l3_regime_label_uses_only_rows_up_to_decision() -> None:
    rd = SESS[:10]
    p = np.random.default_rng(1).dirichlet(np.ones(3), size=10)
    p2 = p.copy()
    p2[6:] = np.array([0.0, 0.0, 1.0])  # rewrite history after the decision
    d = SESS[[2, 5]]
    np.testing.assert_array_equal(regime_labels(d, rd, p), regime_labels(d, rd, p2))


@pytest.mark.skipif(not (REPO / "reports" / "regime_allocations.csv").exists()
                    or not (cache_path(AS_OF, REPO / DEFAULT_CACHE_DIR) / "manifest.json").exists(),
                    reason="production Phase 4 CSV or Phase 5 cache not available")
def test_r6_cache_reconciles_with_phase4_csv() -> None:
    """Recomputed Phase 4 weights equal ``regime_allocations.csv`` (R6)."""
    csv = pl.read_csv(REPO / "reports" / "regime_allocations.csv", infer_schema_length=None)
    wide = (csv.pivot(on="asset", index=["variant", "method", "preset", "date"], values="weight")
            .with_columns(pl.col("date").str.to_date()))
    sched = load_schedules(cache_path(AS_OF, REPO / DEFAULT_CACHE_DIR))
    checked = 0
    for (v, m, p, refit), s in sched.items():  # 30 + annual histories (discrete)
        if refit == "annual":
            continue
        g = wide.filter((pl.col("variant") == v) & (pl.col("method") == m) & (pl.col("preset") == p)).sort("date")
        assert g.height == s.dates.size, (v, m, p)
        np.testing.assert_allclose(g.select(ASSETS).to_numpy(), s.weights, rtol=0, atol=1e-10, err_msg=str((v, m, p)))
        checked += 1
    assert checked == 30
