"""Spec 11 §12.7: end-to-end robustness pipeline on synthetic replays, and on the real Phase 5 cache when present."""

from __future__ import annotations

import datetime as dt
from pathlib import Path

import numpy as np
import pytest

from quant_os.backtest.cv import block_partition, cscv_splits, n_paths
from quant_os.backtest.frictions import CostModel, apply_fill_costs, ewma_vol, fill_costs, rows_at, trades
from quant_os.backtest.inference import dsr
from quant_os.backtest.overfitting import cpcv_path_stats, pbo
from quant_os.backtest.replay import WeightSchedule, replay
from quant_os.backtest.selection import walk_forward_selection

SESS = np.arange(np.datetime64("2010-01-01"), np.datetime64("2010-01-01") + 2400).astype("datetime64[D]")
DEC = SESS[20:-30:21]
ASSETS = ("A", "B", "C", "D")
AS_OF = dt.date(2026, 12, 9)
REPO = Path(__file__).resolve().parents[2]


def test_synthetic_pipeline_end_to_end() -> None:
    rng = np.random.default_rng(0)
    rets = rng.normal(0.0003, 0.01, (SESS.size, 4))
    trials = [WeightSchedule(label=f"t{j}", dates=DEC, assets=ASSETS, weights=rng.dirichlet(np.ones(4), DEC.size))
              for j in range(8)]
    res = [replay(s, SESS, rets, keep_drift=True) for s in trials]
    d = res[0].dates
    x = np.column_stack([r.returns(10.0) for r in res])
    complete = res[0].segment < res[0].decision_dates.size - 1
    part = block_partition(res[0].segment[complete], 8)
    sp = cscv_splits(8, 4)
    r = pbo(x[complete], part, n_test=4, embargo=10, splits=sp)
    assert 0.0 <= r.pbo <= 1.0 and r.logits.size == 70
    ps = cpcv_path_stats(x[complete], x[complete], part, sp, r.selected, np.arange(0, int(complete.sum()), 5))
    assert ps.n_paths == n_paths(8, 4) and np.all(np.isfinite(ps.sharpe))
    srs = [float(c.mean() / c.std(ddof=1)) for c in x.T]
    assert 0.0 <= dsr(x[:, 0], srs) <= 1.0
    # Frictions: L-only equals replay's net; adding V and I lowers terminal wealth.
    k = rows_at(SESS, res[0].decision_dates)
    sig, adv = ewma_vol(rets)[k], np.full((k.size, 4), 1e8)
    dw = trades(res[0], trials[0])
    lin = apply_fill_costs(res[0], fill_costs(dw, CostModel(linear_bps=10.0), ASSETS))
    np.testing.assert_allclose(lin, res[0].net[10.0], atol=1e-14)
    full = apply_fill_costs(res[0], fill_costs(dw, CostModel(linear_bps=10.0, kappa=0.05, impact_y=0.5, aum=1e9),
                                               ASSETS, sigma=sig, adv=adv))
    assert np.prod(1 + full) < np.prod(1 + lin)
    # Walk-forward selection replays to a valid strategy.
    w = walk_forward_selection([s.label for s in trials], trials, x, d, lookback=252)
    rw = replay(w.schedule, SESS, rets)
    assert np.all(np.isfinite(rw.returns(10.0))) and w.schedule.dates[0] > d[251]


@pytest.mark.slow
@pytest.mark.skipif(not (REPO / "reports" / "cache" / "phase5").exists(), reason="Phase 5 cache not built")
def test_real_report_runs(tmp_path: Path) -> None:
    import sys  # noqa: PLC0415

    sys.path.insert(0, str(REPO / "scripts"))
    from run_robustness_phase5 import main  # noqa: PLC0415

    try:
        rc = main(["--as-of", AS_OF.isoformat(), "--out", str(tmp_path), "--cache-only", "--reps", "200"])
    except FileNotFoundError:
        pytest.skip("cache for this as-of not built")
    assert rc == 0
    for f in ("robustness_phase5.html", "robustness_cscv.csv", "robustness_paths.csv", "robustness_dsr.csv",
              "robustness_costs.csv", "robustness_wfs_daily.csv"):
        assert (tmp_path / f).stat().st_size > 0
