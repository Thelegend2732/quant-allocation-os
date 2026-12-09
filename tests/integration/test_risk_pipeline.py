"""Spec 04 §11.4 I1–I4 and Spec 02 Rev 2 R4: PIT robust covariance pipeline, API and report."""

from __future__ import annotations

import datetime as dt
import importlib.util
import sys
from pathlib import Path

import numpy as np
import polars as pl
import pytest

from quant_os.api import covariance_history, ex_post_evaluation, hrp_allocation, hrp_history
from quant_os.data import ingest_prices
from quant_os.data.loaders import load_returns
from quant_os.optimizers import hrp_weights
from quant_os.risk import (
    CovarianceSpec,
    DenoiseSpec,
    DetoneSpec,
    EWMASpec,
    LedoitWolfSpec,
    estimation_window,
    sample_covariance,
)
from tests.conftest import TICKERS, WINDOW, make_payload

START, END = WINDOW
T = dt.date(2020, 6, 30)
ROOT = Path(__file__).resolve().parents[2]
ROBUST = CovarianceSpec(base=LedoitWolfSpec(), denoise=DenoiseSpec(mp_fit="laloux"))
SPECS = {
    "sample": CovarianceSpec(),
    "lw_cc": CovarianceSpec(base=LedoitWolfSpec()),
    "ewma": CovarianceSpec(base=EWMASpec()),
    "lw_cc+denoise": ROBUST,
    "detoned": CovarianceSpec(base=LedoitWolfSpec(), denoise=DenoiseSpec(mp_fit="laloux"),
                              detone=DetoneSpec()),
}


@pytest.fixture
def loaded(fake_tiingo, provider, settings):
    ingest_prices(TICKERS, START, END, provider, settings=settings)
    return fake_tiingo


def test_i1_estimates_do_not_see_the_future(loaded, provider, settings, sessions) -> None:
    """CLAUDE.md rule 3 for every estimator, the API and the covariance history."""
    before = hrp_allocation(TICKERS, T, settings=settings, estimator=ROBUST,
                            cluster_estimator=SPECS["detoned"])
    hist_before = covariance_history(TICKERS, dt.date(2020, 1, 1), END, SPECS, settings=settings)
    for i, t in enumerate(TICKERS):
        loaded.data[t] = make_payload(sessions, seed=i, start_price=50.0 + 25 * i, perturb_after=T)
    ingest_prices(TICKERS, START, END, provider, settings=settings)
    after = hrp_allocation(TICKERS, T, settings=settings, estimator=ROBUST,
                           cluster_estimator=SPECS["detoned"])
    hist_after = covariance_history(TICKERS, dt.date(2020, 1, 1), END, SPECS, settings=settings)

    np.testing.assert_array_equal(before.weights, after.weights)
    np.testing.assert_array_equal(before.covariance, after.covariance)
    changed_future = False
    for d, rb, ra in zip(hist_before.dates, hist_before.covariances, hist_after.covariances, strict=True):
        for cb, ca in zip(rb, ra, strict=True):
            if d <= T:
                np.testing.assert_array_equal(cb.matrix, ca.matrix)
            else:
                changed_future |= not np.allclose(cb.matrix, ca.matrix)
    assert changed_future


def test_i1_evaluation_scores_move_but_decisions_do_not(loaded, provider, settings, sessions) -> None:
    """The ex-post block after t changes the score at t, never the estimate or HRP weights at t."""
    hist = covariance_history(TICKERS, dt.date(2020, 1, 1), dt.date(2020, 6, 30), SPECS, settings=settings)
    ev_before = ex_post_evaluation(hist, settings=settings)
    for i, t in enumerate(TICKERS):
        loaded.data[t] = make_payload(sessions, seed=i, start_price=50.0 + 25 * i, perturb_after=T)
    ingest_prices(TICKERS, START, END, provider, settings=settings)
    hist2 = covariance_history(TICKERS, dt.date(2020, 1, 1), dt.date(2020, 6, 30), SPECS, settings=settings)
    ev_after = ex_post_evaluation(hist2, settings=settings)
    w_cols = [f"w_{a}" for a in TICKERS]
    assert ev_before.select(w_cols).equals(ev_after.select(w_cols))
    june = pl.col("date") == T
    assert not ev_before.filter(june)["frobenius_loss"].equals(ev_after.filter(june)["frobenius_loss"])
    may = pl.col("date") == dt.date(2020, 5, 29)  # its block ends before T: unchanged
    assert ev_before.filter(may)["frobenius_loss"].equals(ev_after.filter(may)["frobenius_loss"])


def test_i2_late_entrant_enters_by_eligibility(fake_tiingo, provider, settings, sessions) -> None:
    # Listed mid-window so the first eligible window still holds a few leading NaNs.
    listing = dt.date(2019, 7, 10)
    fake_tiingo.data["VNQ"] = fake_tiingo.data["VNQ"].filter(
        pl.col("date").str.slice(0, 10) >= listing.isoformat()
    )
    ingest_prices(TICKERS, START, END, provider, settings=settings)
    hist = covariance_history(TICKERS, dt.date(2020, 1, 1), END, {"lw": SPECS["lw_cc"]}, settings=settings)
    in_vnq = ["VNQ" in row[0].assets for row in hist.covariances]
    first = in_vnq.index(True)
    assert not any(in_vnq[:first]) and all(in_vnq[first:])
    assert hist.covariances[0][0].excluded == {"VNQ": "coverage"}
    entry = hist.covariances[first][0]
    assert entry.n_obs < 252  # complete case drops VNQ's leading NaN rows for every asset
    assert hist.covariances[first - 1][0].n_obs == 252
    w_before = hrp_weights(hist.covariances[first - 1][0])
    w_after = hrp_weights(hist.covariances[first][0])
    assert w_before.weight_map()["VNQ"] == 0.0 and w_after.weight_map()["VNQ"] > 0.0


def test_i3_default_estimator_is_bitwise_phase0(loaded, settings) -> None:
    default = hrp_allocation(TICKERS, T, settings=settings)
    explicit = hrp_allocation(TICKERS, T, settings=settings, estimator=CovarianceSpec())
    panel = load_returns(TICKERS, dt.date(2019, 7, 1), T, kind="simple", as_of=T, settings=settings)
    manual = hrp_weights(sample_covariance(estimation_window(panel, T, 252)), as_of=T)
    assert np.array_equal(default.weights, manual.weights)
    assert np.array_equal(explicit.weights, manual.weights)
    assert np.array_equal(default.covariance, manual.covariance)
    assert default.params["estimator"] == "sample" and default.params["cluster_estimator"] is None


def test_i4_api_with_robust_estimator_and_detoned_tree(loaded, settings) -> None:
    res = hrp_allocation(TICKERS, T, settings=settings, estimator=ROBUST,
                         cluster_estimator=SPECS["detoned"])
    assert (res.weights >= 0).all() and abs(res.weights.sum() - 1) <= 1e-8
    assert res.params["estimator"] == ROBUST.label()
    assert res.params["cluster_estimator"] == SPECS["detoned"].label()
    assert res.params["clustering_corr"] is True
    hist = hrp_history(TICKERS, dt.date(2020, 1, 1), END, settings=settings, estimator=ROBUST)
    np.testing.assert_allclose(hist.weights.sum(axis=1), 1.0, atol=1e-8)
    assert all(r.params["estimator"] == ROBUST.label() for r in hist.results)


def test_ex_post_evaluation_frame(loaded, settings) -> None:
    hist = covariance_history(TICKERS, dt.date(2020, 1, 1), END, SPECS, settings=settings)
    ev = ex_post_evaluation(hist, settings=settings, tree_variants={"tree": ("sample", "detoned")})
    assert ev.height == 12 * (len(SPECS) + 1)
    last = ev.filter(pl.col("date") == dt.date(2020, 12, 31))
    assert last["frobenius_loss"].null_count() == last.height  # no 21 sessions after the end
    scored = ev.filter(pl.col("date") < dt.date(2020, 12, 1))
    assert scored["frobenius_loss"].null_count() == 0
    # No GMV exactly where the detone was applied (singular); a month where the Spec 04
    # Rev 2 gap guard skipped it (denoise k = 0 on the synthetic panel) stays invertible.
    flags = hist.diagnostics_frame().filter(pl.col("estimator") == "detoned").select("date", "is_singular")
    detoned = scored.filter(pl.col("estimator") == "detoned").join(flags, on="date")
    assert detoned["is_singular"].sum() >= 1
    assert (detoned["vfr_gmv"].is_null() == detoned["is_singular"]).all()
    assert scored.filter(pl.col("estimator") == "sample")["vfr_gmv"].null_count() == 0
    first = ev.filter(pl.col("date") == dt.date(2020, 1, 31))
    assert first["hrp_turnover"].null_count() == first.height
    w = ev.select([f"w_{a}" for a in TICKERS]).to_numpy()
    np.testing.assert_allclose(w.sum(axis=1), 1.0, atol=1e-8)
    diag = hist.diagnostics_frame()
    assert diag.height == 12 * len(SPECS)
    assert diag.filter(pl.col("estimator") == "lw_cc")["shrinkage"].null_count() == 0


def test_phase2_script(loaded, settings, tmp_path, monkeypatch, capsys) -> None:
    monkeypatch.setenv("QOS_DATA_DIR", str(settings.data_dir))
    spec = importlib.util.spec_from_file_location("run_risk_phase2", ROOT / "scripts" / "run_risk_phase2.py")
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    sys.modules["run_risk_phase2"] = mod
    spec.loader.exec_module(mod)
    out = tmp_path / "reports"
    code = mod.main(["--as-of", "2020-12-31", "--start", "2020-01-01", "--out", str(out),
                     "--assets", *TICKERS])
    assert code == 0
    html = (out / "risk_phase2.html").read_text(encoding="utf-8")
    assert "<title>Robust Covariance Report</title>" in html and html.count("plotly-graph-div") >= 9
    csv = pl.read_csv(out / "risk_estimators_history.csv")
    assert csv.height == 12 * (len(mod.ESTIMATORS) + len(mod.TREE_VARIANTS))
    printed = capsys.readouterr().out
    assert "Robust covariance report: 12 rebalances" in printed
