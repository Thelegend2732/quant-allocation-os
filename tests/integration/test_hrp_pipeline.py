"""Spec 02 §7.3, §8: point-in-time HRP pipeline, history, figures and Phase 0 script."""

from __future__ import annotations

import datetime as dt
import importlib.util
import sys
from pathlib import Path

import numpy as np
import polars as pl
import pytest

from quant_os.api import hrp_allocation, hrp_history, month_end_sessions
from quant_os.core.errors import InsufficientDataError
from quant_os.data import ingest_prices
from quant_os.viz import allocation_figure, asset_colors, correlation_figure, weights_history_figure
from tests.conftest import TICKERS, WINDOW, make_payload

START, END = WINDOW
T = dt.date(2020, 6, 30)
ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture
def loaded(fake_tiingo, provider, settings):
    ingest_prices(TICKERS, START, END, provider, settings=settings)
    return fake_tiingo


def test_month_end_sessions() -> None:
    got = month_end_sessions(dt.date(2020, 1, 1), dt.date(2020, 6, 15))
    assert got == [
        dt.date(2020, 1, 31),
        dt.date(2020, 2, 28),
        dt.date(2020, 3, 31),
        dt.date(2020, 4, 30),
        dt.date(2020, 5, 29),
    ]  # 2020-06 is incomplete at 06-15 and must not count as a month end
    assert month_end_sessions(dt.date(2020, 1, 1), dt.date(2020, 5, 29))[-1] == dt.date(2020, 5, 29)


def test_end_to_end_allocation(loaded, settings) -> None:
    res = hrp_allocation(TICKERS, T, settings=settings)
    assert res.assets == TICKERS and res.as_of == T
    assert res.n_obs == 252 and res.excluded == {}
    assert (res.weights > 0).all() and abs(res.weights.sum() - 1) <= 1e-8
    assert sorted(res.order) == sorted(TICKERS)


def test_allocation_does_not_see_the_future(loaded, provider, settings, sessions) -> None:
    """CLAUDE.md rule 3: rewriting every price after T leaves the decision at T unchanged."""
    before = hrp_allocation(TICKERS, T, settings=settings)
    hist_before = hrp_history(TICKERS, dt.date(2020, 1, 1), END, settings=settings)
    for i, t in enumerate(TICKERS):
        loaded.data[t] = make_payload(sessions, seed=i, start_price=50.0 + 25 * i, perturb_after=T)
    ingest_prices(TICKERS, START, END, provider, settings=settings)
    after = hrp_allocation(TICKERS, T, settings=settings)
    hist_after = hrp_history(TICKERS, dt.date(2020, 1, 1), END, settings=settings)

    np.testing.assert_array_equal(before.weights, after.weights)
    np.testing.assert_array_equal(before.covariance, after.covariance)
    past = hist_before.dates <= np.datetime64(T)
    assert past.sum() == 6
    np.testing.assert_array_equal(hist_before.weights[past], hist_after.weights[past])
    assert not np.allclose(hist_before.weights[~past], hist_after.weights[~past])


def test_history_shape_and_dates(loaded, settings) -> None:
    hist = hrp_history(TICKERS, dt.date(2020, 1, 1), END, settings=settings)
    assert hist.dates.shape == (12,) and hist.weights.shape == (12, 5)
    assert hist.dates[0] == np.datetime64("2020-01-31") and hist.dates[-1] == np.datetime64("2020-12-31")
    np.testing.assert_allclose(hist.weights.sum(axis=1), 1.0, atol=1e-8)
    assert all(r.as_of == d.astype(object) for r, d in zip(hist.results, hist.dates, strict=True))
    frame = hist.to_frame()
    assert frame.columns == ["date", *TICKERS] and frame.schema["date"] == pl.Date


def test_history_without_full_window_raises(loaded, settings) -> None:
    with pytest.raises(InsufficientDataError):
        hrp_history(TICKERS, dt.date(2019, 6, 1), dt.date(2019, 8, 31), settings=settings)


def test_late_listed_asset_is_excluded_until_eligible(fake_tiingo, provider, settings, sessions) -> None:
    """Leading NaNs (Spec 00 §4.2): VNQ starts in mid-2019, so early windows lack coverage."""
    listing = dt.date(2019, 7, 1)
    fake_tiingo.data["VNQ"] = fake_tiingo.data["VNQ"].filter(
        pl.col("date").str.slice(0, 10) >= listing.isoformat()
    )
    ingest_prices(TICKERS, START, END, provider, settings=settings)
    early = hrp_allocation(TICKERS, dt.date(2020, 1, 31), settings=settings)
    assert early.excluded == {"VNQ": "coverage"} and early.weights[4] == 0.0
    assert abs(early.weights.sum() - 1) <= 1e-8
    late = hrp_allocation(TICKERS, dt.date(2020, 9, 30), settings=settings)
    assert late.excluded == {} and late.weights[4] > 0


def test_figures(loaded, settings) -> None:
    res = hrp_allocation(TICKERS, T, settings=settings)
    hist = hrp_history(TICKERS, dt.date(2020, 1, 1), END, settings=settings)
    alloc = allocation_figure(res)
    bars = [t for t in alloc.data if t.type == "bar"]
    assert len(bars) == 1 and list(alloc.layout.xaxis2.ticktext) == list(res.order)
    w = res.weight_map()
    np.testing.assert_allclose(bars[0].y, [w[a] for a in res.order])
    assert len([t for t in alloc.data if t.type == "scatter"]) == len(TICKERS) - 1  # merges
    stacked = weights_history_figure(hist)
    colors = asset_colors(TICKERS)
    assert [t.name for t in stacked.data] == list(TICKERS)
    assert [t.fillcolor for t in stacked.data] == [colors[a] for a in TICKERS]
    heat = correlation_figure(res)
    assert list(heat.data[1].x) == list(res.order)


def test_phase0_script(loaded, settings, tmp_path, monkeypatch, capsys) -> None:
    monkeypatch.setenv("QOS_DATA_DIR", str(settings.data_dir))
    spec = importlib.util.spec_from_file_location("run_hrp_phase0", ROOT / "scripts" / "run_hrp_phase0.py")
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    sys.modules["run_hrp_phase0"] = mod
    spec.loader.exec_module(mod)
    out = tmp_path / "reports"
    code = mod.main(["--as-of", "2020-12-31", "--start", "2020-01-01", "--out", str(out)])
    assert code == 0
    html = (out / "hrp_phase0.html").read_text(encoding="utf-8")
    assert "<title>HRP Phase 0</title>" in html and html.count("plotly-graph-div") >= 3
    csv = pl.read_csv(out / "hrp_weights_history.csv")
    assert csv.height == 12 and csv.columns == ["date", *TICKERS]
    printed = capsys.readouterr().out
    assert "HRP allocation as of 2020-12-31" in printed
