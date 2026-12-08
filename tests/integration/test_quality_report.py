"""Data-quality report tables, figures and script (Spec 03 §8, §11)."""

from __future__ import annotations

import datetime as dt

import plotly.graph_objects as go
import polars as pl
import pytest

from quant_os.data import ingest_fred, ingest_prices
from quant_os.data.quality_report import collect_quality_tables
from quant_os.viz.data_quality import coverage_heatmap_figure, issues_summary_figure, table_figure
from scripts.data_quality_report import main as report_main
from tests.conftest import TICKERS, WINDOW
from tests.fred_fake import OPEN, daily_rows, monthly_revised_rows

D = dt.date


@pytest.fixture
def full_db(fake_tiingo, provider, fake_fred, fred_provider, settings, sessions):
    ingest_prices(TICKERS, *WINDOW, provider, settings=settings)
    fake_fred.rows["DTB3"] = daily_rows(sessions)
    # 12 CPI months: Jan-Apr 2019 only archived in 2021 -> 4 of 12 observations backfilled.
    rows = monthly_revised_rows(D(2019, 1, 1), 12)
    fake_fred.rows["CPIAUCSL"] = [
        {**r, "realtime_start": "2021-06-01"} if r["date"] < "2019-05-01" else r
        for r in rows
        if not (r["date"] < "2019-05-01" and r["realtime_end"] != OPEN)
    ]
    ingest_fred(["DTB3", "CPIAUCSL"], provider=fred_provider, settings=settings)
    return settings


def test_tables_on_populated_database(full_db) -> None:
    t = collect_quality_tables(full_db, backtest_start=D(2019, 3, 1))
    assert t.runs.height == 2 and set(t.runs["status"]) == {"success"}
    assert sorted(t.prices["asset_id"]) == sorted(TICKERS)
    assert (t.prices["unfilled_gap_days"] == 0).all() and (t.prices["adj_match_rate"] == 1.0).all()
    cpi = t.macro.filter(pl.col("series_id") == "CPIAUCSL").row(0, named=True)
    assert cpi["observations"] == 12
    assert cpi["lag_assumed_share"] == pytest.approx(4 / 12)
    assert cpi["lag_assumed_share_backtest"] == pytest.approx(2 / 10)  # Mar, Apr of Mar-Dec
    assert cpi["revised_observations"] == 8 and cpi["max_abs_revision"] == pytest.approx(0.5)
    dtb3 = t.macro.filter(pl.col("series_id") == "DTB3").row(0, named=True)
    assert dtb3["lag_assumed_share"] == 0 and dtb3["revised_observations"] == 0
    assert {"price", "macro"} == set(t.coverage["kind"])
    assert t.coverage["share"].is_between(0, 1).all()


def test_figures_on_empty_and_populated_frames(full_db) -> None:
    t = collect_quality_tables(full_db)
    for fig in (
        table_figure(pl.DataFrame(), "empty"),
        table_figure(t.macro, "macro"),
        issues_summary_figure(t.issues),
        issues_summary_figure(t.issues.clear()),
        coverage_heatmap_figure(t.coverage),
        coverage_heatmap_figure(t.coverage.clear()),
    ):
        assert isinstance(fig, go.Figure)


def test_script_writes_html_and_csvs(full_db, tmp_path) -> None:
    out = tmp_path / "reports"
    assert report_main(["--out", str(out)], settings=full_db) == 0
    assert (out / "data_quality.html").stat().st_size > 10_000
    for name in ("runs", "prices", "macro", "issues", "coverage"):
        assert (out / f"data_quality_{name}.csv").exists()


def test_prices_only_database(fake_tiingo, provider, settings) -> None:
    ingest_prices(TICKERS, *WINDOW, provider, settings=settings)
    t = collect_quality_tables(settings)
    assert t.macro.height == 0 and set(t.coverage["kind"]) == {"price"}
