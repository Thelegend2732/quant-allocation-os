"""End-to-end price ingestion against a mocked Tiingo API (Spec 01 §5, §6, §10)."""

from __future__ import annotations

import datetime as dt
import json

import duckdb
import httpx
import numpy as np
import polars as pl
import pytest

from quant_os.core.errors import ConfigurationError, IngestionError, ProviderError
from quant_os.data import ingest_prices
from quant_os.data.ingest import INCREMENTAL_OVERLAP_SESSIONS
from quant_os.data.registry import load_asset_registry
from quant_os.data.settings import Settings
from tests.conftest import API_KEY, TICKERS, WINDOW, FakeTiingo, make_payload

START, END = WINDOW


def q(settings: Settings, sql: str, *params: object) -> pl.DataFrame:
    con = duckdb.connect(str(settings.db_path), read_only=True)
    try:
        return con.sql(sql, params=list(params) or None).pl()
    finally:
        con.close()


def issues(settings: Settings, check: str) -> pl.DataFrame:
    return q(settings, 'SELECT * FROM data_quality_issues WHERE "check" = ? ORDER BY date', check)


def snapshot(settings: Settings) -> tuple[pl.DataFrame, pl.DataFrame]:
    mo = q(settings, "SELECT * FROM market_observations ORDER BY asset_id, date, field")
    rd = q(settings, "SELECT * FROM returns_daily ORDER BY asset_id, date")
    return mo, rd


def drop_dates(frame: pl.DataFrame, dates: list[str]) -> pl.DataFrame:
    return frame.filter(~pl.col("date").str.slice(0, 10).is_in(dates))


def set_on(frame: pl.DataFrame, date: str, **values: float) -> pl.DataFrame:
    hit = pl.col("date").str.slice(0, 10) == date
    return frame.with_columns([pl.when(hit).then(pl.lit(v)).otherwise(pl.col(k)).alias(k) for k, v in values.items()])


def run(settings, provider, tickers=TICKERS, start=START, end=END):
    return ingest_prices(tickers, start, end, provider, settings=settings)


# --------------------------------------------------------------- happy path
def test_full_ingestion_populates_every_table(fake_tiingo, provider, settings, sessions) -> None:
    report = run(settings, provider)
    n = sessions.len()
    assert report.status == "success"
    assert report.rows_raw == 5 * n
    assert report.rows_loaded == 5 * n * 8  # 8 canonical fields, none null
    assert report.issues == {}

    assert q(settings, "SELECT count(*) n FROM assets")["n"][0] == load_asset_registry().height  # whole registry
    assert q(settings, "SELECT count(*) n FROM returns_daily")["n"][0] == 5 * n
    log = q(settings, "SELECT * FROM ingestion_log")
    assert log["status"].to_list() == ["success"] and log["run_id"][0] == report.run_id
    cal = q(settings, "SELECT min(date) lo FROM calendar_nyse")
    assert cal["lo"][0] == dt.date(1990, 1, 2)


def test_returns_match_independent_formula(fake_tiingo, provider, settings) -> None:
    run(settings, provider)
    p = fake_tiingo.data["TLT"]
    c, d, s = (p[k].to_numpy() for k in ("close", "divCash", "splitFactor"))
    expected = (c[1:] * s[1:] + d[1:]) / c[:-1] - 1.0
    got = q(settings, "SELECT simple_return FROM returns_daily WHERE asset_id='TLT' ORDER BY date")
    np.testing.assert_allclose(got["simple_return"].to_numpy()[1:], expected, rtol=1e-12)


def test_raw_snapshot_and_manifest_never_contain_the_key(fake_tiingo, provider, settings) -> None:
    report = run(settings, provider)
    assert report.raw_path is not None and report.raw_path.exists()
    manifest_path = report.raw_path.with_name(f"{report.run_id}.manifest.json")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert manifest["row_count"] == report.rows_raw
    assert manifest["sha256"] == q(settings, "SELECT sha256 FROM ingestion_log")["sha256"][0]
    for blob in (manifest_path.read_bytes(), report.raw_path.read_bytes()):
        assert API_KEY.encode() not in blob
    assert all(API_KEY not in str(c.url) for c in fake_tiingo.calls)
    assert all(c.headers["Authorization"] == f"Token {API_KEY}" for c in fake_tiingo.calls)
    raw = pl.read_parquet(report.raw_path)
    assert {"adj_close", "div_cash", "split_factor", "ticker"} <= set(raw.columns)


def test_rerun_is_idempotent(fake_tiingo, provider, settings) -> None:
    run(settings, provider)
    before = snapshot(settings)
    report = run(settings, provider)
    after = snapshot(settings)
    assert report.rows_loaded == 0
    assert before[0].equals(after[0]) and before[1].equals(after[1])
    assert q(settings, "SELECT count(*) n FROM ingestion_log")["n"][0] == 2


def test_incremental_mode_refetches_overlap(fake_tiingo, provider, settings, sessions) -> None:
    mid = dt.date(2020, 6, 30)
    run(settings, provider, tickers=("SPY",), end=mid)
    fake_tiingo.calls.clear()
    report = ingest_prices(["SPY"], None, END, provider, settings=settings)
    first = fake_tiingo.calls[0].url.params["startDate"]
    idx = sessions.to_list().index(mid)
    assert first == sessions[idx - INCREMENTAL_OVERLAP_SESSIONS].isoformat()
    assert report.status == "success"
    n = q(settings, "SELECT count(*) n FROM returns_daily WHERE asset_id='SPY'")["n"][0]
    assert n == sessions.len()


def test_incremental_mode_without_history_starts_in_2005(fake_tiingo, provider, settings) -> None:
    ingest_prices(["SPY"], None, END, provider, settings=settings)
    assert fake_tiingo.calls[0].url.params["startDate"] == "2005-01-03"


# ------------------------------------------------------------- dirty data
def test_holiday_and_weekend_rows_are_dropped_and_logged(fake_tiingo, provider, settings) -> None:
    p = fake_tiingo.data["SPY"]
    extra = p.head(2).with_columns(
        pl.Series("date", ["2020-12-25T00:00:00.000Z", "2020-06-06T00:00:00.000Z"])
    )
    fake_tiingo.data["SPY"] = pl.concat([p, extra]).sort("date")
    report = run(settings, provider)
    assert report.status == "partial"
    found = issues(settings, "non_session_date")
    assert found["date"].to_list() == [dt.date(2020, 6, 6), dt.date(2020, 12, 25)]
    assert (found["severity"] == "warn").all()
    stored = q(settings, "SELECT count(*) n FROM market_observations WHERE date IN ('2020-12-25','2020-06-06')")
    assert stored["n"][0] == 0


def test_duplicate_dates_fail_and_roll_back(fake_tiingo, provider, settings) -> None:
    run(settings, provider)
    before = snapshot(settings)
    p = fake_tiingo.data["GLD"]
    fake_tiingo.data["GLD"] = pl.concat([p, p.slice(10, 1)])
    with pytest.raises(IngestionError, match="duplicate_key") as exc:
        run(settings, provider)
    assert exc.value.report.status == "failed"
    after = snapshot(settings)
    assert before[0].equals(after[0]) and before[1].equals(after[1])
    log = q(settings, "SELECT status FROM ingestion_log ORDER BY started_at")
    assert log["status"].to_list() == ["success", "failed"]
    assert issues(settings, "duplicate_key")["severity"].to_list() == ["error"]


def test_short_gap_filled_long_gap_null_and_logged(fake_tiingo, provider, settings, sessions) -> None:
    s = [d.isoformat() for d in sessions.to_list()]
    short, long_ = s[100:103], s[200:207]
    fake_tiingo.data["EFA"] = drop_dates(fake_tiingo.data["EFA"], short + long_)
    run(settings, provider)
    rd = q(settings, "SELECT * FROM returns_daily WHERE asset_id='EFA' ORDER BY date")
    filled = rd.filter(pl.col("date").cast(pl.String).is_in(short))
    assert filled["is_ffilled"].all() and (filled["simple_return"] == 0.0).all()
    gap = rd.filter(pl.col("date").cast(pl.String).is_in(long_))
    assert gap["simple_return"].is_null().all() and not gap["is_ffilled"].any()
    assert issues(settings, "missing_session").height == 10


def test_late_listed_asset_has_leading_nulls_only(fake_tiingo, provider, settings, sessions) -> None:
    listing = sessions[300]
    fake_tiingo.data["VNQ"] = make_payload(sessions.filter(sessions >= listing), seed=7)
    run(settings, provider)
    rd = q(settings, "SELECT * FROM returns_daily WHERE asset_id='VNQ' ORDER BY date")
    before = rd.filter(pl.col("date") < listing)
    assert before.height == 300 and before["tr_index"].is_null().all()
    assert not before["is_ffilled"].any()
    assert rd.filter(pl.col("date") == listing)["tr_index"][0] == pytest.approx(100.0)
    assert issues(settings, "missing_session").height == 0


@pytest.mark.parametrize(
    "bad",
    [
        {"close": -5.0},
        {"close": 0.0},
        {"high": 1.0, "low": 2.0},
        {"close": 1e6},  # close above high
    ],
)
def test_invalid_ohlc_rows_are_rejected(fake_tiingo, provider, settings, bad) -> None:
    fake_tiingo.data["SPY"] = set_on(fake_tiingo.data["SPY"], "2020-03-16", **bad)
    report = run(settings, provider)
    assert report.status == "partial"
    found = issues(settings, "invalid_ohlc")
    assert found["date"].to_list() == [dt.date(2020, 3, 16)] and found["severity"][0] == "error"
    stored = q(settings, "SELECT count(*) n FROM market_observations WHERE asset_id='SPY' AND date='2020-03-16'")
    assert stored["n"][0] == 0
    filled = q(settings, "SELECT is_ffilled FROM returns_daily WHERE asset_id='SPY' AND date='2020-03-16'")
    assert filled["is_ffilled"][0] is True


def test_vendor_revision_overwrites_and_is_logged(fake_tiingo, provider, settings) -> None:
    first = run(settings, provider)
    fake_tiingo.data["TLT"] = set_on(fake_tiingo.data["TLT"], "2020-05-01", volume=123.0)
    second = run(settings, provider)
    assert second.rows_loaded == 1
    found = issues(settings, "vendor_revision")
    assert found.height == 1 and found["detail"][0].startswith("volume:")
    val = q(settings, "SELECT value, run_id FROM market_observations WHERE asset_id='TLT' AND date='2020-05-01' AND field='volume'")
    assert val["value"][0] == 123.0 and val["run_id"][0] == second.run_id
    # The raw layer keeps both versions.
    old = pl.read_parquet(first.raw_path).filter((pl.col("ticker") == "TLT") & (pl.col("date") == dt.date(2020, 5, 1)))
    new = pl.read_parquet(second.raw_path).filter((pl.col("ticker") == "TLT") & (pl.col("date") == dt.date(2020, 5, 1)))
    assert old["volume"][0] != 123.0 and new["volume"][0] == 123.0


def test_extreme_return_flagged_but_kept(fake_tiingo, provider, settings) -> None:
    p = fake_tiingo.data["GLD"]
    c = p.filter(pl.col("date").str.starts_with("2020-04-01"))["close"][0]
    fake_tiingo.data["GLD"] = set_on(p, "2020-04-01", close=c * 1.4, high=c * 1.41, adjClose=None)
    run(settings, provider)
    found = issues(settings, "extreme_return")
    assert dt.date(2020, 4, 1) in found["date"].to_list()
    kept = q(settings, "SELECT count(*) n FROM market_observations WHERE asset_id='GLD' AND date='2020-04-01' AND field='close'")
    assert kept["n"][0] == 1


def test_stale_price_flagged(fake_tiingo, provider, settings, sessions) -> None:
    p = fake_tiingo.data["SPY"]
    days = [d.isoformat() for d in sessions.to_list()[50:57]]
    hit = pl.col("date").str.slice(0, 10).is_in(days)
    c = p.filter(pl.col("date").str.starts_with(days[0]))
    fake_tiingo.data["SPY"] = p.with_columns(
        pl.when(hit).then(pl.lit(c["close"][0])).otherwise("close").alias("close"),
        pl.when(hit).then(pl.lit(c["high"][0])).otherwise("high").alias("high"),
        pl.when(hit).then(pl.lit(c["low"][0])).otherwise("low").alias("low"),
        pl.when(hit).then(pl.lit(0.0)).otherwise("volume").alias("volume"),
        pl.when(hit).then(pl.lit(None)).otherwise("adjClose").alias("adjClose"),
    )
    run(settings, provider)
    found = issues(settings, "stale_price")
    assert found.height == 1 and found["date"][0] == sessions[50]


def test_odd_split_ratio_flagged_clean_one_not(fake_tiingo, provider, settings, sessions) -> None:
    fake_tiingo.data["SPY"] = make_payload(sessions, seed=0, splits={sessions[100]: 2.0})
    fake_tiingo.data["EFA"] = make_payload(sessions, seed=3, splits={sessions[150]: 1.37})
    report = run(settings, provider)
    found = issues(settings, "odd_split_ratio")
    assert found["entity_id"].to_list() == ["EFA"]
    assert report.status == "success"
    # The 2:1 split does not create a fake -50% return.
    r = q(settings, "SELECT simple_return FROM returns_daily WHERE asset_id='SPY' AND date=?", sessions[100])
    assert abs(r["simple_return"][0]) < 0.1


def test_vendor_rounded_split_is_not_flagged(fake_tiingo, provider, settings, sessions) -> None:
    fake_tiingo.data["EFA"] = make_payload(sessions, seed=3, splits={sessions[150]: 3.000003})
    report = run(settings, provider)
    assert report.status == "success" and report.issues == {}


def test_payload_adj_close_matches_our_returns_exactly(fake_tiingo, provider, settings) -> None:
    """Spec 01 R7: the cross-check compares vendor adjClose with our economic R_t."""
    run(settings, provider)
    assert issues(settings, "adj_close_mismatch").height == 0


def test_isolated_adj_close_mismatch_is_a_warning(fake_tiingo, provider, settings) -> None:
    p = fake_tiingo.data["SPY"]
    a = p.filter(pl.col("date").str.starts_with("2020-02-03"))["adjClose"][0]
    fake_tiingo.data["SPY"] = set_on(p, "2020-02-03", adjClose=a * 1.001)
    report = run(settings, provider)
    assert report.status == "success"
    assert issues(settings, "adj_close_mismatch").height == 2  # the day and the next one


def test_systematic_adj_close_mismatch_fails_run(fake_tiingo, provider, settings) -> None:
    p = fake_tiingo.data["SPY"]
    noise = np.random.default_rng(1).normal(1.0, 1e-3, p.height)
    fake_tiingo.data["SPY"] = p.with_columns(pl.col("adjClose") * noise)
    with pytest.raises(IngestionError, match="adj_close_match_rate"):
        run(settings, provider)
    assert q(settings, "SELECT count(*) n FROM market_observations")["n"][0] == 0


def test_empty_vendor_response_is_not_an_error(fake_tiingo, provider, settings) -> None:
    fake_tiingo.data["GLD"] = fake_tiingo.data["GLD"].head(0)
    report = run(settings, provider)
    assert report.status == "success"
    assert q(settings, "SELECT count(*) n FROM market_observations WHERE asset_id='GLD'")["n"][0] == 0


# ----------------------------------------------------------------- network
def test_retries_on_429_then_succeeds(fake_tiingo, provider, settings, sleeps) -> None:
    fake_tiingo.scripted = [httpx.Response(429), httpx.Response(503)]
    report = run(settings, provider, tickers=("SPY",))
    assert report.status == "success"
    assert sleeps == [1.0, 2.0]


def test_persistent_server_error_fails_and_is_logged(fake_tiingo, provider, settings, sleeps) -> None:
    fake_tiingo.scripted = [httpx.Response(500)] * 4
    with pytest.raises(IngestionError) as exc:
        run(settings, provider, tickers=("SPY",))
    assert isinstance(exc.value.__cause__, ProviderError)
    assert sleeps == [1.0, 2.0, 4.0]
    assert q(settings, "SELECT status FROM ingestion_log")["status"].to_list() == ["failed"]


def test_auth_error_is_not_retried(fake_tiingo, settings, sleeps) -> None:
    from quant_os.data.providers import TiingoProvider

    wrong = TiingoProvider("wrong-key", min_interval=0.0, sleep=sleeps.append)
    with pytest.raises(IngestionError, match="401"):
        run(settings, wrong, tickers=("SPY",))
    assert sleeps == [] and len(fake_tiingo.calls) == 1


def test_non_list_payload_is_a_provider_error(fake_tiingo, provider, settings) -> None:
    fake_tiingo.scripted = [httpx.Response(200, json={"detail": "Error: ticker not found"})]
    with pytest.raises(IngestionError, match="non-list"):
        run(settings, provider, tickers=("SPY",))


# ------------------------------------------------------------ arguments
def test_missing_api_key_is_a_configuration_error(tmp_path, monkeypatch) -> None:
    monkeypatch.delenv("TIINGO_API_KEY", raising=False)
    cfg = Settings(_env_file=None, QOS_DATA_DIR=tmp_path)  # type: ignore[call-arg]
    with pytest.raises(ConfigurationError, match="TIINGO_API_KEY"):
        ingest_prices(["SPY"], START, END, settings=cfg)


def test_unknown_ticker_and_bad_window_rejected(provider, settings) -> None:
    with pytest.raises(ValueError, match="registry"):
        ingest_prices(["XYZ"], START, END, provider, settings=settings)
    with pytest.raises(ValueError, match="after"):
        ingest_prices(["SPY"], END, START, provider, settings=settings)
    with pytest.raises(ValueError, match="empty"):
        ingest_prices([], START, END, provider, settings=settings)
