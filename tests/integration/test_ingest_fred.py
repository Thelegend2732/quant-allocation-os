"""FRED / ALFRED ingestion against a mocked API (Spec 03 §5, §11). No network."""

from __future__ import annotations

import datetime as dt
import json

import duckdb
import httpx
import polars as pl
import pytest

from quant_os.core.errors import ConfigurationError, IngestionError
from quant_os.data import ingest_fred
from quant_os.data.fred import FredProvider
from quant_os.data.macro_quality import parse_vintages
from quant_os.data.settings import Settings
from tests.fred_fake import FRED_KEY, OPEN, FakeFred, daily_rows, monthly_revised_rows

SESS_LO, SESS_HI = dt.date(2019, 1, 2), dt.date(2019, 12, 31)


def q(settings: Settings, sql: str, *params: object) -> pl.DataFrame:
    con = duckdb.connect(str(settings.db_path), read_only=True)
    try:
        return con.sql(sql, params=list(params) or None).pl()
    finally:
        con.close()


def issues(settings: Settings, check: str) -> pl.DataFrame:
    return q(settings, 'SELECT * FROM data_quality_issues WHERE "check" = ? ORDER BY entity_id, date', check)


def table(settings: Settings) -> pl.DataFrame:
    return q(settings, "SELECT * FROM macro_observations ORDER BY series_id, ref_date, realtime_start")


@pytest.fixture
def window(sessions: pl.Series) -> pl.Series:
    return sessions.filter(sessions.is_between(SESS_LO, SESS_HI))


@pytest.fixture
def loaded_fake(fake_fred: FakeFred, window: pl.Series) -> FakeFred:
    fake_fred.rows["DTB3"] = daily_rows(window)
    fake_fred.rows["CPIAUCSL"] = monthly_revised_rows(dt.date(2019, 1, 1), 10)
    return fake_fred


def run(settings, provider, ids=("DTB3", "CPIAUCSL")):
    return ingest_fred(ids, provider=provider, settings=settings)


# ---------------------------------------------------------------- happy path
def test_ingestion_loads_vintages_and_registry(loaded_fake, fred_provider, settings, window) -> None:
    report = run(settings, fred_provider)
    assert report.status == "success" and report.error is None
    n_daily, n_cpi = window.len(), 20
    assert report.rows_raw == n_daily + n_cpi == report.rows_loaded
    t = table(settings)
    assert t.filter(pl.col("series_id") == "CPIAUCSL").height == n_cpi
    assert not t["is_lag_assumed"].any()
    assert q(settings, "SELECT count(*) n FROM macro_series")["n"][0] == 10  # whole registry seeded
    log = q(settings, "SELECT * FROM ingestion_log")
    assert log["status"].to_list() == ["success"] and log["dataset"][0] == "macro_vintages"
    params = json.loads(log["params_json"][0])
    assert set(params["series"]) == {"DTB3", "CPIAUCSL"}


def test_percent_scaled_exactly_once_and_raw_kept_as_received(loaded_fake, fred_provider, settings) -> None:
    report = run(settings, fred_provider, ("DTB3",))
    first = loaded_fake.rows["DTB3"][0]
    got = q(settings, "SELECT value FROM macro_observations WHERE ref_date = ?", dt.date.fromisoformat(first["date"]))
    assert got["value"][0] == pytest.approx(float(first["value"]) / 100, rel=1e-12)
    raw = pl.read_parquet(report.raw_path / "DTB3" / f"{report.run_id}.parquet")
    assert raw["value"].dtype == pl.String and raw["value"][0] == first["value"]
    # replaying the raw layer reproduces the processed values (no double scaling)
    replay, bad = parse_vintages(raw, 0.01, windowed=False)
    assert bad.height == 0
    stored = table(settings).select("ref_date", "value", "realtime_start", "realtime_end")
    assert replay.select(stored.columns).sort("ref_date").equals(stored.sort("ref_date"))


def test_manifest_and_logs_never_contain_the_key(loaded_fake, fred_provider, settings) -> None:
    report = run(settings, fred_provider)
    for sid in ("DTB3", "CPIAUCSL"):
        folder = report.raw_path / sid
        manifest_path = folder / f"{report.run_id}.manifest.json"
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        assert manifest["requests"] and all("api_key" not in r["params"] for r in manifest["requests"])
        for blob in (manifest_path.read_bytes(), (folder / f"{report.run_id}.parquet").read_bytes()):
            assert FRED_KEY.encode() not in blob
    log = q(settings, "SELECT * FROM ingestion_log")
    assert FRED_KEY not in json.dumps(log.to_dicts(), default=str)


def test_missing_marker_is_null_never_zero(loaded_fake, fred_provider, settings) -> None:
    loaded_fake.rows["DTB3"][5]["value"] = "."
    run(settings, fred_provider, ("DTB3",))
    ref = dt.date.fromisoformat(loaded_fake.rows["DTB3"][5]["date"])
    v = q(settings, "SELECT value FROM macro_observations WHERE ref_date = ?", ref)["value"]
    assert v.to_list() == [None]
    assert issues(settings, "missing_reference")["date"].to_list() == [ref]  # info, not an error


# ------------------------------------------------------------- idempotency / revisions
def test_rerun_is_idempotent(loaded_fake, fred_provider, settings) -> None:
    # Jan/Feb 2019 only archived from 2021: forces backfilled (synthetic) rows too.
    loaded_fake.rows["CPIAUCSL"] = [
        {**r, "realtime_start": "2021-06-01"} if r["date"] < "2019-03-01" else r
        for r in loaded_fake.rows["CPIAUCSL"]
        if not (r["date"] < "2019-03-01" and r["realtime_end"] != OPEN)
    ]
    run(settings, fred_provider)
    before = table(settings)
    assert table(settings)["is_lag_assumed"].sum() == 2
    report = run(settings, fred_provider)
    assert report.rows_loaded == 0
    assert table(settings).equals(before)  # bit-for-bit, run_id and ingested_at included


def test_closed_vintage_rewrite_and_missing_upstream(loaded_fake, fred_provider, settings) -> None:
    run(settings, fred_provider, ("CPIAUCSL",))
    rows = loaded_fake.rows["CPIAUCSL"]
    # 1. a new release closes the open vintage of 2019-10 (expected: info)
    last_open = next(r for r in rows if r["date"] == "2019-10-01" and r["realtime_end"] == OPEN)
    last_open["realtime_end"] = "2020-01-10"
    rows.append({"date": "2019-10-01", "value": "300.000", "realtime_start": "2020-01-11", "realtime_end": OPEN})
    # 2. FRED rewrites an archived value (warn)
    rows[0]["value"] = "999.000"
    # 3. an archived vintage disappears upstream (kept, warn)
    gone = rows.pop(3)
    report = run(settings, fred_provider, ("CPIAUCSL",))
    assert report.status == "success"
    assert issues(settings, "vintage_closed").height == 1
    rw = issues(settings, "vendor_history_rewrite")
    assert rw.height == 1 and rw["severity"][0] == "warn" and "999" in rw["detail"][0]
    assert issues(settings, "vintage_missing_upstream").height == 1
    kept = q(
        settings,
        "SELECT * FROM macro_observations WHERE ref_date = ? AND realtime_start = ?",
        dt.date.fromisoformat(gone["date"]),
        dt.date.fromisoformat(gone["realtime_start"]),
    )
    assert kept.height == 1  # point-in-time history is never deleted


# ------------------------------------------------------------- dirty data
@pytest.mark.parametrize(
    ("mutate", "check"),
    [
        (lambda rows: rows.append(dict(rows[0])), "duplicate_key"),
        (lambda rows: rows[0].update(realtime_end="2019-01-01"), "inverted_interval"),
        (lambda rows: rows[0].update(realtime_end="2019-04-20"), "overlapping_vintages"),
        (lambda rows: rows[0].update(realtime_start="2019-01-15"), "published_before_period_end"),
        (lambda rows: rows[0].update(value="n/a"), "unparseable_value"),
    ],
)
def test_fatal_checks_fail_only_their_series(loaded_fake, fred_provider, settings, mutate, check) -> None:
    mutate(loaded_fake.rows["CPIAUCSL"])
    report = run(settings, fred_provider)
    assert report.status == "partial" and "CPIAUCSL" in (report.error or "")
    found = issues(settings, check)
    assert found.height >= 1 and set(found["severity"]) == {"error"}
    t = table(settings)
    assert set(t["series_id"]) == {"DTB3"}  # failed series rolled back / never loaded


def test_all_series_failing_raises_and_logs(loaded_fake, fred_provider, settings) -> None:
    loaded_fake.meta["DTB3"]["units"] = "Percent per annum"
    loaded_fake.meta["CPIAUCSL"]["frequency_short"] = "Q"
    with pytest.raises(IngestionError) as info:
        run(settings, fred_provider)
    assert info.value.report.status == "failed"
    assert q(settings, "SELECT status FROM ingestion_log")["status"].to_list() == ["failed"]
    assert issues(settings, "metadata_mismatch").height == 2
    assert table(settings).height == 0


def test_bounds_warn_but_load(loaded_fake, fred_provider, settings) -> None:
    loaded_fake.rows["DTB3"][10]["value"] = "45.0"  # 45% T-bill: outside [-1%, 20%]
    report = run(settings, fred_provider, ("DTB3",))
    assert report.status == "success"
    oob = issues(settings, "out_of_bounds")
    assert oob.height == 1 and oob["severity"][0] == "warn"


def test_backfilled_observations_get_synthetic_rows(loaded_fake, fred_provider, settings) -> None:
    # Archive starts in 2021: every 2019 observation's first vintage is "late".
    loaded_fake.rows["CPIAUCSL"] = [
        {"date": r["date"], "value": r["value"], "realtime_start": "2021-06-01", "realtime_end": OPEN}
        for r in loaded_fake.rows["CPIAUCSL"]
        if r["realtime_end"] == OPEN
    ]
    run(settings, fred_provider, ("CPIAUCSL",))
    syn = q(settings, "SELECT * FROM macro_observations WHERE is_lag_assumed ORDER BY ref_date")
    assert syn.height == 10
    first = syn.row(0, named=True)
    assert first["ref_date"] == dt.date(2019, 1, 1)
    assert first["realtime_start"] == dt.date(2019, 1, 31) + dt.timedelta(days=45)
    assert first["realtime_end"] == dt.date(2021, 5, 31)
    info = issues(settings, "backfilled_lag_assumed")
    assert info.height == 1 and info["severity"][0] == "info" and info["detail"][0].startswith("10 ")


def test_spread_crosscheck_flags_inconsistent_t10y2y(fake_fred, fred_provider, settings, window) -> None:
    dates = window.head(30)
    fake_fred.rows["DGS10"] = daily_rows(dates, [2.0] * 30)
    fake_fred.rows["DGS2"] = daily_rows(dates, [1.5] * 30)
    spread = [0.5] * 30
    spread[7] = 0.9
    fake_fred.rows["T10Y2Y"] = daily_rows(dates, spread)
    ingest_fred(["DGS10", "DGS2", "T10Y2Y"], provider=fred_provider, settings=settings)
    flagged = issues(settings, "spread_crosscheck")
    assert flagged["date"].to_list() == [dates[7]] and flagged["severity"][0] == "warn"


# ------------------------------------------------------------- pagination / windows
def test_windowed_download_equals_single_request(loaded_fake, settings, tmp_path, sleeps) -> None:
    loaded_fake.rows["CPIAUCSL"] = monthly_revised_rows(dt.date(2015, 1, 1), 50)
    small = FredProvider(FRED_KEY, min_interval=0.0, sleep=sleeps.append, page_limit=7, vintage_page_limit=5,
                         max_vintages_per_request=3)
    report_single = ingest_fred(["CPIAUCSL"], provider=small, settings=settings)
    assert report_single.params["series"]["CPIAUCSL"]["windowed"] is False

    loaded_fake.max_vintages = 4  # now the full-history request is rejected
    other = Settings(_env_file=None, QOS_DATA_DIR=tmp_path / "windowed")  # type: ignore[call-arg]
    report_win = ingest_fred(["CPIAUCSL"], provider=small, settings=other)
    assert report_win.params["series"]["CPIAUCSL"]["windowed"] is True
    assert report_win.rows_raw > report_single.rows_raw  # clipped pieces were re-joined
    cols = ["series_id", "ref_date", "value", "realtime_start", "realtime_end", "is_lag_assumed"]
    assert table(other).select(cols).equals(table(settings).select(cols))


def test_window_of_exactly_the_cap_is_rejected_like_live_fred(loaded_fake, settings, sleeps) -> None:
    """Regression (live run 2026-12-08): a window holding exactly `cap` vintages is refused."""
    loaded_fake.rows["CPIAUCSL"] = monthly_revised_rows(dt.date(2015, 1, 1), 50)
    loaded_fake.max_vintages = 4
    at_cap = FredProvider(FRED_KEY, min_interval=0.0, sleep=sleeps.append, max_vintages_per_request=4)
    with pytest.raises(IngestionError, match="vintage dates"):
        ingest_fred(["CPIAUCSL"], provider=at_cap, settings=settings)


def test_default_window_leaves_margin_below_fred_cap() -> None:
    assert FredProvider("k").max_vintages_per_request <= 2000 // 2


def test_realtime_windows_cover_the_axis(fred_provider) -> None:
    fred_provider.max_vintages_per_request = 2
    w = fred_provider.realtime_windows(["2020-01-05", "2020-02-05", "2020-03-05", "2020-04-05", "2020-05-05"])
    assert w == [
        ("1776-07-04", "2020-03-04"),
        ("2020-03-05", "2020-05-04"),
        ("2020-05-05", "9999-12-31"),
    ]


# ------------------------------------------------------------- HTTP behaviour
def test_retries_on_429_then_succeeds(loaded_fake, fred_provider, settings, sleeps) -> None:
    loaded_fake.scripted = [httpx.Response(429), httpx.Response(503)]
    report = run(settings, fred_provider, ("DTB3",))
    assert report.status == "success"
    assert sleeps[:2] == [1.0, 2.0]


def test_key_is_scrubbed_from_error_messages(loaded_fake, fred_provider, settings) -> None:
    loaded_fake.scripted = [httpx.Response(403, text=f"forbidden for api_key={FRED_KEY}")]
    with pytest.raises(IngestionError) as info:
        run(settings, fred_provider, ("DTB3",))
    assert FRED_KEY not in str(info.value) and "***" in str(info.value)
    log = q(settings, "SELECT error FROM ingestion_log")
    assert FRED_KEY not in log["error"][0]


def test_bad_key_is_a_provider_error(loaded_fake, settings, sleeps) -> None:
    wrong = FredProvider("wrong-key", min_interval=0.0, sleep=sleeps.append)
    with pytest.raises(IngestionError, match="api_key is not registered"):
        ingest_fred(["DTB3"], provider=wrong, settings=settings)


def test_missing_key_and_unknown_series(settings) -> None:
    with pytest.raises(ConfigurationError, match="FRED_API_KEY"):
        ingest_fred(["DTB3"], settings=settings)
    with pytest.raises(ValueError, match="registry"):
        ingest_fred(["NOPE"], settings=settings)
    with pytest.raises(ValueError, match="empty"):
        ingest_fred([], settings=settings)


def test_bhaml_is_not_in_the_registry(settings) -> None:
    with pytest.raises(ValueError, match="registry"):
        ingest_fred(["BAMLH0A0HYM2"], settings=settings)


def test_late_release_after_archive_start_keeps_its_real_date(fake_fred, fred_provider, settings) -> None:
    """Spec 03 Rev 2 R6 regression (live UNRATE Sep-2025, published 2025-11-20 after a
    government shutdown): a late release is logged, never backfilled, never advanced."""
    from quant_os.data import load_macro

    rows = [
        {"date": f"2025-{m:02d}-01", "value": f"{4.0 + m / 10:.1f}",
         "realtime_start": f"2025-{m + 1:02d}-05", "realtime_end": OPEN}
        for m in range(1, 9)
    ]
    rows.append({"date": "2025-09-01", "value": "4.4", "realtime_start": "2025-11-20", "realtime_end": OPEN})
    fake_fred.rows["UNRATE"] = rows
    report = ingest_fred(["UNRATE"], provider=fred_provider, settings=settings)
    assert report.params["series"]["UNRATE"]["late_releases"] == 1
    assert report.params["series"]["UNRATE"]["backfilled"] == 0
    assert table(settings)["is_lag_assumed"].sum() == 0
    late = issues(settings, "late_release")
    assert late["date"].to_list() == [dt.date(2025, 9, 1)] and late["severity"][0] == "info"

    panel = load_macro(["UNRATE"], dt.date(2025, 10, 1), dt.date(2025, 11, 28), as_of=dt.date(2025, 12, 1),
                       mode="realtime", settings=settings)
    import numpy as np

    sep = panel.ref_dates[:, 0] == np.datetime64("2025-09-01")
    assert panel.dates[sep].min() == np.datetime64("2025-11-21")  # first session after 2025-11-20
    before = panel.dates < np.datetime64("2025-11-21")
    assert (panel.ref_dates[before, 0] == np.datetime64("2025-08-01")).all()
    assert not panel.is_lag_assumed.any()
