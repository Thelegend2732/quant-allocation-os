"""Tables behind the data-quality report (Spec 03 §8).

``collect_quality_tables`` reads the processed database (read-only) and returns
plain polars frames; figures are built by :mod:`quant_os.viz.data_quality` and
written by ``scripts/data_quality_report.py``.
"""

from __future__ import annotations

import datetime as dt
from dataclasses import dataclass
from typing import Final

import polars as pl

from quant_os.core.macro_pit import long_panel
from quant_os.data import store
from quant_os.data.ingest import HISTORY_START
from quant_os.data.quality import ADJ_CLOSE_RET_TOL
from quant_os.data.settings import Settings

DEFAULT_RUNS: Final[int] = 20


@dataclass(frozen=True)
class QualityTables:
    """Every table of the report. Each frame may be empty, never ``None``."""

    runs: pl.DataFrame
    prices: pl.DataFrame
    macro: pl.DataFrame
    issues: pl.DataFrame
    coverage: pl.DataFrame
    last_session: dt.date | None
    backtest_start: dt.date


_RUNS_SQL = """
SELECT l.run_id, l.source, l.dataset, l.started_at, l.status, l.rows_raw, l.rows_loaded,
       count(*) FILTER (WHERE i.severity = 'error') AS errors,
       count(*) FILTER (WHERE i.severity = 'warn')  AS warns,
       count(*) FILTER (WHERE i.severity = 'info')  AS infos,
       l.error
FROM ingestion_log l LEFT JOIN data_quality_issues i USING (run_id)
GROUP BY ALL ORDER BY l.started_at DESC LIMIT ?
"""

_PRICES_SQL = """
WITH c AS (
    SELECT asset_id, date, run_id, value AS close FROM market_observations
    WHERE field = 'close' AND source = ?
), rng AS (
    SELECT asset_id, min(date) AS first_date, max(date) AS last_date, count(*) AS sessions_with_close
    FROM c GROUP BY asset_id
), live AS (
    SELECT r.asset_id, count(k.date) AS live_sessions
    FROM rng r JOIN calendar_nyse k ON k.date BETWEEN r.first_date AND r.last_date
    GROUP BY r.asset_id
), ff AS (
    SELECT asset_id, count(*) FILTER (WHERE is_ffilled) AS ffilled_days FROM returns_daily GROUP BY asset_id
), adj AS (
    SELECT asset_id, date, run_id, value AS adj,
           lag(value) OVER w AS adj_prev, lag(run_id) OVER w AS run_prev
    FROM market_observations WHERE field = 'vendor_adj_close' AND source = ?
    WINDOW w AS (PARTITION BY asset_id ORDER BY date)
), adjm AS (
    SELECT a.asset_id,
           avg(CASE WHEN abs(a.adj / a.adj_prev - 1 - d.simple_return) <= ? THEN 1.0 ELSE 0.0 END) AS adj_match_rate
    FROM adj a JOIN returns_daily d USING (asset_id, date)
    WHERE a.run_id = a.run_prev AND d.simple_return IS NOT NULL AND NOT d.is_ffilled
    GROUP BY a.asset_id
), ext AS (
    SELECT entity_id AS asset_id, count(*) AS extreme_return_flags
    FROM data_quality_issues WHERE "check" = 'extreme_return' GROUP BY entity_id
)
SELECT r.asset_id, r.first_date, r.last_date, l.live_sessions, r.sessions_with_close,
       coalesce(f.ffilled_days, 0) AS ffilled_days,
       l.live_sessions - r.sessions_with_close - coalesce(f.ffilled_days, 0) AS unfilled_gap_days,
       coalesce(e.extreme_return_flags, 0) AS extreme_return_flags,
       m.adj_match_rate
FROM rng r JOIN live l USING (asset_id)
LEFT JOIN ff f USING (asset_id) LEFT JOIN adjm m USING (asset_id) LEFT JOIN ext e USING (asset_id)
ORDER BY r.asset_id
"""

_MACRO_SQL = """
WITH obs AS (
    SELECT series_id, ref_date, bool_or(is_lag_assumed) AS lag_assumed,
           arg_min(value, realtime_start) FILTER (WHERE NOT is_lag_assumed) AS first_value,
           max(value) FILTER (WHERE realtime_end = DATE '9999-12-31' AND NOT is_lag_assumed) AS latest_value
    FROM macro_observations GROUP BY series_id, ref_date
), real AS (
    SELECT series_id, count(DISTINCT realtime_start) AS vintages, min(realtime_start) AS first_archived_vintage,
           count(*) AS real_rows
    FROM macro_observations WHERE NOT is_lag_assumed GROUP BY series_id
)
SELECT s.series_id, s.category, s.frequency,
       min(o.ref_date) FILTER (WHERE o.latest_value IS NOT NULL) AS first_ref_date,
       max(o.ref_date) FILTER (WHERE o.latest_value IS NOT NULL) AS last_ref_date,
       count(o.ref_date) AS observations,
       r.vintages, r.first_archived_vintage,
       avg(o.lag_assumed::INT) AS lag_assumed_share,
       avg(o.lag_assumed::INT) FILTER (WHERE o.ref_date >= ?) AS lag_assumed_share_backtest,
       count(*) FILTER (WHERE abs(o.latest_value - o.first_value) > 0) AS revised_observations,
       avg(abs(o.latest_value - o.first_value)) AS mean_abs_revision,
       max(abs(o.latest_value - o.first_value)) AS max_abs_revision
FROM macro_series s JOIN obs o USING (series_id) LEFT JOIN real r USING (series_id)
GROUP BY ALL ORDER BY s.series_id
"""


def _empty_coverage() -> pl.DataFrame:
    return pl.DataFrame(schema={"entity_id": pl.String(), "kind": pl.String(), "year": pl.Int32(), "share": pl.Float64()})


def collect_quality_tables(
    settings: Settings | None = None,
    *,
    source: str = "tiingo",
    backtest_start: dt.date = HISTORY_START,
    runs: int = DEFAULT_RUNS,
) -> QualityTables:
    """Read every table of the data-quality report (Spec 03 §8).

    Parameters
    ----------
    settings : Settings, optional
    source : str
        Price source to report.
    backtest_start : date
        Start of the backtest window for the ``lag_assumed_share_backtest`` column.
    runs : int
        Number of most recent ingestion runs listed.

    Returns
    -------
    QualityTables
        ``macro`` adds ``staleness_sessions`` and ``is_stale`` at the last NYSE
        session (realtime view, ``as_of`` = day after that session).
        ``coverage``: ``entity_id, kind ("price"|"macro"), year, share`` of NYSE
        sessions with a usable value.
    """
    settings = settings or Settings()
    con = store.connect(settings.db_path, read_only=True)
    try:
        calendar = store.sessions_from_db(con)
        run_log = store.query(con, _RUNS_SQL, [runs])
        prices = store.query(con, _PRICES_SQL, [source, source, ADJ_CLOSE_RET_TOL])
        issues = store.query(
            con,
            """
            SELECT l.started_at, i.run_id, i.entity_id, i.date, i."check", i.severity, i.detail
            FROM data_quality_issues i LEFT JOIN ingestion_log l USING (run_id)
            ORDER BY l.started_at DESC, i.entity_id, i.date
            """,
        )
        price_cov = store.query(
            con,
            """
            SELECT asset_id AS entity_id, 'price' AS kind, CAST(year(date) AS INTEGER) AS year,
                   avg((simple_return IS NOT NULL)::INT)::DOUBLE AS share
            FROM returns_daily GROUP BY ALL ORDER BY entity_id, year
            """,
        )
        has_macro = store.has_table(con, "macro_series")
        if has_macro:
            macro = store.query(con, _MACRO_SQL, [backtest_start])
            reg = store.query(con, "SELECT series_id, max_staleness_sessions FROM macro_series")
            last = calendar[-1] if calendar.len() else None
            rows = (
                store.macro_rows(con, list(macro["series_id"]), max_realtime_start=last)
                if last is not None and macro.height
                else None
            )
        else:
            macro, rows, last = pl.DataFrame(), None, (calendar[-1] if calendar.len() else None)
    finally:
        con.close()

    coverage = price_cov.cast({"year": pl.Int32, "share": pl.Float64}) if price_cov.height else _empty_coverage()
    if rows is not None and last is not None and macro.height:
        ids = tuple(macro["series_id"])
        staleness = dict(zip(reg["series_id"], reg["max_staleness_sessions"], strict=True))
        as_of = last + dt.timedelta(days=1)
        long = long_panel(rows, calendar, calendar, ids, staleness, mode="realtime", as_of=as_of)
        at_last = long.filter(pl.col("date") == last).select(
            "series_id",
            pl.col("age_sessions").alias("staleness_sessions"),
            pl.col("value").is_null().alias("is_stale"),
        )
        macro = macro.join(at_last, on="series_id", how="left")
        macro_cov = (
            long.group_by(pl.col("series_id").alias("entity_id"), pl.col("date").dt.year().alias("year"))
            .agg(pl.col("value").is_not_null().mean().alias("share"))
            .with_columns(pl.lit("macro").alias("kind"))
            .select("entity_id", "kind", pl.col("year").cast(pl.Int32), pl.col("share").cast(pl.Float64))
            .sort("entity_id", "year")
        )
        coverage = pl.concat([coverage, macro_cov], how="vertical")
    return QualityTables(
        runs=run_log, prices=prices, macro=macro, issues=issues, coverage=coverage,
        last_session=last, backtest_start=backtest_start,
    )
