"""DuckDB processed layer (Spec 01 §4): schema, upserts and derived tables."""

from __future__ import annotations

import datetime as dt
import json
from pathlib import Path

import duckdb
import polars as pl

from quant_os.core.returns import total_return_frame
from quant_os.data.providers import CANONICAL_FIELDS

_DDL = """
CREATE TABLE IF NOT EXISTS assets (
    asset_id VARCHAR PRIMARY KEY,
    name VARCHAR,
    asset_class VARCHAR,
    currency VARCHAR,
    exchange VARCHAR,
    inception_date DATE,
    source VARCHAR
);
CREATE TABLE IF NOT EXISTS market_observations (
    date DATE NOT NULL,
    asset_id VARCHAR NOT NULL,
    field VARCHAR NOT NULL,
    value DOUBLE NOT NULL,
    source VARCHAR NOT NULL,
    run_id VARCHAR NOT NULL,
    ingested_at TIMESTAMP NOT NULL,
    PRIMARY KEY (date, asset_id, field, source)
);
CREATE TABLE IF NOT EXISTS returns_daily (
    date DATE,
    asset_id VARCHAR,
    simple_return DOUBLE,
    log_return DOUBLE,
    tr_index DOUBLE,
    is_ffilled BOOLEAN
);
CREATE TABLE IF NOT EXISTS calendar_nyse (date DATE PRIMARY KEY);
CREATE TABLE IF NOT EXISTS ingestion_log (
    run_id VARCHAR PRIMARY KEY,
    source VARCHAR,
    dataset VARCHAR,
    params_json VARCHAR,
    started_at TIMESTAMP,
    finished_at TIMESTAMP,
    rows_raw BIGINT,
    rows_loaded BIGINT,
    status VARCHAR,
    raw_path VARCHAR,
    sha256 VARCHAR,
    error VARCHAR
);
CREATE TABLE IF NOT EXISTS macro_series (
    series_id VARCHAR PRIMARY KEY,
    name VARCHAR,
    category VARCHAR,
    frequency VARCHAR,
    units_raw VARCHAR,
    scale DOUBLE,
    revised BOOLEAN,
    assumed_lag_days BIGINT,
    max_plausible_lag_days BIGINT,
    max_staleness_sessions BIGINT,
    bound_min DOUBLE,
    bound_max DOUBLE,
    history_start DATE
);
CREATE TABLE IF NOT EXISTS macro_observations (
    series_id VARCHAR NOT NULL,
    ref_date DATE NOT NULL,
    value DOUBLE,
    realtime_start DATE NOT NULL,
    realtime_end DATE NOT NULL,
    is_lag_assumed BOOLEAN NOT NULL,
    run_id VARCHAR NOT NULL,
    ingested_at TIMESTAMP NOT NULL,
    PRIMARY KEY (series_id, ref_date, realtime_start)
);
CREATE TABLE IF NOT EXISTS data_quality_issues (
    run_id VARCHAR,
    entity_id VARCHAR,
    date DATE,
    "check" VARCHAR,
    severity VARCHAR,
    detail VARCHAR
);
"""


def query(con: duckdb.DuckDBPyConnection, sql: str, params: list[object] | None = None) -> pl.DataFrame:
    """Run a SELECT and return a polars DataFrame (DuckDB 2.x relation API)."""
    return con.sql(sql, params=params).pl()


def run(con: duckdb.DuckDBPyConnection, sql: str, params: list[object] | None = None) -> list[tuple]:
    """Run a statement and consume its result so the connection is free for the next one."""
    return con.execute(sql, params or []).fetchall()


def connect(db_path: Path, *, read_only: bool = False) -> duckdb.DuckDBPyConnection:
    """Open the processed database; creates the schema unless ``read_only``."""
    if read_only:
        if not db_path.exists():
            raise FileNotFoundError(f"no processed database at {db_path}; run an ingestion first")
        return duckdb.connect(str(db_path), read_only=True)
    db_path.parent.mkdir(parents=True, exist_ok=True)
    con = duckdb.connect(str(db_path))
    run(con, _DDL)
    return con


def refresh_calendar(con: duckdb.DuckDBPyConnection, sessions: pl.Series) -> None:
    cal = sessions.alias("date").to_frame()
    con.register("_cal", cal)
    run(con, "DELETE FROM calendar_nyse; INSERT INTO calendar_nyse SELECT date FROM _cal")
    con.unregister("_cal")


def upsert_assets(con: duckdb.DuckDBPyConnection, registry: pl.DataFrame) -> None:
    con.register("_assets", registry)
    run(
        con,
        """
        INSERT INTO assets SELECT asset_id, name, asset_class, currency, exchange,
                                  inception_date, source FROM _assets
        ON CONFLICT (asset_id) DO UPDATE SET
            name = excluded.name, asset_class = excluded.asset_class,
            currency = excluded.currency, exchange = excluded.exchange,
            inception_date = excluded.inception_date, source = excluded.source
        """
    )
    con.unregister("_assets")


def last_dates(con: duckdb.DuckDBPyConnection, source: str) -> dict[str, dt.date]:
    rows = run(
        con,
        "SELECT asset_id, max(date) FROM market_observations WHERE source = ? GROUP BY asset_id",
        [source],
    )
    return {a: d for a, d in rows}


def to_long(clean: pl.DataFrame, source: str) -> pl.DataFrame:
    """Canonical wide batch -> long ``date | asset_id | field | value | source`` (nulls dropped)."""
    return (
        clean.unpivot(index=["date", "asset_id"], on=list(CANONICAL_FIELDS), variable_name="field")
        .filter(pl.col("value").is_not_null() & pl.col("value").is_not_nan())
        .with_columns(pl.lit(source).alias("source"))
    )


def upsert_observations(
    con: duckdb.DuckDBPyConnection,
    long: pl.DataFrame,
    *,
    run_id: str,
    ingested_at: dt.datetime,
) -> tuple[int, pl.DataFrame]:
    """Insert new values and overwrite changed ones; unchanged rows are untouched.

    Returns
    -------
    (rows_written, revisions) where ``revisions`` lists values that changed
    (``date, asset_id, field, old, new``) — Spec 01 §5.2.
    """
    con.register("_batch", long)
    revisions = query(
        con,
        """
        SELECT b.date, b.asset_id, b.field, m.value AS old, b.value AS new
        FROM _batch b JOIN market_observations m USING (date, asset_id, field, source)
        WHERE m.value <> b.value
        ORDER BY b.asset_id, b.date, b.field
        """,
    )
    written = run(
        con,
        """
        INSERT INTO market_observations
        SELECT b.date, b.asset_id, b.field, b.value, b.source, ?, ?
        FROM _batch b LEFT JOIN market_observations m USING (date, asset_id, field, source)
        WHERE m.value IS NULL OR m.value <> b.value
        ON CONFLICT (date, asset_id, field, source) DO UPDATE SET
            value = excluded.value, run_id = excluded.run_id, ingested_at = excluded.ingested_at
        """,
        [run_id, ingested_at],
    )
    con.unregister("_batch")
    return int(written[0][0]) if written else 0, revisions


def observations_wide(
    con: duckdb.DuckDBPyConnection, source: str, *, as_of: dt.date | None = None
) -> pl.DataFrame:
    """Close, dividend and split factor per (date, asset), optionally truncated at ``as_of``."""
    return query(
        con,
        """
        SELECT date, asset_id,
               max(value) FILTER (WHERE field = 'close')        AS close,
               max(value) FILTER (WHERE field = 'dividend')     AS dividend,
               max(value) FILTER (WHERE field = 'split_factor') AS split_factor
        FROM market_observations
        WHERE source = ? AND (CAST(? AS DATE) IS NULL OR date <= CAST(? AS DATE))
        GROUP BY date, asset_id
        HAVING close IS NOT NULL
        """,
        [source, as_of, as_of],
    )


def sessions_from_db(con: duckdb.DuckDBPyConnection) -> pl.Series:
    return query(con, "SELECT date FROM calendar_nyse ORDER BY date")["date"]


def rebuild_returns_daily(con: duckdb.DuckDBPyConnection, source: str) -> int:
    frame = total_return_frame(observations_wide(con, source), sessions_from_db(con))
    con.register("_ret", frame)
    run(con, "DELETE FROM returns_daily; INSERT INTO returns_daily SELECT * FROM _ret")
    con.unregister("_ret")
    return frame.height


def write_run_log(
    con: duckdb.DuckDBPyConnection,
    *,
    run_id: str,
    source: str,
    dataset: str,
    params: dict[str, object],
    started_at: dt.datetime,
    finished_at: dt.datetime,
    rows_raw: int,
    rows_loaded: int,
    status: str,
    raw_path: Path | None,
    sha256: str | None,
    error: str | None,
    issues: pl.DataFrame,
) -> None:
    run(
        con,
        "INSERT INTO ingestion_log VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
        [
            run_id,
            source,
            dataset,
            json.dumps(params, default=str, sort_keys=True),
            started_at,
            finished_at,
            rows_raw,
            rows_loaded,
            status,
            str(raw_path) if raw_path else None,
            sha256,
            error,
        ],
    )
    if issues.height:
        con.register("_iss", issues.with_columns(pl.lit(run_id).alias("run_id")))
        run(
            con,
            'INSERT INTO data_quality_issues SELECT run_id, entity_id, date, "check", severity, detail FROM _iss'
        )
        con.unregister("_iss")



# ---------------------------------------------------------------- macro (Spec 03 §5.3)
def upsert_macro_series(con: duckdb.DuckDBPyConnection, registry: pl.DataFrame) -> None:
    """Seed ``macro_series`` from the registry (insert or overwrite every column)."""
    cols = list(registry.columns)
    con.register("_ms", registry)
    sets = ", ".join(f"{c} = excluded.{c}" for c in cols if c != "series_id")
    run(
        con,
        f"INSERT INTO macro_series ({', '.join(cols)}) SELECT {', '.join(cols)} FROM _ms "
        f"ON CONFLICT (series_id) DO UPDATE SET {sets}",
    )
    con.unregister("_ms")


def upsert_macro_vintages(
    con: duckdb.DuckDBPyConnection,
    series_id: str,
    rows: pl.DataFrame,
    *,
    run_id: str,
    ingested_at: dt.datetime,
) -> tuple[int, pl.DataFrame, pl.DataFrame, pl.DataFrame]:
    """Upsert the real vintage rows of one series (Spec 03 §5.3).

    Synthetic (``is_lag_assumed``) rows are not touched here; see
    :func:`replace_synthetic_rows`.

    Returns
    -------
    (rows_written, closed, rewritten, missing_upstream)
        ``closed``: same key, ``realtime_end`` changed (expected);
        ``rewritten``: same key, ``value`` changed (``old``, ``new``);
        ``missing_upstream``: real rows in the DB absent from ``rows`` (kept).
    """
    con.register("_mb", rows)
    base = """
        FROM _mb b JOIN macro_observations m USING (series_id, ref_date, realtime_start)
        WHERE NOT m.is_lag_assumed
    """
    closed = query(
        con,
        f"SELECT b.series_id, b.ref_date, b.realtime_start, m.realtime_end AS old_end, b.realtime_end AS new_end "
        f"{base} AND m.realtime_end <> b.realtime_end AND m.value IS NOT DISTINCT FROM b.value "
        f"ORDER BY b.ref_date, b.realtime_start",
    )
    rewritten = query(
        con,
        f"SELECT b.series_id, b.ref_date, b.realtime_start, m.value AS old, b.value AS new "
        f"{base} AND m.value IS DISTINCT FROM b.value ORDER BY b.ref_date, b.realtime_start",
    )
    missing = query(
        con,
        """
        SELECT m.series_id, m.ref_date, m.realtime_start, m.value
        FROM macro_observations m ANTI JOIN _mb b USING (series_id, ref_date, realtime_start)
        WHERE m.series_id = ? AND NOT m.is_lag_assumed
        ORDER BY m.ref_date, m.realtime_start
        """,
        [series_id],
    )
    written = run(
        con,
        """
        INSERT INTO macro_observations
        SELECT b.series_id, b.ref_date, b.value, b.realtime_start, b.realtime_end, false, ?, ?
        FROM _mb b LEFT JOIN macro_observations m USING (series_id, ref_date, realtime_start)
        WHERE m.series_id IS NULL
           OR m.value IS DISTINCT FROM b.value
           OR m.realtime_end <> b.realtime_end
           OR m.is_lag_assumed
        ON CONFLICT (series_id, ref_date, realtime_start) DO UPDATE SET
            value = excluded.value, realtime_end = excluded.realtime_end,
            is_lag_assumed = false, run_id = excluded.run_id, ingested_at = excluded.ingested_at
        """,
        [run_id, ingested_at],
    )
    con.unregister("_mb")
    return int(written[0][0]) if written else 0, closed, rewritten, missing


def real_macro_rows(con: duckdb.DuckDBPyConnection, series_id: str) -> pl.DataFrame:
    return query(
        con,
        """
        SELECT series_id, ref_date, value, realtime_start, realtime_end
        FROM macro_observations WHERE series_id = ? AND NOT is_lag_assumed
        """,
        [series_id],
    )


def replace_synthetic_rows(
    con: duckdb.DuckDBPyConnection,
    series_id: str,
    synthetic: pl.DataFrame,
    *,
    run_id: str,
    ingested_at: dt.datetime,
) -> int:
    """Make the series' backfilled rows equal to ``synthetic`` (Spec 03 §3.3).

    Rows that are unchanged keep their ``run_id`` / ``ingested_at`` so that a
    re-run is idempotent; stale ones are deleted and new ones inserted.

    Returns
    -------
    Number of synthetic rows inserted.
    """
    con.register("_syn", synthetic.select("series_id", "ref_date", "value", "realtime_start", "realtime_end"))
    run(
        con,
        """
        DELETE FROM macro_observations m
        WHERE m.series_id = ? AND m.is_lag_assumed AND NOT EXISTS (
            SELECT 1 FROM _syn s
            WHERE s.series_id = m.series_id AND s.ref_date = m.ref_date
              AND s.realtime_start = m.realtime_start AND s.realtime_end = m.realtime_end
              AND s.value IS NOT DISTINCT FROM m.value)
        """,
        [series_id],
    )
    inserted = run(
        con,
        """
        INSERT INTO macro_observations
        SELECT s.series_id, s.ref_date, s.value, s.realtime_start, s.realtime_end, true, ?, ?
        FROM _syn s ANTI JOIN macro_observations m USING (series_id, ref_date, realtime_start)
        """,
        [run_id, ingested_at],
    )
    con.unregister("_syn")
    return int(inserted[0][0]) if inserted else 0


def macro_rows(
    con: duckdb.DuckDBPyConnection, series_ids: list[str], *, max_realtime_start: dt.date
) -> pl.DataFrame:
    """Vintage rows (real and synthetic) with ``realtime_start <= max_realtime_start``."""
    return query(
        con,
        """
        SELECT series_id, ref_date, value, realtime_start, realtime_end, is_lag_assumed
        FROM macro_observations
        WHERE list_contains(?, series_id) AND realtime_start <= ?
        """,
        [series_ids, max_realtime_start],
    )


def latest_macro_vintage(con: duckdb.DuckDBPyConnection, series_ids: list[str]) -> pl.DataFrame:
    """Open (current) vintage rows: ``realtime_end = 9999-12-31``."""
    return query(
        con,
        """
        SELECT series_id, ref_date, value FROM macro_observations
        WHERE list_contains(?, series_id) AND realtime_end = DATE '9999-12-31'
        """,
        [series_ids],
    )


def has_table(con: duckdb.DuckDBPyConnection, name: str) -> bool:
    return bool(run(con, "SELECT count(*) FROM information_schema.tables WHERE table_name = ?", [name])[0][0])
