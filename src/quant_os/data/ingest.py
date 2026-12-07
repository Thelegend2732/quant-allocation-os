"""Price ingestion pipeline (Spec 01 §5).

fetch -> raw snapshot + manifest -> validate -> upsert -> rebuild returns_daily -> log
"""

from __future__ import annotations

import datetime as dt
import os
import time
import uuid
from collections.abc import Sequence
from typing import Final

import polars as pl

from quant_os.core.errors import ConfigurationError, DataQualityError, IngestionError
from quant_os.data.calendar import CALENDAR_START, nyse_sessions, shift_sessions
from quant_os.data.models import IngestionReport, RunStatus
from quant_os.data.providers import PriceProvider, TiingoProvider
from quant_os.data.quality import ISSUE_SCHEMA, validate_price_batch
from quant_os.data.raw_store import write_raw_snapshot
from quant_os.data.registry import load_asset_registry
from quant_os.data.settings import Settings
from quant_os.data import store

HISTORY_START: Final[dt.date] = dt.date(2005, 1, 3)
INCREMENTAL_OVERLAP_SESSIONS: Final[int] = 5
DATASET: Final[str] = "prices_daily"


def uuid7() -> str:
    """RFC 9562 UUIDv7: 48-bit Unix ms timestamp + random bits (time-sortable)."""
    ms = time.time_ns() // 1_000_000
    rand = int.from_bytes(os.urandom(10), "big")
    value = (
        (ms & ((1 << 48) - 1)) << 80
        | 0x7 << 76
        | ((rand >> 62) & 0xFFF) << 64
        | 0b10 << 62
        | (rand & ((1 << 62) - 1))
    )
    return str(uuid.UUID(int=value))


def _utcnow() -> dt.datetime:
    return dt.datetime.now(dt.UTC).replace(tzinfo=None)


def _default_provider(settings: Settings) -> PriceProvider:
    if settings.tiingo_api_key is None:
        raise ConfigurationError("TIINGO_API_KEY is not set; copy .env.example to .env and fill it in")
    return TiingoProvider(settings.tiingo_api_key.get_secret_value())


def _revision_issues(revisions: pl.DataFrame) -> pl.DataFrame:
    if revisions.height == 0:
        return pl.DataFrame(schema=ISSUE_SCHEMA)
    return revisions.select(
        pl.col("asset_id").alias("entity_id"),
        "date",
        pl.lit("vendor_revision").alias("check"),
        pl.lit("warn").alias("severity"),
        pl.format("{}: {} -> {}", "field", "old", "new").alias("detail"),
    ).cast(ISSUE_SCHEMA)  # type: ignore[arg-type]


def ingest_prices(
    tickers: Sequence[str],
    start: dt.date | None = None,
    end: dt.date | None = None,
    provider: PriceProvider | None = None,
    *,
    settings: Settings | None = None,
) -> IngestionReport:
    """Ingest daily prices for ``tickers`` into the raw and processed layers.

    Parameters
    ----------
    tickers : sequence of str
        Must exist in the asset registry (``data/registry/assets.toml``).
    start : date, optional
        First date requested. ``None`` = incremental: from the asset's last stored
        date minus 5 sessions (to catch vendor corrections), or ``HISTORY_START``
        (2005-01-03) if the asset has no data yet.
    end : date, optional
        Last date requested (default: today).
    provider : PriceProvider, optional
        Default: ``TiingoProvider`` with ``TIINGO_API_KEY`` from the environment.
    settings : Settings, optional
        Paths and keys; default reads the environment / ``.env``.

    Returns
    -------
    IngestionReport

    Raises
    ------
    IngestionError
        If the run failed (provider error, fatal data-quality check, DB error).
        The failure is logged in ``ingestion_log`` and the processed tables are
        left exactly as before the run.
    """
    settings = settings or Settings()
    tickers = tuple(dict.fromkeys(t.strip().upper() for t in tickers))
    if not tickers:
        raise ValueError("tickers must not be empty")
    registry = load_asset_registry()
    unknown = sorted(set(tickers) - set(registry["asset_id"]))
    if unknown:
        raise ValueError(f"tickers not in asset registry: {unknown}")
    today = dt.date.today()
    end = end or today
    if start is not None and start > end:
        raise ValueError(f"start {start} is after end {end}")
    provider = provider or _default_provider(settings)

    run_id = uuid7()
    started_at = _utcnow()
    sessions = nyse_sessions(CALENDAR_START, max(end, today))
    con = store.connect(settings.db_path)
    try:
        if start is None:
            last = store.last_dates(con, provider.source)
            starts = {
                t: shift_sessions(sessions, last[t], INCREMENTAL_OVERLAP_SESSIONS) if t in last else HISTORY_START
                for t in tickers
            }
        else:
            starts = dict.fromkeys(tickers, start)
        params = {"tickers": list(tickers), "starts": starts, "end": end, "incremental": start is None}

        status: RunStatus = "failed"
        error: str | None = None
        failure: Exception | None = None
        raw_path = sha = None
        rows_raw = rows_loaded = 0
        issues = pl.DataFrame(schema=ISSUE_SCHEMA)
        try:
            # Loop over a handful of tickers (non-temporal): one HTTP request each.
            raws = [provider.fetch(t, starts[t], end) for t in tickers]
            raw = pl.concat(raws, how="vertical")
            rows_raw = raw.height
            raw_path, sha = write_raw_snapshot(
                raw,
                raw_dir=settings.raw_dir,
                source=provider.source,
                dataset=DATASET,
                run_id=run_id,
                requests=[provider.describe_request(t, starts[t], end) for t in tickers],
            )
            result = validate_price_batch(provider.to_canonical(raw), sessions)
            issues = result.issues
            if result.fatal:
                checks = sorted(set(issues.filter(pl.col("severity") == "error")["check"]))
                raise DataQualityError(f"fatal data-quality checks failed: {checks}")

            con.begin()
            try:
                store.refresh_calendar(con, sessions)
                store.upsert_assets(con, registry)
                rows_loaded, revisions = store.upsert_observations(
                    con, store.to_long(result.clean, provider.source), run_id=run_id, ingested_at=started_at
                )
                store.rebuild_returns_daily(con, provider.source)
                con.commit()
            except Exception:
                con.rollback()
                rows_loaded = 0
                raise
            issues = pl.concat([issues, _revision_issues(revisions)])
            status = "partial" if result.rows_dropped else "success"
        except Exception as exc:  # every failure is logged, then re-raised as IngestionError
            failure = exc
            error = f"{type(exc).__name__}: {exc}"

        store.write_run_log(
            con,
            run_id=run_id,
            source=provider.source,
            dataset=DATASET,
            params=params,
            started_at=started_at,
            finished_at=_utcnow(),
            rows_raw=rows_raw,
            rows_loaded=rows_loaded,
            status=status,
            raw_path=raw_path,
            sha256=sha,
            error=error,
            issues=issues,
        )
        counts = issues.group_by("severity").len()
        report = IngestionReport(
            run_id=run_id,
            source=provider.source,
            dataset=DATASET,
            status=status,
            tickers=tickers,
            start=start,
            end=end,
            rows_raw=rows_raw,
            rows_loaded=rows_loaded,
            issues=dict(zip(counts["severity"], counts["len"], strict=True)),
            raw_path=raw_path,
            error=error,
            params={k: v for k, v in params.items() if k != "starts"},
        )
        if failure is not None:
            raise IngestionError(error or "ingestion failed", report) from failure
        return report
    finally:
        con.close()
