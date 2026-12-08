"""FRED / ALFRED macro ingestion (Spec 03 §5).

Per series: metadata check → fetch every vintage → raw snapshot + manifest →
parse & scale → validate → (one transaction) upsert real rows + rebuild the
backfilled rows → issues. A failing series rolls back only itself; the run is
``partial`` if some series failed and ``failed`` (raising) if all did.
"""

from __future__ import annotations

import datetime as dt
from collections.abc import Sequence
from typing import Any, Final

import duckdb
import polars as pl

from quant_os.core.errors import ConfigurationError, DataQualityError, IngestionError, ProviderError
from quant_os.core.macro_pit import backfill_rows, classify_first_vintages
from quant_os.data import store
from quant_os.data.calendar import CALENDAR_START, nyse_sessions
from quant_os.data.fred import FredProvider, MacroProvider
from quant_os.data.ingest import _utcnow, uuid7
from quant_os.data.macro_quality import (
    backfill_issue,
    late_release_issues,
    parse_vintages,
    spread_crosscheck,
    validate_vintages,
)
from quant_os.data.models import IngestionReport, RunStatus
from quant_os.data.quality import ISSUE_SCHEMA
from quant_os.data.raw_store import write_raw_snapshot
from quant_os.data.registry import load_fred_registry
from quant_os.data.settings import Settings

DATASET: Final[str] = "macro_vintages"
CROSSCHECK_SERIES: Final[frozenset[str]] = frozenset({"T10Y2Y", "DGS10", "DGS2"})


def _default_provider(settings: Settings) -> MacroProvider:
    if settings.fred_api_key is None:
        raise ConfigurationError("FRED_API_KEY is not set; copy .env.example to .env and fill it in")
    return FredProvider(settings.fred_api_key.get_secret_value())


def _frame_issues(frame: pl.DataFrame, check: str, severity: str, detail: pl.Expr) -> pl.DataFrame:
    if frame.height == 0:
        return pl.DataFrame(schema=ISSUE_SCHEMA)
    return frame.select(
        pl.col("series_id").alias("entity_id"),
        pl.col("ref_date").alias("date"),
        pl.lit(check).alias("check"),
        pl.lit(severity).alias("severity"),
        detail.alias("detail"),
    ).cast(ISSUE_SCHEMA)  # type: ignore[arg-type]


def _single_issue(series_id: str, check: str, detail: str) -> pl.DataFrame:
    return pl.DataFrame(
        {"entity_id": [series_id], "date": [None], "check": [check], "severity": ["error"], "detail": [detail]},
        schema=ISSUE_SCHEMA,
    )


def _check_metadata(spec: dict[str, Any], meta: dict[str, Any]) -> str | None:
    freq = str(meta.get("frequency_short", "")).strip()
    units = str(meta.get("units", "")).strip()
    problems = []
    if freq != spec["frequency"]:
        problems.append(f"frequency {freq!r} != registry {spec['frequency']!r}")
    if units != spec["units_raw"]:
        problems.append(f"units {units!r} != registry {spec['units_raw']!r}")
    return "; ".join(problems) or None


def _ingest_series(
    con: duckdb.DuckDBPyConnection,
    provider: MacroProvider,
    spec: dict[str, Any],
    registry: pl.DataFrame,
    sessions: pl.Series,
    *,
    settings: Settings,
    run_id: str,
    started_at: dt.datetime,
) -> tuple[dict[str, Any], pl.DataFrame]:
    """Ingest one series. Returns (per-series summary, issues). Raises on failure."""
    sid = spec["series_id"]
    summary: dict[str, Any] = {"rows_raw": 0, "rows_loaded": 0, "raw_path": None, "sha256": None}
    meta = provider.fetch_metadata(sid)
    mismatch = _check_metadata(spec, meta)
    if mismatch:
        raise _SeriesFailure(_single_issue(sid, "metadata_mismatch", mismatch), f"{sid}: {mismatch}")

    fetched = provider.fetch_vintages(sid, spec["history_start"])
    summary["rows_raw"] = fetched.raw.height
    summary["windowed"] = fetched.windowed
    path, sha = write_raw_snapshot(
        fetched.raw,
        raw_dir=settings.raw_dir,
        source=provider.source,
        dataset=sid,
        run_id=run_id,
        requests=fetched.requests,
    )
    summary["raw_path"], summary["sha256"] = str(path), sha

    rows, parse_issues = parse_vintages(fetched.raw, float(spec["scale"]), windowed=fetched.windowed)
    result = validate_vintages(rows, spec, sessions)
    issues = pl.concat([parse_issues, result.issues])
    if parse_issues.height or result.fatal:
        checks = sorted(set(issues.filter(pl.col("severity") == "error")["check"]))
        raise _SeriesFailure(issues, f"{sid}: fatal data-quality checks failed: {checks}")

    con.begin()
    try:
        written, closed, rewritten, missing = store.upsert_macro_vintages(
            con, sid, rows, run_id=run_id, ingested_at=started_at
        )
        real = store.real_macro_rows(con, sid)
        first = classify_first_vintages(real, registry)
        synthetic = backfill_rows(real, registry)
        store.replace_synthetic_rows(con, sid, synthetic, run_id=run_id, ingested_at=started_at)
        con.commit()
    except Exception:
        con.rollback()
        raise
    summary["rows_loaded"] = written
    summary["backfilled"] = synthetic.height
    summary["late_releases"] = int((first["status"] == "late_release").sum())
    issues = pl.concat(
        [
            issues,
            _frame_issues(closed, "vintage_closed", "info", pl.format("realtime_end {} -> {}", "old_end", "new_end")),
            _frame_issues(
                rewritten,
                "vendor_history_rewrite",
                "warn",
                pl.format("vintage {}: {} -> {}", "realtime_start", "old", "new"),
            ),
            _frame_issues(
                missing, "vintage_missing_upstream", "warn", pl.format("vintage {} kept", "realtime_start")
            ),
            backfill_issue(sid, synthetic),
            late_release_issues(first),
        ]
    )
    return summary, issues


class _SeriesFailure(Exception):
    def __init__(self, issues: pl.DataFrame, message: str) -> None:
        super().__init__(message)
        self.issues = issues


def ingest_fred(
    series_ids: Sequence[str] | None = None,
    *,
    provider: MacroProvider | None = None,
    settings: Settings | None = None,
) -> IngestionReport:
    """Ingest every vintage of FRED series into the raw and processed layers (Spec 03 §5).

    Parameters
    ----------
    series_ids : sequence of str, optional
        Series to ingest; ``None`` = every series in ``fred_series.toml``.
    provider : MacroProvider, optional
        Default: :class:`FredProvider` with ``FRED_API_KEY`` from the environment.
    settings : Settings, optional

    Returns
    -------
    IngestionReport
        ``status`` is ``success`` or ``partial`` (some series failed; see
        ``error`` and ``params["series"]``).

    Raises
    ------
    IngestionError
        Every requested series failed. Processed tables are unchanged.
    """
    settings = settings or Settings()
    registry = load_fred_registry()
    known = list(registry["series_id"])
    ids = tuple(dict.fromkeys(s.strip().upper() for s in series_ids)) if series_ids is not None else tuple(known)
    if not ids:
        raise ValueError("series_ids must not be empty")
    unknown = sorted(set(ids) - set(known))
    if unknown:
        raise ValueError(f"series not in FRED registry: {unknown}")
    provider = provider or _default_provider(settings)

    run_id = uuid7()
    started_at = _utcnow()
    today = dt.date.today()
    sessions = nyse_sessions(CALENDAR_START, today)
    specs = {row["series_id"]: row for row in registry.to_dicts()}
    con = store.connect(settings.db_path)
    try:
        store.refresh_calendar(con, sessions)
        store.upsert_macro_series(con, registry)
        all_issues: list[pl.DataFrame] = []
        per_series: dict[str, dict[str, Any]] = {}
        failures: dict[str, str] = {}
        # Loop over the handful of registry series (non-temporal): one download each.
        for sid in ids:
            try:
                summary, issues = _ingest_series(
                    con, provider, specs[sid], registry, sessions,
                    settings=settings, run_id=run_id, started_at=started_at,
                )
            except _SeriesFailure as exc:
                failures[sid] = str(exc)
                all_issues.append(exc.issues)
                per_series[sid] = {"status": "failed"}
                continue
            except (ProviderError, DataQualityError, duckdb.Error, OSError) as exc:
                failures[sid] = f"{sid}: {type(exc).__name__}: {exc}"
                per_series[sid] = {"status": "failed"}
                continue
            per_series[sid] = {"status": "success", **summary}
            all_issues.append(issues)

        if CROSSCHECK_SERIES & (set(ids) - set(failures)):
            all_issues.append(spread_crosscheck(store.latest_macro_vintage(con, sorted(CROSSCHECK_SERIES))))

        issues = pl.concat(all_issues, how="vertical") if all_issues else pl.DataFrame(schema=ISSUE_SCHEMA)
        ok = [s for s in ids if s not in failures]
        status: RunStatus = "success" if not failures else ("partial" if ok else "failed")
        error = "; ".join(failures.values()) or None
        rows_raw = sum(int(per_series[s].get("rows_raw", 0)) for s in ok)
        rows_loaded = sum(int(per_series[s].get("rows_loaded", 0)) for s in ok)
        params = {"series": per_series}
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
            raw_path=settings.raw_dir / provider.source,
            sha256=None,
            error=error,
            issues=issues,
        )
        counts = issues.group_by("severity").len()
        report = IngestionReport(
            run_id=run_id,
            source=provider.source,
            dataset=DATASET,
            status=status,
            tickers=ids,
            start=None,
            end=today,
            rows_raw=rows_raw,
            rows_loaded=rows_loaded,
            issues=dict(zip(counts["severity"], counts["len"], strict=True)),
            raw_path=settings.raw_dir / provider.source,
            error=error,
            params=params,
        )
        if status == "failed":
            raise IngestionError(error or "FRED ingestion failed", report)
        return report
    finally:
        con.close()
