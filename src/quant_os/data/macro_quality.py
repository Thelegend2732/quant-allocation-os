"""Parsing and pre-load validation of FRED vintage rows (Spec 03 §5.2–§5.4).

Every check is vectorized and reports findings as rows of ``ISSUE_SCHEMA``
(``entity_id`` = series id, ``date`` = reference date). Values are never altered:
errors fail the whole series, warnings and infos are only logged.
"""

from __future__ import annotations

import datetime as dt
from dataclasses import dataclass
from typing import Final

import polars as pl

from quant_os.core.macro_pit import coalesce_intervals, period_end
from quant_os.data.quality import ISSUE_SCHEMA

MISSING_MARKER: Final[str] = "."
OPEN_END: Final[dt.date] = dt.date(9999, 12, 31)
SPREAD_CROSSCHECK_TOL: Final[float] = 1e-4  # decimals (= 1 bp), Spec 03 §5.4
WEEK_DAYS: Final[int] = 7

PARSED_SCHEMA: dict[str, pl.DataType] = {
    "series_id": pl.String(),
    "ref_date": pl.Date(),
    "value": pl.Float64(),
    "realtime_start": pl.Date(),
    "realtime_end": pl.Date(),
}


@dataclass(frozen=True)
class MacroValidation:
    rows: pl.DataFrame
    issues: pl.DataFrame
    fatal: bool


def _issues(df: pl.DataFrame, check: str, severity: str, detail: pl.Expr, date: str = "ref_date") -> pl.DataFrame:
    if df.height == 0:
        return pl.DataFrame(schema=ISSUE_SCHEMA)
    return df.select(
        pl.col("series_id").alias("entity_id"),
        pl.col(date).alias("date"),
        pl.lit(check).alias("check"),
        pl.lit(severity).alias("severity"),
        detail.alias("detail"),
    ).cast(ISSUE_SCHEMA)  # type: ignore[arg-type]


def parse_vintages(raw: pl.DataFrame, scale: float, *, windowed: bool) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Raw FRED strings → typed rows, scaled once (Spec 00 §3, Spec 03 §5.3).

    ``"."`` (and empty strings) become null, never 0. Any other non-numeric value
    is an ``error`` issue. Windowed downloads are re-joined with
    :func:`quant_os.core.macro_pit.coalesce_intervals`.

    Returns
    -------
    (rows with ``PARSED_SCHEMA``, issues)
    """
    stripped = pl.col("value").str.strip_chars()
    is_missing = stripped.is_null() | stripped.is_in([MISSING_MARKER, ""])
    number = stripped.cast(pl.Float64, strict=False)
    typed = raw.with_columns(
        pl.col("date").str.to_date("%Y-%m-%d").alias("ref_date"),
        pl.col("realtime_start").str.to_date("%Y-%m-%d"),
        pl.col("realtime_end").str.to_date("%Y-%m-%d"),
        pl.when(is_missing).then(None).otherwise(number * scale).alias("value_num"),
        (~is_missing & number.is_null()).alias("_bad"),
        pl.col("value").alias("value_raw"),
    )
    bad = _issues(
        typed.filter(pl.col("_bad")), "unparseable_value", "error", pl.format("value={}", "value_raw")
    ) if typed.height else pl.DataFrame(schema=ISSUE_SCHEMA)
    rows = typed.select(
        "series_id", "ref_date", pl.col("value_num").alias("value"), "realtime_start", "realtime_end"
    ).cast(PARSED_SCHEMA)  # type: ignore[arg-type]
    if windowed:
        rows = coalesce_intervals(rows)
    return rows, bad


def _missing_references(latest: pl.DataFrame, frequency: str, sessions: pl.Series) -> pl.DataFrame:
    """Reference periods without a value in the latest vintage (info)."""
    known = latest.filter(pl.col("value").is_not_null()).select("series_id", "ref_date").sort("ref_date")
    if known.height < 2:
        return pl.DataFrame(schema=ISSUE_SCHEMA)
    sid = known["series_id"][0]
    lo, hi = known["ref_date"].min(), known["ref_date"].max()
    if frequency == "D":
        expected = sessions.filter(sessions.is_between(lo, hi)).alias("ref_date").to_frame()
        gaps = expected.join(known, on="ref_date", how="anti").with_columns(pl.lit(sid).alias("series_id"))
        return _issues(gaps, "missing_reference", "info", pl.lit("no value on NYSE session in latest vintage"))
    step = {"W": pl.col("ref_date").diff().dt.total_days() > WEEK_DAYS}
    months = pl.col("ref_date").dt.year() * 12 + pl.col("ref_date").dt.month()
    step["M"] = months.diff() > 1
    step["Q"] = months.diff() > 3
    gaps = known.filter(step[frequency])
    return _issues(gaps, "missing_reference", "info", pl.lit("gap before this period in latest vintage"))


def validate_vintages(
    rows: pl.DataFrame,
    spec: dict[str, object],
    sessions: pl.Series,
) -> MacroValidation:
    """Run the Spec 03 §5.4 checks on the parsed rows of one series.

    Parameters
    ----------
    rows : DataFrame (``PARSED_SCHEMA``)
    spec : dict
        Registry row (``frequency``, ``bound_min``, ``bound_max``,
        ``max_plausible_lag_days``, …).
    sessions : Series[Date]
        NYSE calendar, for the daily missing-reference check.
    """
    found: list[pl.DataFrame] = []
    keys = ["series_id", "ref_date", "realtime_start"]

    dup = rows.filter(pl.struct(keys).is_duplicated()).unique(keys)
    found.append(_issues(dup, "duplicate_key", "error", pl.lit("duplicate (series_id, ref_date, realtime_start)")))

    inverted = rows.filter(pl.col("realtime_end") < pl.col("realtime_start"))
    found.append(
        _issues(inverted, "inverted_interval", "error", pl.format("[{}, {}]", "realtime_start", "realtime_end"))
    )

    by_obs = rows.sort("series_id", "ref_date", "realtime_start")
    overlap = by_obs.filter(
        pl.col("realtime_start") <= pl.col("realtime_end").shift(1).over("series_id", "ref_date")
    ).unique(keys)
    found.append(
        _issues(overlap, "overlapping_vintages", "error", pl.format("starts {} inside previous interval", "realtime_start"))
    )

    freq = str(spec["frequency"])
    if freq in ("W", "M", "Q"):
        pe = period_end(pl.col("ref_date"), pl.lit(freq))
        early = rows.filter(pl.col("realtime_start") < pe)
        found.append(
            _issues(early, "published_before_period_end", "error", pl.format("realtime_start={}", "realtime_start"))
        )

    lo, hi = float(spec["bound_min"]), float(spec["bound_max"])  # type: ignore[arg-type]
    oob = rows.filter(pl.col("value").is_not_null() & ~pl.col("value").is_between(lo, hi))
    found.append(
        _issues(oob, "out_of_bounds", "warn", pl.format("value={} vintage={} bounds=[{}, {}]", "value", "realtime_start", pl.lit(lo), pl.lit(hi)))
    )

    latest = rows.filter(pl.col("realtime_end") == OPEN_END)
    found.append(_missing_references(latest, freq, sessions))

    issues = pl.concat(found, how="vertical")
    return MacroValidation(rows=rows, issues=issues, fatal=bool((issues["severity"] == "error").any()))


def backfill_issue(series_id: str, synthetic: pl.DataFrame) -> pl.DataFrame:
    """One ``info`` issue summarizing the backfilled observations of a series (§3.3)."""
    if synthetic.height == 0:
        return pl.DataFrame(schema=ISSUE_SCHEMA)
    lo, hi = synthetic["ref_date"].min(), synthetic["ref_date"].max()
    return pl.DataFrame(
        {
            "entity_id": [series_id],
            "date": [hi],
            "check": ["backfilled_lag_assumed"],
            "severity": ["info"],
            "detail": [f"{synthetic.height} observations {lo}..{hi} use the assumed publication lag"],
        },
        schema=ISSUE_SCHEMA,
    )


def spread_crosscheck(latest: pl.DataFrame) -> pl.DataFrame:
    """``|T10Y2Y − (DGS10 − DGS2)| > 1e-4`` on the latest vintage (warn, Spec 03 §5.4).

    ``latest``: ``series_id, ref_date, value`` (scaled), any series; only dates
    where all three series have a value are compared.
    """
    need = ("T10Y2Y", "DGS10", "DGS2")
    wide = (
        latest.filter(pl.col("series_id").is_in(need) & pl.col("value").is_not_null())
        .pivot(on="series_id", index="ref_date", values="value")
    )
    if any(c not in wide.columns for c in need):
        return pl.DataFrame(schema=ISSUE_SCHEMA)
    diff = (pl.col("T10Y2Y") - (pl.col("DGS10") - pl.col("DGS2"))).alias("_d")
    bad = wide.drop_nulls(list(need)).with_columns(diff).filter(pl.col("_d").abs() > SPREAD_CROSSCHECK_TOL)
    return _issues(
        bad.with_columns(pl.lit("T10Y2Y").alias("series_id")),
        "spread_crosscheck",
        "warn",
        pl.format("T10Y2Y - (DGS10 - DGS2) = {}", "_d"),
    )


def late_release_issues(first: pl.DataFrame) -> pl.DataFrame:
    """One ``info`` issue per genuinely late release (Spec 03 Rev 2 R6).

    ``first``: output of :func:`quant_os.core.macro_pit.classify_first_vintages`.
    """
    late = first.filter(pl.col("status") == "late_release")
    return _issues(
        late,
        "late_release",
        "info",
        pl.format("first published {} ({} days after period end); ALFRED date kept", "first_rt", "lag_days"),
    )
