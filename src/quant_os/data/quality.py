"""Pre-load validation of a canonical price batch (Spec 01 §6).

``validate_price_batch`` never mutates values: it drops invalid rows and returns
every finding as a row of ``ISSUE_SCHEMA``. All checks are vectorized.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Final

import numpy as np
import polars as pl

EXTREME_RETURN: Final[float] = 0.25
STALE_MAX_SESSIONS: Final[int] = 5
SPLIT_RATIO_TOL: Final[float] = 1e-5  # relative (Spec 01 R8)
SPLIT_MAX_DENOMINATOR: Final[int] = 10
OHLC_REL_TOL: Final[float] = 1e-9
ADJ_CLOSE_RET_TOL: Final[float] = 1e-6
ADJ_CLOSE_MIN_MATCH: Final[float] = 0.995

ISSUE_SCHEMA: dict[str, pl.DataType] = {
    "entity_id": pl.String(),
    "date": pl.Date(),
    "check": pl.String(),
    "severity": pl.String(),
    "detail": pl.String(),
}


@dataclass(frozen=True)
class ValidationResult:
    clean: pl.DataFrame
    issues: pl.DataFrame
    fatal: bool
    rows_dropped: int


def _issues(df: pl.DataFrame, check: str, severity: str, detail: pl.Expr) -> pl.DataFrame:
    if df.height == 0:
        return pl.DataFrame(schema=ISSUE_SCHEMA)
    return df.select(
        pl.col("asset_id").alias("entity_id"),
        pl.col("date"),
        pl.lit(check).alias("check"),
        pl.lit(severity).alias("severity"),
        detail.alias("detail"),
    ).cast(ISSUE_SCHEMA)  # type: ignore[arg-type]


def _clean_split_ratio(s: pl.Series) -> np.ndarray:
    """True where ``s*q`` or ``q/s`` is within a relative ``SPLIT_RATIO_TOL`` of an
    integer for some q in 1..10 (e.g. 2, 1.5, 1/3, and vendor-rounded 3.000003)."""
    v = s.to_numpy().astype(np.float64)[:, None]
    q = np.arange(1, SPLIT_MAX_DENOMINATOR + 1, dtype=np.float64)[None, :]
    with np.errstate(divide="ignore", invalid="ignore"):
        up, down = v * q, q / v
        ok = np.abs(up - np.round(up)) <= SPLIT_RATIO_TOL * np.abs(up)
        ok |= np.abs(down - np.round(down)) <= SPLIT_RATIO_TOL * np.abs(down)
    return ok.any(axis=1) & (v[:, 0] > 0)


def validate_price_batch(batch: pl.DataFrame, sessions: pl.Series) -> ValidationResult:
    """Run every Spec 01 §6 check on a canonical batch.

    Parameters
    ----------
    batch : polars.DataFrame
        Canonical rows (``providers.CANONICAL_SCHEMA``), possibly several assets.
    sessions : polars.Series
        NYSE sessions (Date) covering the batch.

    Returns
    -------
    ValidationResult
        ``clean`` rows to load, ``issues`` found, ``fatal`` if the run must abort.
    """
    found: list[pl.DataFrame] = []
    fatal = False
    df = batch.sort("asset_id", "date")

    # 1. Duplicate keys -> fail run.
    dup = df.filter(pl.len().over("asset_id", "date") > 1).unique(["asset_id", "date"])
    if dup.height:
        fatal = True
        found.append(_issues(dup, "duplicate_key", "error", pl.lit("duplicate (date, asset_id)")))

    # 2. Rows on non-sessions -> drop (warn).
    is_session = pl.col("date").is_in(sessions.implode())
    off = df.filter(~is_session)
    found.append(_issues(off, "non_session_date", "warn", pl.lit("row on a non-NYSE session")))
    df = df.filter(is_session)

    # 3. Invalid OHLC -> drop (error).
    tol = OHLC_REL_TOL * pl.col("close").abs()
    bad = (
        pl.col("close").is_null()
        | pl.col("close").is_nan()
        | (pl.col("close") <= 0)
        | (pl.col("high") < pl.col("low")).fill_null(False)
        | (pl.col("close") > pl.col("high") + tol).fill_null(False)
        | (pl.col("close") < pl.col("low") - tol).fill_null(False)
    )
    invalid = df.filter(bad)
    found.append(
        _issues(
            invalid,
            "invalid_ohlc",
            "error",
            pl.format("o={} h={} l={} c={}", "open", "high", "low", "close"),
        )
    )
    df = df.filter(~bad)
    rows_dropped = batch.height - df.height

    # 4. Non-clean split ratios (warn, keep).
    splits = df.filter(pl.col("split_factor").is_not_null() & (pl.col("split_factor") != 1.0))
    if splits.height:
        odd = splits.filter(~pl.Series(_clean_split_ratio(splits["split_factor"])))
        found.append(
            _issues(odd, "odd_split_ratio", "warn", pl.format("split_factor={}", "split_factor"))
        )

    # 5. Missing sessions inside each asset's live range in this batch (warn).
    span = df.group_by("asset_id").agg(pl.col("date").min().alias("lo"), pl.col("date").max().alias("hi"))
    expected = (
        span.join(sessions.alias("date").to_frame(), how="cross")
        .filter(pl.col("date").is_between(pl.col("lo"), pl.col("hi")))
        .select("asset_id", "date")
    )
    missing = expected.join(df.select("asset_id", "date"), on=["asset_id", "date"], how="anti")
    found.append(_issues(missing, "missing_session", "warn", pl.lit("no vendor row on NYSE session")))

    # Consecutive-row quantities within the batch.
    prev_close = pl.col("close").shift(1).over("asset_id")
    div = pl.col("dividend").fill_null(0.0)
    split = pl.col("split_factor").fill_null(1.0)
    df_r = df.with_columns(
        ((pl.col("close") * split + div) / prev_close - 1.0).alias("_ret"),
        (pl.col("vendor_adj_close") / pl.col("vendor_adj_close").shift(1).over("asset_id") - 1.0).alias(
            "_ret_adj"
        ),
    )

    # 6. Extreme one-day moves (warn, keep).
    ext = df_r.filter(pl.col("_ret").abs() > EXTREME_RETURN)
    found.append(_issues(ext, "extreme_return", "warn", pl.format("R={}", "_ret")))

    # 7. Stale price: same close with zero volume for > STALE_MAX_SESSIONS rows (warn).
    stale_key = pl.struct(pl.col("close"), (pl.col("volume") == 0).fill_null(False).alias("z"))
    runs = df.with_columns(stale_key.rle_id().over("asset_id").alias("_run")).with_columns(
        pl.len().over("asset_id", "_run").alias("_len"),
        (pl.col("volume") == 0).fill_null(False).alias("_zero"),
    )
    stale = (
        runs.filter(pl.col("_zero") & (pl.col("_len") > STALE_MAX_SESSIONS))
        .group_by("asset_id", "_run")
        .agg(pl.col("date").min(), pl.col("_len").first())
    )
    found.append(_issues(stale, "stale_price", "warn", pl.format("{} sessions unchanged, zero volume", "_len")))

    # 8. Vendor adjClose cross-check against our economic return (Spec 01 §3.1, R7).
    xc = df_r.filter(pl.col("_ret_adj").is_not_null() & pl.col("_ret").is_not_null())
    if xc.height:
        mism = xc.filter((pl.col("_ret_adj") - pl.col("_ret")).abs() > ADJ_CLOSE_RET_TOL)
        found.append(
            _issues(mism, "adj_close_mismatch", "warn", pl.format("adj={} ours={}", "_ret_adj", "_ret"))
        )
        per_asset = xc.group_by("asset_id").agg(
            ((pl.col("_ret_adj") - pl.col("_ret")).abs() <= ADJ_CLOSE_RET_TOL).mean().alias("match")
        )
        low = per_asset.filter(pl.col("match") < ADJ_CLOSE_MIN_MATCH)
        if low.height:
            fatal = True
            found.append(
                low.select(
                    pl.col("asset_id").alias("entity_id"),
                    pl.lit(None, dtype=pl.Date).alias("date"),
                    pl.lit("adj_close_match_rate").alias("check"),
                    pl.lit("error").alias("severity"),
                    pl.format("match rate {} < {}", "match", pl.lit(ADJ_CLOSE_MIN_MATCH)).alias("detail"),
                ).cast(ISSUE_SCHEMA)  # type: ignore[arg-type]
            )

    issues = pl.concat(found) if found else pl.DataFrame(schema=ISSUE_SCHEMA)
    return ValidationResult(clean=df, issues=issues, fatal=fatal, rows_dropped=rows_dropped)
