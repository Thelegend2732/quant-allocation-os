"""Return transforms and total-return construction (Spec 00 §3, Spec 01 §3.1).

All functions are pure and vectorized: no Python loops over observations.
"""

from __future__ import annotations

import numpy as np
import numpy.typing as npt
import polars as pl

from quant_os.core.constants import MAX_FFILL_DAYS, TRADING_DAYS

FloatArray = npt.NDArray[np.float64]

RETURNS_SCHEMA: dict[str, pl.DataType] = {
    "date": pl.Date(),
    "asset_id": pl.String(),
    "simple_return": pl.Float64(),
    "log_return": pl.Float64(),
    "tr_index": pl.Float64(),
    "is_ffilled": pl.Boolean(),
}


def simple_to_log(simple: npt.ArrayLike) -> FloatArray:
    """Convert simple returns to log returns: ``r = ln(1 + R)``.

    Parameters
    ----------
    simple : array_like
        Simple returns in decimals. NaN is propagated.

    Returns
    -------
    numpy.ndarray of float64

    Raises
    ------
    ValueError
        If any non-NaN return is ``<= -1`` (log undefined: total loss or worse).
    """
    arr = np.asarray(simple, dtype=np.float64)
    if np.any(arr[~np.isnan(arr)] <= -1.0):
        raise ValueError("simple returns must be > -1 to convert to log returns")
    return np.log1p(arr)


def log_to_simple(log: npt.ArrayLike) -> FloatArray:
    """Convert log returns to simple returns: ``R = exp(r) - 1``. NaN is propagated."""
    return np.expm1(np.asarray(log, dtype=np.float64))


def annual_to_daily_rate(annual: npt.ArrayLike) -> FloatArray:
    """Daily simple rate from an annual rate in decimals (Spec 00 §3, risk-free).

    ``r_daily = (1 + y)^(1/252) − 1``. NaN is propagated.

    Note: applied to ``DTB3`` as published (discount basis), per Spec 03 Q6.

    Raises
    ------
    ValueError
        If any non-NaN rate is ``<= -1``.
    """
    arr = np.asarray(annual, dtype=np.float64)
    if np.any(arr[~np.isnan(arr)] <= -1.0):
        raise ValueError("annual rates must be > -1")
    return np.expm1(np.log1p(arr) / TRADING_DAYS)


def total_return_frame(
    observations: pl.DataFrame,
    sessions: pl.Series,
    *,
    max_ffill: int = MAX_FFILL_DAYS,
    base: float = 100.0,
) -> pl.DataFrame:
    """Build daily total returns on the master calendar (Spec 01 §3.1, §4.3).

    ``R_t = (C_t * s_t + D_t) / C_{t-1} - 1``, ``r_t = ln(1 + R_t)``,
    ``TR_t = base * exp(sum_{u<=t} r_u)``.

    Missing-data policy (Spec 00 §4.2): an *interior* gap of at most
    ``max_ffill`` sessions is forward-filled (price carried, dividend 0, split 1,
    so the return is 0 on filled days); longer gaps stay null in full. Leading
    and trailing nulls are never filled. The return on the first print after an
    unfilled gap is null, so the TR index omits the move across that gap (such
    gaps are reported by the data-quality layer).

    Parameters
    ----------
    observations : polars.DataFrame
        Columns ``date`` (Date), ``asset_id`` (String), ``close`` (> 0),
        ``dividend`` (cash per share on ex-date, null = 0) and
        ``split_factor`` (new shares per old on ex-date, null = 1).
    sessions : polars.Series
        Master-calendar sessions (Date). Rows of ``observations`` on dates not in
        ``sessions`` are ignored.
    max_ffill : int
        Longest interior gap (in sessions) that is forward-filled.
    base : float
        Value of the TR index on each asset's first observation.

    Returns
    -------
    polars.DataFrame
        One row per (session, asset) between the first and last observed date,
        with columns of ``RETURNS_SCHEMA``, sorted by ``asset_id, date``.
    """
    if observations.height == 0:
        return pl.DataFrame(schema=RETURNS_SCHEMA)

    lo, hi = observations["date"].min(), observations["date"].max()
    cal = (
        sessions.alias("date")
        .to_frame()
        .filter(pl.col("date").is_between(lo, hi))
        .unique()
    )
    assets = observations.select("asset_id").unique()
    grid = cal.join(assets, how="cross")
    obs = observations.select(
        "date",
        "asset_id",
        pl.col("close").cast(pl.Float64),
        pl.col("dividend").cast(pl.Float64),
        pl.col("split_factor").cast(pl.Float64),
    )
    df = grid.join(obs, on=["date", "asset_id"], how="left").sort("asset_id", "date")

    valid = pl.col("close").is_not_null()
    df = df.with_columns(
        valid.rle_id().over("asset_id").alias("_run"),
        (valid.cast(pl.Int64).cum_sum().over("asset_id") > 0).alias("_seen_before"),
        (valid.cast(pl.Int64).cum_sum(reverse=True).over("asset_id") > 0).alias("_seen_after"),
    ).with_columns(pl.len().over("asset_id", "_run").alias("_run_len"))

    fill = (
        ~valid & pl.col("_seen_before") & pl.col("_seen_after") & (pl.col("_run_len") <= max_ffill)
    )
    df = df.with_columns(
        pl.when(valid)
        .then(pl.col("close"))
        .when(fill)
        .then(pl.col("close").forward_fill().over("asset_id"))
        .otherwise(None)
        .alias("_c"),
        pl.when(valid).then(pl.col("dividend").fill_null(0.0)).otherwise(0.0).alias("_d"),
        pl.when(valid).then(pl.col("split_factor").fill_null(1.0)).otherwise(1.0).alias("_s"),
        fill.alias("is_ffilled"),
    )
    simple = (pl.col("_c") * pl.col("_s") + pl.col("_d")) / pl.col("_c").shift(1).over(
        "asset_id"
    ) - 1.0
    df = df.with_columns(simple.alias("simple_return")).with_columns(
        pl.col("simple_return").log1p().alias("log_return")
    )
    df = df.with_columns(
        pl.when(pl.col("_c").is_not_null())
        .then(base * pl.col("log_return").fill_null(0.0).cum_sum().over("asset_id").exp())
        .otherwise(None)
        .alias("tr_index")
    )
    return df.select(list(RETURNS_SCHEMA)).cast(RETURNS_SCHEMA)  # type: ignore[arg-type]
