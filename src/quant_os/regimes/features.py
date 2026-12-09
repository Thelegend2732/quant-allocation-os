"""Point-in-time macro / market features at monthly regime dates (Spec 08 §5). Pure, vectorized.

Monthly revised series (INDPRO, UNRATE, CPI) go through vintage-consistent derived
vintages (``core.macro_pit.derive_vintages``) before the Spec 03 as-of join; daily
series are averaged over the sessions of each month as known at each session; NFCI
(weekly, revised) is read as its latest known value. Nothing is interpolated.
"""

from __future__ import annotations

import datetime as dt
from collections.abc import Mapping, Sequence
from typing import Final

import numpy as np
import polars as pl

from quant_os.core.macro_pit import derive_vintages, long_panel
from quant_os.regimes.models import FeatureMatrix, FeatureSetSpec

# name → (source series, construction)
MONTHLY_FEATURES: Final[tuple[tuple[str, str, str], ...]] = (
    ("ip_yoy", "INDPRO", "log_yoy"),
    ("unemp_gap", "UNRATE", "sahm_gap"),
    ("cpi_yoy", "CPIAUCSL", "log_yoy"),
)
DAILY_FEATURES: Final[tuple[tuple[str, str, str], ...]] = (
    ("curve", "T10Y2Y", "avg"),
    ("rates_chg12", "DGS10", "avg_chg12"),
    ("credit", "BAA10Y", "avg"),
    ("ln_vix", "VIXCLS", "avg_log"),
)
LATEST_FEATURES: Final[tuple[tuple[str, str], ...]] = (("nfci", "NFCI"),)
FEATURE_ORDER: Final[tuple[str, ...]] = (
    "ip_yoy", "unemp_gap", "cpi_yoy", "curve", "rates_chg12", "credit", "ln_vix", "nfci")
SOURCE_SERIES: Final[tuple[str, ...]] = (
    "INDPRO", "UNRATE", "CPIAUCSL", "T10Y2Y", "DGS10", "BAA10Y", "VIXCLS", "NFCI")
DAILY_LOOKBACK_DAYS: Final[int] = 400  # sessions before the first regime date (12-month change)


def _at_dates(lp: pl.DataFrame, name: str, dates: pl.Series) -> pl.DataFrame:
    return (dates.alias("date").to_frame()
            .join(lp.filter(pl.col("series_id") == name), on="date", how="left")
            .select("date", "value", "age_sessions", "is_lag_assumed"))


def _monthly_block(rows: pl.DataFrame, staleness: Mapping[str, int], calendar: pl.Series,
                   dates: pl.Series, mode: str, as_of: dt.date) -> dict[str, pl.DataFrame]:
    out: dict[str, pl.DataFrame] = {}
    for name, sid, kind in MONTHLY_FEATURES:  # three fixed features (non-temporal)
        src = rows.filter(pl.col("series_id") == sid)
        der = derive_vintages(src, kind, series_id=name)  # type: ignore[arg-type]
        lp = long_panel(der, dates, calendar, (name,), {name: staleness[sid]}, mode=mode,  # type: ignore[arg-type]
                        as_of=as_of)
        out[name] = _at_dates(lp, name, dates)
    for name, sid in LATEST_FEATURES:  # NFCI (non-temporal)
        src = rows.filter(pl.col("series_id") == sid).with_columns(pl.lit(name).alias("series_id"))
        lp = long_panel(src, dates, calendar, (name,), {name: staleness[sid]}, mode=mode,  # type: ignore[arg-type]
                        as_of=as_of)
        out[name] = _at_dates(lp, name, dates)
    return out


def _daily_block(rows: pl.DataFrame, staleness: Mapping[str, int], calendar: pl.Series,
                 dates: pl.Series, mode: str, as_of: dt.date) -> dict[str, pl.DataFrame]:
    first = dates[0] - dt.timedelta(days=DAILY_LOOKBACK_DAYS)
    window = calendar.filter((calendar >= first) & (calendar <= dates[-1]))
    ids = tuple(sid for _, sid, _ in DAILY_FEATURES)
    lp = long_panel(rows.filter(pl.col("series_id").is_in(list(ids))), window, calendar, ids,
                    {s: staleness[s] for s in ids}, mode=mode, as_of=as_of)  # type: ignore[arg-type]
    month = pl.col("date").dt.truncate("1mo")
    lp = lp.with_columns(month.alias("month"),
                         pl.when(pl.col("series_id") == "VIXCLS")
                         .then(pl.col("value").log()).otherwise(pl.col("value")).alias("x"))
    agg = (lp.group_by("series_id", "month")
           .agg(pl.len().alias("n_sessions"), pl.col("x").is_not_null().sum().alias("n_valid"),
                pl.col("x").mean().alias("avg"),
                pl.col("is_lag_assumed").filter(pl.col("x").is_not_null()).any().alias("flag"),
                pl.col("age_sessions").sort_by("date").last().alias("age"))
           .with_columns(pl.when(pl.col("n_valid") >= (pl.col("n_sessions") / 2).ceil())
                         .then(pl.col("avg")).otherwise(None).alias("avg"))
           .with_columns(pl.col("flag").fill_null(False)))
    agg = agg.sort("series_id", "month").join(
        agg.select("series_id", pl.col("month").dt.offset_by("12mo"), pl.col("avg").alias("avg_12"),
                   pl.col("flag").alias("flag_12")),
        on=["series_id", "month"], how="left")
    dm = dates.alias("date").to_frame().with_columns(pl.col("date").dt.truncate("1mo").alias("month"))
    out: dict[str, pl.DataFrame] = {}
    for name, sid, kind in DAILY_FEATURES:  # four fixed features (non-temporal)
        a = agg.filter(pl.col("series_id") == sid)
        if kind == "avg_chg12":
            a = a.with_columns((pl.col("avg") - pl.col("avg_12")).alias("avg"),
                               (pl.col("flag") | pl.col("flag_12").fill_null(False)).alias("flag"))
        out[name] = dm.join(a, on="month", how="left").select(
            "date", pl.col("avg").alias("value"), pl.col("age").alias("age_sessions"),
            pl.col("flag").fill_null(False).alias("is_lag_assumed"))
    return out


def spy_rvol_feature(dates: pl.Series, ret_dates: np.ndarray, log_returns: np.ndarray) -> pl.DataFrame:
    """``ln √(252 · mean r²)`` of SPY daily log returns over each month (``+spy`` variant, §5.1)."""
    df = pl.DataFrame({"d": ret_dates.astype("datetime64[D]"), "r": log_returns}).with_columns(
        pl.col("d").dt.truncate("1mo").alias("month"), pl.col("r").fill_nan(None))
    agg = df.group_by("month").agg(pl.len().alias("n"), pl.col("r").is_not_null().sum().alias("k"),
                                   (pl.col("r") ** 2).mean().alias("m2"))
    agg = agg.with_columns(pl.when((pl.col("k") >= (pl.col("n") / 2).ceil()) & (pl.col("m2") > 0))
                           .then((pl.col("m2") * 252).sqrt().log()).otherwise(None).alias("value"))
    dm = dates.alias("date").to_frame().with_columns(pl.col("date").dt.truncate("1mo").alias("month"))
    return dm.join(agg, on="month", how="left").select(
        "date", "value", pl.lit(0, dtype=pl.Int64).alias("age_sessions"),
        pl.lit(False).alias("is_lag_assumed"))


def build_features(
    rows: pl.DataFrame,
    calendar: pl.Series,
    staleness: Mapping[str, int],
    regime_dates: Sequence[dt.date],
    spec: FeatureSetSpec,
    *,
    as_of: dt.date,
    partial_last: bool = False,
    spy: tuple[np.ndarray, np.ndarray] | None = None,
) -> FeatureMatrix:
    """Feature matrix ``macro_market_v1`` at ``regime_dates`` (Spec 08 §5).

    Parameters
    ----------
    rows : DataFrame (``VINTAGE_SCHEMA``)
        Censored vintage rows of ``SOURCE_SERIES`` known at ``κ(as_of)`` (``load_macro_rows``).
    calendar : NYSE sessions (for ages).
    staleness : ``series_id -> max_staleness_sessions``.
    regime_dates : last session of each month (≤ ``as_of``), plus ``as_of`` itself if partial.
    spec : feature set and mode (``realtime`` default).
    spy : (dates, daily log returns of SPY) for the ``+spy`` variant.
    """
    if not regime_dates:
        raise ValueError("regime_dates must not be empty")
    if max(regime_dates) > as_of:
        raise ValueError("regime dates after as_of")
    missing = sorted(set(SOURCE_SERIES) - set(staleness))
    if missing:
        raise ValueError(f"staleness unknown for {missing}")
    dates = pl.Series("date", sorted(regime_dates), dtype=pl.Date)
    cols: dict[str, pl.DataFrame] = {}
    cols.update(_monthly_block(rows, staleness, calendar, dates, spec.mode, as_of))
    cols.update(_daily_block(rows, staleness, calendar, dates, spec.mode, as_of))
    names = list(FEATURE_ORDER)
    if spec.name == "macro_market_v1+spy":
        if spy is None:
            raise ValueError("the +spy feature set needs SPY log returns")
        cols["spy_rvol"] = spy_rvol_feature(dates, *spy)
        names.append("spy_rvol")
    n, d = dates.len(), len(names)
    vals = np.full((n, d), np.nan)
    flag = np.zeros((n, d), bool)
    age = np.full((n, d), -1, np.int64)
    for j, name in enumerate(names):  # ≤ 9 fixed features (non-temporal)
        f = cols[name]
        vals[:, j] = f["value"].cast(pl.Float64).fill_null(np.nan).to_numpy()
        flag[:, j] = f["is_lag_assumed"].fill_null(False).to_numpy()
        age[:, j] = f["age_sessions"].fill_null(-1).cast(pl.Int64).to_numpy()
    return FeatureMatrix(
        dates=dates.to_numpy().astype("datetime64[D]"), columns=tuple(names), values=vals,
        is_lag_assumed=flag, age_sessions=age, mode=spec.mode, as_of=as_of,
        partial_last=partial_last, spec_label=spec.label())


def regime_dates_from_calendar(calendar: pl.Series, start: dt.date, as_of: dt.date) -> tuple[list[dt.date], bool]:
    """Last session ≤ ``as_of`` of every month from ``start`` (§5.5) and whether the last is partial.

    A month is partial when ``calendar`` holds a later session of the same month. The
    API passes a calendar extended past ``as_of`` (exchange calendar), so a month that is
    still running at ``as_of`` is always recognized.
    """
    df = (calendar.filter(calendar >= start.replace(day=1)).alias("date").to_frame()
          .with_columns(pl.col("date").dt.truncate("1mo").alias("m")))
    full_last = df.group_by("m").agg(pl.col("date").max().alias("last"))
    known = df.filter(pl.col("date") <= as_of).group_by("m").agg(pl.col("date").max().alias("tau"))
    j = known.join(full_last, on="m").sort("m")
    taus = j["tau"].to_list()
    if not taus:
        return [], False
    return taus, bool(taus[-1] < j["last"][-1])
