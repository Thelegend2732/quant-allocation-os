"""Point-in-time transforms for vintaged macro data (Spec 03 §3, §6). Pure, vectorized.

Vocabulary
----------
vintage row
    ``(series_id, ref_date, value, realtime_start, realtime_end)``: ``value`` was the
    published value of observation ``ref_date`` on every calendar day of the closed
    interval ``[realtime_start, realtime_end]`` (FRED / ALFRED semantics).
knowledge date
    ``κ(t) = t − 1 calendar day`` for decision date ``t``. A row is visible at ``t``
    iff ``realtime_start ≤ κ(t) ≤ realtime_end`` (Spec 03 §3.1): released on day
    ``d`` → first usable at the first NYSE session ``> d`` (Spec 00 §4.4).
first publication ``f(r)``
    Earliest ``realtime_start`` at which observation ``r`` had a non-null value.

No function here loops over dates or observations (CLAUDE.md rule 2).
"""

from __future__ import annotations

import datetime as dt
import math
from typing import Final, Literal

import numpy as np
import numpy.typing as npt
import polars as pl

from quant_os.core.constants import FEATURE_MIN_COUNT_SHARE

MacroMode = Literal["realtime", "vintage"]

ONE_DAY: Final[dt.timedelta] = dt.timedelta(days=1)

VINTAGE_SCHEMA: dict[str, pl.DataType] = {
    "series_id": pl.String(),
    "ref_date": pl.Date(),
    "value": pl.Float64(),
    "realtime_start": pl.Date(),
    "realtime_end": pl.Date(),
    "is_lag_assumed": pl.Boolean(),
}

LONG_PANEL_SCHEMA: dict[str, pl.DataType] = {
    "date": pl.Date(),
    "series_id": pl.String(),
    "ref_date": pl.Date(),
    "value": pl.Float64(),
    "age_sessions": pl.Int64(),
    "is_lag_assumed": pl.Boolean(),
}


def knowledge_date(t: dt.date) -> dt.date:
    """``κ(t) = t − 1 calendar day`` (Spec 03 §3.1)."""
    return t - ONE_DAY


def period_end(ref_date: pl.Expr, frequency: pl.Expr) -> pl.Expr:
    """Last calendar day of the period an observation refers to (Spec 03 §3.2).

    ``D`` and ``W`` keep ``ref_date`` (FRED weekly dates are week-ending);
    ``M`` → month end; ``Q`` → quarter end. Unknown frequencies give null.
    """
    quarter_end = ref_date.dt.truncate("1q").dt.offset_by("3mo").dt.offset_by("-1d")
    return (
        pl.when(frequency.is_in(["D", "W"]))
        .then(ref_date)
        .when(frequency == "M")
        .then(ref_date.dt.month_end())
        .when(frequency == "Q")
        .then(quarter_end)
        .otherwise(None)
    )


def coalesce_intervals(rows: pl.DataFrame) -> pl.DataFrame:
    """Re-join real-time intervals that a windowed download clipped (Spec 03 §5.1).

    Within each ``(series_id, ref_date)``, consecutive rows with the same value
    (nulls compare equal) whose intervals touch (``start = previous end + 1 day``)
    are merged into one row. Anything else — gaps, overlaps, duplicates — is left
    untouched so the validation checks still see it.
    """
    keys = ["series_id", "ref_date"]
    ordered = rows.sort([*keys, "realtime_start", "realtime_end"])
    prev_value = pl.col("value").shift(1).over(keys)
    prev_end = pl.col("realtime_end").shift(1).over(keys)
    first = pl.col("realtime_start").cum_count().over(keys) == 1
    new_run = (
        first
        | pl.col("value").ne_missing(prev_value)
        | (pl.col("realtime_start") != prev_end.dt.offset_by("1d")).fill_null(True)
    )
    extra = [c for c in rows.columns if c not in (*keys, "value", "realtime_start", "realtime_end")]
    return (
        ordered.with_columns(new_run.cast(pl.Int64).cum_sum().over(keys).alias("_run"))
        .group_by([*keys, "_run"], maintain_order=True)
        .agg(
            pl.col("value").first(),
            pl.col("realtime_start").min(),
            pl.col("realtime_end").max(),
            *[pl.col(c).first() for c in extra],
        )
        .drop("_run")
        .select(rows.columns)
    )


FIRST_VINTAGE_SCHEMA: dict[str, pl.DataType] = {
    "series_id": pl.String(),
    "ref_date": pl.Date(),
    "value": pl.Float64(),
    "first_rt": pl.Date(),
    "period_end": pl.Date(),
    "lag_days": pl.Int64(),
    "archive_start": pl.Date(),
    "assumed_lag_days": pl.Int64(),
    "status": pl.String(),
}


def classify_first_vintages(real: pl.DataFrame, registry: pl.DataFrame) -> pl.DataFrame:
    """Classify each observation by the timing of its first archived vintage (Spec 03 §3.3, Rev 2 R6).

    Per observation: ``first_rt = min(realtime_start)``, ``lag_days = first_rt −
    period_end(ref_date)``; per series: ``archive_start = min(realtime_start)`` over
    all its real rows. ``status`` is

    - ``"backfilled"``: ``period_end < archive_start`` and ``lag_days >
      max_plausible_lag_days`` — older than the archive, its ALFRED date is an
      artefact;
    - ``"late_release"``: ``period_end ≥ archive_start`` and ``lag_days >
      max_plausible_lag_days`` — genuinely published late; ALFRED's date is kept;
    - ``"timely"``: otherwise.

    Returns
    -------
    DataFrame with ``FIRST_VINTAGE_SCHEMA`` (``value`` = earliest archived value).
    """
    if real.height == 0:
        return pl.DataFrame(schema=FIRST_VINTAGE_SCHEMA)
    late = pl.col("lag_days") > pl.col("max_plausible_lag_days")
    return (
        real.sort("realtime_start")
        .with_columns(pl.col("realtime_start").min().over("series_id").alias("archive_start"))
        .group_by("series_id", "ref_date")
        .agg(
            pl.col("realtime_start").first().alias("first_rt"),
            pl.col("value").first(),
            pl.col("archive_start").first(),
        )
        .join(
            registry.select("series_id", "frequency", "assumed_lag_days", "max_plausible_lag_days"),
            on="series_id",
            how="inner",
        )
        .with_columns(period_end(pl.col("ref_date"), pl.col("frequency")).alias("period_end"))
        .with_columns((pl.col("first_rt") - pl.col("period_end")).dt.total_days().alias("lag_days"))
        .with_columns(
            pl.when(late & (pl.col("period_end") < pl.col("archive_start")))
            .then(pl.lit("backfilled"))
            .when(late)
            .then(pl.lit("late_release"))
            .otherwise(pl.lit("timely"))
            .alias("status")
        )
        .select(list(FIRST_VINTAGE_SCHEMA))
        .sort("series_id", "ref_date")
        .cast(FIRST_VINTAGE_SCHEMA)  # type: ignore[arg-type]
    )


def backfill_rows(real: pl.DataFrame, registry: pl.DataFrame) -> pl.DataFrame:
    """Synthetic rows for observations older than the ALFRED archive (Spec 03 §3.3, Rev 2 R6).

    Only observations classified ``"backfilled"`` by :func:`classify_first_vintages`
    (``period_end < archive_start`` and ``lag_days > max_plausible_lag_days``) get
    one row::

        realtime_start = period_end + assumed_lag_days
        realtime_end   = first_rt − 1 day
        value          = value of the earliest real vintage
        is_lag_assumed = true

    Late releases after the archive start never get one: their real (late)
    publication date stands, so they can never be made visible early. Observations
    whose earliest vintage is null get no synthetic row (nothing was known).
    Because ``assumed_lag_days ≤ max_plausible_lag_days`` (registry validator), the
    synthetic interval is non-empty and ends right before the first real one.

    Parameters
    ----------
    real : DataFrame
        Real vintage rows (``series_id, ref_date, value, realtime_start, realtime_end``).
    registry : DataFrame
        ``series_id, frequency, assumed_lag_days, max_plausible_lag_days``.

    Returns
    -------
    DataFrame with ``VINTAGE_SCHEMA``.
    """
    first = classify_first_vintages(real, registry)
    synth = first.filter((pl.col("status") == "backfilled") & pl.col("value").is_not_null())
    return synth.select(
        "series_id",
        "ref_date",
        "value",
        (pl.col("period_end") + pl.duration(days=pl.col("assumed_lag_days"))).alias("realtime_start"),
        (pl.col("first_rt") - pl.duration(days=1)).alias("realtime_end"),
        pl.lit(True).alias("is_lag_assumed"),
    ).cast(VINTAGE_SCHEMA)  # type: ignore[arg-type]


def visible_at(rows: pl.DataFrame, kappa: dt.date) -> pl.DataFrame:
    """Rows visible at knowledge date ``kappa``: ``realtime_start ≤ κ ≤ realtime_end``.

    If (against the validation contract) two rows of one observation are visible,
    the one with the latest ``realtime_start`` wins, deterministically.
    """
    k = pl.lit(kappa, dtype=pl.Date)
    return (
        rows.filter((pl.col("realtime_start") <= k) & (k <= pl.col("realtime_end")))
        .sort("series_id", "ref_date", "realtime_start")
        .unique(["series_id", "ref_date"], keep="last", maintain_order=True)
    )


def long_panel(
    rows: pl.DataFrame,
    window: pl.Series,
    calendar: pl.Series,
    series_ids: tuple[str, ...],
    max_staleness: dict[str, int],
    *,
    mode: MacroMode,
    as_of: dt.date,
) -> pl.DataFrame:
    """Session-aligned macro values in long form (Spec 03 §6.1).

    For each session ``s`` in ``window`` and each series, the cell refers to the
    latest observation ``L(s) = max{r : f(r) ≤ κ(s)}`` and holds

    - ``mode="realtime"``: its value in the vintage visible at ``κ(s)``;
    - ``mode="vintage"``: its value in the vintage visible at ``κ(as_of)``.

    Either way an observation is never placed before its first publication, and
    only rows with ``realtime_start ≤ κ(as_of)`` can matter.

    ``age_sessions`` = sessions from the first session at which ``L(s)`` was
    visible to ``s`` (0 on that session). Values older than ``max_staleness``
    sessions become NaN (Spec 03 §6.1); ``ref_date`` and ``age_sessions`` are kept
    so the reason is visible. A latest observation whose value was later deleted
    (``"."``) gives NaN rather than falling back to an older period.

    ``is_lag_assumed`` is observation-level: true if ``L(s)`` has a synthetic
    (backfilled) row, i.e. its timing and possibly its value are assumed.

    Parameters
    ----------
    rows : DataFrame (``VINTAGE_SCHEMA``)
        Vintage rows (real and synthetic) of the requested series.
    window : Series[Date]
        Output sessions, sorted.
    calendar : Series[Date]
        Full NYSE calendar used to count ``age_sessions``; must contain ``window``.
    series_ids : tuple of str
    max_staleness : dict
        ``series_id -> max_staleness_sessions``.
    mode : {"realtime", "vintage"}
    as_of : date
        Knowledge cut-off; every session in ``window`` must be ``≤ as_of``.
    """
    if mode not in ("realtime", "vintage"):
        raise ValueError(f"mode must be 'realtime' or 'vintage', got {mode!r}")
    kappa_asof = knowledge_date(as_of)
    rows = rows.filter(pl.col("realtime_start") <= kappa_asof)
    grid = (
        window.alias("date")
        .to_frame()
        .join(pl.DataFrame({"series_id": list(series_ids)}, schema={"series_id": pl.String()}), how="cross")
        .with_columns((pl.col("date") - pl.duration(days=1)).alias("kappa"))
        .sort("kappa")
    )
    obs = (
        rows.group_by("series_id", "ref_date")
        .agg(
            pl.col("realtime_start").filter(pl.col("value").is_not_null()).min().alias("first_pub"),
            pl.col("is_lag_assumed").any().alias("is_lag_assumed"),
        )
        .filter(pl.col("first_pub").is_not_null())
    )
    pub = (
        obs.group_by("series_id", "first_pub")
        .agg(pl.col("ref_date").max())
        .sort("series_id", "first_pub")
        .with_columns(pl.col("ref_date").cum_max().over("series_id").alias("latest"))
        .select("series_id", "first_pub", "latest")
        .sort("first_pub")
    )
    cells = grid.join_asof(pub, left_on="kappa", right_on="first_pub", by="series_id", strategy="backward",
        check_sortedness=False,  # both sides are sorted on the asof key above
    )
    cells = cells.drop("first_pub").join(
        obs.rename({"ref_date": "latest"}), on=["series_id", "latest"], how="left"
    )

    if mode == "realtime":
        cand = rows.select(
            "series_id", pl.col("ref_date").alias("latest"), "realtime_start", "realtime_end", "value"
        ).sort("realtime_start")
        cells = cells.sort("kappa").join_asof(
            cand, left_on="kappa", right_on="realtime_start", by=["series_id", "latest"], strategy="backward",
            check_sortedness=False,
        )
        cells = cells.with_columns(
            pl.when(pl.col("kappa") <= pl.col("realtime_end")).then(pl.col("value")).otherwise(None).alias("value")
        )
    else:
        vint = visible_at(rows, kappa_asof).select("series_id", pl.col("ref_date").alias("latest"), "value")
        cells = cells.join(vint, on=["series_id", "latest"], how="left")

    cal = calendar.to_numpy().astype("datetime64[D]")
    date_idx = np.searchsorted(cal, cells["date"].to_numpy().astype("datetime64[D]"), side="left")
    fp = cells["first_pub"].to_numpy().astype("datetime64[D]")
    fv_idx = np.searchsorted(cal, fp, side="right")  # first session strictly after first_pub
    age = np.where(np.isnat(fp), -1, date_idx - fv_idx).astype(np.int64)
    limit = pl.col("series_id").replace_strict(max_staleness, default=None, return_dtype=pl.Int64)

    out = cells.with_columns(pl.Series("age_sessions", age, dtype=pl.Int64)).with_columns(
        pl.when((pl.col("age_sessions") >= 0) & (pl.col("age_sessions") <= limit))
        .then(pl.col("value"))
        .otherwise(None)
        .alias("value"),
        pl.col("is_lag_assumed").fill_null(False),
    )
    return out.select(
        "date", "series_id", pl.col("latest").alias("ref_date"), "value", "age_sessions", "is_lag_assumed"
    ).sort("date", "series_id").cast(LONG_PANEL_SCHEMA)  # type: ignore[arg-type]


# ----------------------------------------------------------- Spec 08 §4: derived vintages

OPEN_DATE: Final[dt.date] = dt.date(9999, 12, 31)
MIN_DATE: Final[dt.date] = dt.date(1776, 7, 4)

TransformKind = Literal["level", "log_yoy", "ma3", "sahm_gap"]
TRANSFORM_LAGS: Final[dict[str, tuple[int, ...]]] = {
    "level": (0,),
    "log_yoy": (0, 12),
    "ma3": (0, 1, 2),
    "sahm_gap": tuple(range(15)),
}


def censor_realtime_end(rows: pl.DataFrame, as_of: dt.date) -> pl.DataFrame:
    """Rows known at ``κ(as_of)`` with closing dates after ``κ`` reopened (Spec 08 §4.2).

    A ``realtime_end`` later than ``κ(as_of)`` reveals that the value was revised after
    the knowledge date — information nobody had at ``as_of``. Such rows are reported
    as open (``9999-12-31``). Rows with ``realtime_start > κ(as_of)`` are dropped.
    ``visible_at`` at any ``κ' ≤ κ(as_of)`` is unchanged by the censoring.
    """
    k = pl.lit(knowledge_date(as_of), dtype=pl.Date)
    return rows.filter(pl.col("realtime_start") <= k).with_columns(
        pl.when(pl.col("realtime_end") > k)
        .then(pl.lit(OPEN_DATE, dtype=pl.Date))
        .otherwise(pl.col("realtime_end"))
        .alias("realtime_end")
    )


def _partition(rows: pl.DataFrame, refs: pl.Series) -> pl.DataFrame:
    """Each ``ref`` in ``refs`` covered on ``[MIN_DATE, OPEN_DATE]`` by its rows plus null gap rows.

    Output columns ``ref_date, value, a, b, flag, real``; gap rows have ``value = null``,
    ``flag = false``, ``real = false``. Refs without any row get one gap row.
    """
    one = pl.duration(days=1)
    real = rows.select(
        "ref_date", "value", pl.col("realtime_start").alias("a"), pl.col("realtime_end").alias("b"),
        pl.col("is_lag_assumed").alias("flag"),
    ).sort("ref_date", "a")
    prev_b = pl.col("b").shift(1).over("ref_date")
    inner = real.with_columns(prev_b.alias("_pb")).filter(
        pl.col("_pb").is_not_null() & (pl.col("a") > pl.col("_pb") + one)
    ).select("ref_date", (pl.col("_pb") + one).alias("a"), (pl.col("a") - one).alias("b"))
    firsts = real.group_by("ref_date").agg(pl.col("a").min().alias("fa"), pl.col("b").max().alias("lb"))
    lead = firsts.filter(pl.col("fa") > pl.lit(MIN_DATE)).select(
        "ref_date", pl.lit(MIN_DATE, dtype=pl.Date).alias("a"), (pl.col("fa") - one).alias("b"))
    trail = firsts.filter(pl.col("lb") < pl.lit(OPEN_DATE)).select(
        "ref_date", (pl.col("lb") + one).alias("a"), pl.lit(OPEN_DATE, dtype=pl.Date).alias("b"))
    missing = (
        refs.unique().alias("ref_date").to_frame()
        .join(firsts.select("ref_date"), on="ref_date", how="anti")
        .with_columns(pl.lit(MIN_DATE, dtype=pl.Date).alias("a"), pl.lit(OPEN_DATE, dtype=pl.Date).alias("b"))
    )
    gaps = pl.concat([inner, lead, trail, missing.select("ref_date", "a", "b")]).with_columns(
        pl.lit(None, dtype=pl.Float64).alias("value"), pl.lit(False).alias("flag"))
    return pl.concat([
        real.with_columns(pl.lit(True).alias("real")),
        gaps.select("ref_date", "value", "a", "b", "flag").with_columns(pl.lit(False).alias("real")),
    ]).sort("ref_date", "a")


def _apply_transform(kind: str, v: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
    """Vectorized ``g`` over rows of lag values ``v`` (``n × |lags|``, NaN = null), §4.5."""
    ok = np.isfinite(v)
    if kind == "level":
        return v[:, 0].copy()
    if kind == "log_yoy":
        good = ok[:, 0] & ok[:, 1] & (np.where(ok[:, 0], v[:, 0], 1.0) > 0) & (np.where(ok[:, 1], v[:, 1], 1.0) > 0)
        out = np.full(v.shape[0], np.nan)
        out[good] = np.log(v[good, 0]) - np.log(v[good, 1])
        return out
    need3 = math.ceil(FEATURE_MIN_COUNT_SHARE * 3)
    # ma3 over three consecutive columns starting at j: anchor j non-null, ≥ need3 non-null
    def ma3(j: int) -> npt.NDArray[np.float64]:
        blk, okb = v[:, j : j + 3], ok[:, j : j + 3]
        cnt = okb.sum(axis=1)
        s = np.where(okb, blk, 0.0).sum(axis=1)
        good = okb[:, 0] & (cnt >= need3)
        return np.where(good, s / np.maximum(cnt, 1), np.nan)

    if kind == "ma3":
        return ma3(0)
    if kind == "sahm_gap":
        mas = np.column_stack([ma3(j) for j in range(13)])  # 13 fixed lags of the window (non-temporal)
        okm = np.isfinite(mas)
        need12 = math.ceil(FEATURE_MIN_COUNT_SHARE * 12)
        past_min = np.min(np.where(okm[:, 1:], mas[:, 1:], np.inf), axis=1)
        good = okm[:, 0] & (okm[:, 1:].sum(axis=1) >= need12)
        return np.where(good, mas[:, 0] - past_min, np.nan)
    raise ValueError(f"unknown transform {kind!r}")


def derive_vintages(rows: pl.DataFrame, kind: TransformKind, *, series_id: str | None = None) -> pl.DataFrame:
    """Vintage-consistent transform of one monthly series as a derived vintage table (Spec 08 §4.3).

    For each reference month ``ref`` and each combination of source rows of
    ``ref − ℓ`` (``ℓ ∈`` lags of ``kind``) whose real-time intervals intersect, one
    derived row lives on the intersection with value ``g(v_0, …, v_m)``. Time not
    covered by any row of a lag counts as a null input. Hence for every knowledge
    date ``κ``: ``visible_at(derive(R), κ) = g(visible_at(R, κ))`` — every input
    comes from the vintage visible at the same ``κ`` (Spec 03 §3.4). Ratios taken
    inside one vintage make ``log_yoy`` immune to index rebasing.

    Parameters
    ----------
    rows : DataFrame (``VINTAGE_SCHEMA``) of a single monthly series (``ref_date`` = month start).
    kind : {"level", "log_yoy", "ma3", "sahm_gap"}
    series_id : str, optional
        Id of the derived series (default ``"<source>:<kind>"``).

    Returns
    -------
    DataFrame with ``VINTAGE_SCHEMA``; ``is_lag_assumed`` is the OR of the inputs that
    are real rows. Null derived values are kept (the observation exists without a value).
    """
    if kind not in TRANSFORM_LAGS:
        raise ValueError(f"unknown transform {kind!r}")
    if rows.height == 0:
        return pl.DataFrame(schema=VINTAGE_SCHEMA)
    sids = rows["series_id"].unique().to_list()
    if len(sids) != 1:
        raise ValueError(f"derive_vintages takes one series, got {sids}")
    out_id = series_id or f"{sids[0]}:{kind}"
    lags = TRANSFORM_LAGS[kind]
    base_refs = rows["ref_date"].unique()
    needed = pl.concat([base_refs.dt.offset_by(f"-{lag}mo") for lag in lags]).unique()  # ≤ 15 lags
    part = _partition(rows, needed)
    cur = part.filter(pl.col("real")).select(
        pl.col("ref_date").alias("ref"), pl.col("value").alias("v0"), "a", "b", "flag")
    for lag in lags[1:]:  # successive interval refinement, one join per lag (≤ 14, non-temporal)
        other = part.select(
            pl.col("ref_date").alias("_key"), pl.col("value").alias(f"v{lag}"),
            pl.col("a").alias("_a"), pl.col("b").alias("_b"), pl.col("flag").alias("_f"))
        cur = (
            cur.with_columns(pl.col("ref").dt.offset_by(f"-{lag}mo").alias("_key"))
            .join(other, on="_key", how="inner")
            .with_columns(
                pl.max_horizontal("a", "_a").alias("a"), pl.min_horizontal("b", "_b").alias("b"),
                (pl.col("flag") | pl.col("_f")).alias("flag"))
            .filter(pl.col("a") <= pl.col("b"))
            .drop("_key", "_a", "_b", "_f")
        )
    vals = cur.select([f"v{lag}" for lag in lags]).cast(pl.Float64).fill_null(np.nan).to_numpy()
    derived = _apply_transform(kind, np.asarray(vals, dtype=np.float64))
    out = cur.select(
        pl.lit(out_id).alias("series_id"), pl.col("ref").alias("ref_date"),
        pl.Series("value", derived).fill_nan(None).alias("value"),
        pl.col("a").alias("realtime_start"), pl.col("b").alias("realtime_end"),
        pl.col("flag").alias("is_lag_assumed"),
    )
    return _merge_touching(out).cast(VINTAGE_SCHEMA)  # type: ignore[arg-type]


def _merge_touching(rows: pl.DataFrame) -> pl.DataFrame:
    """Merge consecutive rows of one observation with equal value and flag whose intervals touch."""
    keys = ["series_id", "ref_date"]
    o = rows.sort([*keys, "realtime_start"])
    new_run = (
        (pl.col("realtime_start").cum_count().over(keys) == 1)
        | pl.col("value").ne_missing(pl.col("value").shift(1).over(keys))
        | (pl.col("is_lag_assumed") != pl.col("is_lag_assumed").shift(1).over(keys)).fill_null(True)
        | (pl.col("realtime_start") != pl.col("realtime_end").shift(1).over(keys).dt.offset_by("1d")).fill_null(True)
    )
    return (
        o.with_columns(new_run.cast(pl.Int64).cum_sum().over(keys).alias("_run"))
        .group_by([*keys, "_run"], maintain_order=True)
        .agg(pl.col("value").first(), pl.col("realtime_start").min(), pl.col("realtime_end").max(),
             pl.col("is_lag_assumed").first())
        .drop("_run")
        .select("series_id", "ref_date", "value", "realtime_start", "realtime_end", "is_lag_assumed")
    )
