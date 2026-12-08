"""Pure point-in-time properties of vintaged macro data (Spec 03 §3, §6.1, §11)."""

from __future__ import annotations

import datetime as dt

import numpy as np
import polars as pl
import pytest
from hypothesis import given, settings as hsettings
from hypothesis import strategies as st

from quant_os.core.constants import TRADING_DAYS
from quant_os.core.macro_pit import (
    VINTAGE_SCHEMA,
    backfill_rows,
    coalesce_intervals,
    knowledge_date,
    long_panel,
    period_end,
    visible_at,
)
from quant_os.core.returns import annual_to_daily_rate
from quant_os.data.calendar import nyse_sessions

OPEN = dt.date(9999, 12, 31)
D = dt.date
CAL = nyse_sessions(D(2018, 1, 2), D(2022, 12, 30))


def vint(rows: list[tuple], sid: str = "X") -> pl.DataFrame:
    """rows: (ref_date, value, realtime_start, realtime_end[, is_lag_assumed])."""
    data = [
        {"series_id": sid, "ref_date": r[0], "value": r[1], "realtime_start": r[2], "realtime_end": r[3],
         "is_lag_assumed": r[4] if len(r) > 4 else False}
        for r in rows
    ]
    return pl.DataFrame(data, schema=VINTAGE_SCHEMA)


def reg(freq: str, assumed: int, plausible: int, sid: str = "X") -> pl.DataFrame:
    return pl.DataFrame(
        {"series_id": [sid], "frequency": [freq], "assumed_lag_days": [assumed], "max_plausible_lag_days": [plausible]}
    )


# ------------------------------------------------------------------ period end
@pytest.mark.parametrize(
    ("freq", "ref", "expected"),
    [
        ("D", D(2020, 2, 28), D(2020, 2, 28)),
        ("W", D(2020, 3, 6), D(2020, 3, 6)),
        ("M", D(2020, 2, 1), D(2020, 2, 29)),  # leap year
        ("M", D(2021, 2, 1), D(2021, 2, 28)),
        ("M", D(2020, 12, 1), D(2020, 12, 31)),
        ("Q", D(2020, 1, 1), D(2020, 3, 31)),
        ("Q", D(2020, 4, 1), D(2020, 6, 30)),
        ("Q", D(2020, 10, 1), D(2020, 12, 31)),
    ],
)
def test_period_end(freq: str, ref: dt.date, expected: dt.date) -> None:
    out = pl.DataFrame({"r": [ref], "f": [freq]}).select(period_end(pl.col("r"), pl.col("f")))
    assert out.item() == expected


def test_knowledge_date_is_previous_calendar_day() -> None:
    assert knowledge_date(D(2020, 1, 6)) == D(2020, 1, 5)  # Monday -> Sunday


# ---------------------------------------------------------------- coalescing
@hsettings(max_examples=60, deadline=None)
@given(
    lengths=st.lists(st.integers(1, 40), min_size=1, max_size=6),
    cuts=st.lists(st.integers(1, 200), max_size=8),
    vals=st.lists(st.one_of(st.none(), st.floats(-5, 5, allow_nan=False)), min_size=6, max_size=6),
)
def test_coalesce_rejoins_any_clipping(lengths: list[int], cuts: list[int], vals: list[float | None]) -> None:
    """Splitting the true intervals at arbitrary window boundaries and coalescing is lossless."""
    start = D(2019, 1, 1)
    true_rows, s = [], start
    for i, n in enumerate(lengths):  # builds a small fixture, not a time-series loop
        e = s + dt.timedelta(days=n - 1)
        # consecutive true rows always differ in value (nulls only at odd i) so they are distinct runs
        v = None if (vals[i] is None and i % 2 == 1) else (vals[i] or 0.0) + 100 * i
        true_rows.append((D(2018, 12, 1), v, s, e))
        s = e + dt.timedelta(days=1)
    true = vint(true_rows)
    bounds = sorted({start + dt.timedelta(days=c) for c in cuts})
    pieces = []
    for r in true.iter_rows(named=True):
        edges = [b for b in bounds if r["realtime_start"] < b <= r["realtime_end"]]
        lo = r["realtime_start"]
        for b in edges:
            pieces.append({**r, "realtime_start": lo, "realtime_end": b - dt.timedelta(days=1)})
            lo = b
        pieces.append({**r, "realtime_start": lo})
    split = pl.DataFrame(pieces, schema=VINTAGE_SCHEMA)
    assert coalesce_intervals(split).sort("realtime_start").equals(true.sort("realtime_start"))


def test_coalesce_keeps_gaps_duplicates_and_value_changes() -> None:
    rows = vint(
        [
            (D(2020, 1, 1), 1.0, D(2020, 2, 1), D(2020, 2, 9)),
            (D(2020, 1, 1), 1.0, D(2020, 2, 11), D(2020, 2, 20)),  # gap: not merged
            (D(2020, 1, 1), 2.0, D(2020, 2, 21), D(2020, 2, 25)),  # value change: not merged
            (D(2020, 1, 1), 2.0, D(2020, 2, 21), D(2020, 2, 25)),  # duplicate: kept for validation
        ]
    )
    assert coalesce_intervals(rows).height == 4


# ---------------------------------------------------------------- backfill
@hsettings(max_examples=80, deadline=None)
@given(
    lag=st.integers(0, 400),
    assumed=st.integers(0, 30),
    extra=st.integers(0, 60),
    freq=st.sampled_from(["D", "W", "M", "Q"]),
)
def test_backfill_rule(lag: int, assumed: int, extra: int, freq: str) -> None:
    plausible = assumed + extra
    ref = {"D": D(2010, 3, 3), "W": D(2010, 3, 5), "M": D(2010, 3, 1), "Q": D(2010, 1, 1)}[freq]
    pe = pl.DataFrame({"r": [ref], "f": [freq]}).select(period_end(pl.col("r"), pl.col("f"))).item()
    first = pe + dt.timedelta(days=lag)
    real = vint([(ref, 7.0, first, first + dt.timedelta(days=30)), (ref, 7.5, first + dt.timedelta(days=31), OPEN)])
    syn = backfill_rows(real.drop("is_lag_assumed"), reg(freq, assumed, plausible))
    if lag <= plausible:
        assert syn.height == 0
        return
    assert syn.height == 1
    row = syn.row(0, named=True)
    assert row["realtime_start"] == pe + dt.timedelta(days=assumed)
    assert row["realtime_end"] == first - dt.timedelta(days=1)  # ends right before the first real vintage
    assert row["realtime_start"] <= row["realtime_end"]
    assert row["value"] == 7.0 and row["is_lag_assumed"]  # earliest archived value


def test_backfill_skips_null_first_vintage_and_unknown_series() -> None:
    real = vint([(D(2000, 1, 1), None, D(2012, 1, 1), OPEN)])
    assert backfill_rows(real.drop("is_lag_assumed"), reg("M", 30, 45)).height == 0
    real = vint([(D(2000, 1, 1), 1.0, D(2012, 1, 1), OPEN)], sid="Y")
    assert backfill_rows(real.drop("is_lag_assumed"), reg("M", 30, 45, sid="X")).height == 0


# ------------------------------------------------------------- visibility
@hsettings(max_examples=60, deadline=None)
@given(
    starts=st.lists(st.integers(0, 300), min_size=1, max_size=5, unique=True),
    k1=st.integers(-10, 400),
    dk=st.integers(0, 200),
)
def test_visibility_is_monotone_without_deletions(starts: list[int], k1: int, dk: int) -> None:
    """Once an observation has a visible non-null value, it keeps one at every later κ."""
    base = D(2020, 1, 1)
    ss = sorted(starts)
    rows = vint(
        [
            (D(2019, 12, 1), float(i), base + dt.timedelta(days=s),
             (base + dt.timedelta(days=ss[i + 1] - 1)) if i + 1 < len(ss) else OPEN)
            for i, s in enumerate(ss)
        ]
    )
    early, late = base + dt.timedelta(days=k1), base + dt.timedelta(days=k1 + dk)
    if visible_at(rows, early).height:
        assert visible_at(rows, late).height == 1


def test_release_day_is_not_visible_same_day() -> None:
    rows = vint([(D(2020, 1, 1), 1.0, D(2020, 2, 12), OPEN)])
    assert visible_at(rows, knowledge_date(D(2020, 2, 12))).height == 0
    assert visible_at(rows, knowledge_date(D(2020, 2, 13))).height == 1


# ------------------------------------------------------------- long panel
def panel(rows: pl.DataFrame, start: dt.date, end: dt.date, as_of: dt.date, mode: str, stale: int = 1000) -> pl.DataFrame:
    window = CAL.filter(CAL.is_between(start, min(end, as_of)))
    return long_panel(rows, window, CAL, ("X",), {"X": stale}, mode=mode, as_of=as_of)  # type: ignore[arg-type]


def revised_monthly(n: int = 30, revision: float = 0.5) -> pl.DataFrame:
    """Month k released on the 12th of k+1 at 100+k, revised (+revision) on the 12th of k+2."""
    out = []
    for k in range(n):  # fixture construction over a few months
        y, m = 2018 + k // 12, k % 12 + 1
        ref = D(y, m, 1)
        r1 = D(2018 + (k + 1) // 12, (k + 1) % 12 + 1, 12)
        r2 = D(2018 + (k + 2) // 12, (k + 2) % 12 + 1, 12)
        out += [(ref, 100.0 + k, r1, r2 - dt.timedelta(days=1)), (ref, 100.0 + k + revision, r2, OPEN)]
    return vint(out)


def test_realtime_and_vintage_place_observations_identically() -> None:
    rows = revised_monthly()
    rt = panel(rows, D(2018, 3, 1), D(2019, 12, 31), D(2020, 3, 1), "realtime")
    vi = panel(rows, D(2018, 3, 1), D(2019, 12, 31), D(2020, 3, 1), "vintage")
    assert rt["ref_date"].equals(vi["ref_date"]) and rt["age_sessions"].equals(vi["age_sessions"])
    # realtime sees first releases, vintage sees revised values (+0.5) everywhere
    diff = (vi["value"] - rt["value"]).to_numpy()
    np.testing.assert_allclose(diff, 0.5, atol=1e-12)


@hsettings(max_examples=40, deadline=None)
@given(
    as_of_off=st.integers(60, 700),
    seed=st.integers(0, 10_000),
    mode=st.sampled_from(["realtime", "vintage"]),
)
def test_rows_after_as_of_never_change_the_panel(as_of_off: int, seed: int, mode: str) -> None:
    """Look-ahead guard (Spec 00 §7): perturbing / adding rows with realtime_start ≥ as_of is inert."""
    rows = revised_monthly()
    as_of = D(2018, 1, 1) + dt.timedelta(days=as_of_off)
    rng = np.random.default_rng(seed)
    late = pl.col("realtime_start") >= as_of
    noisy = rows.with_columns(
        pl.when(late).then(pl.col("value") + pl.lit(rng.normal(0, 10))).otherwise(pl.col("value")).alias("value")
    )
    extra = vint([(D(2017, 6, 1), 1e6, as_of, OPEN), (as_of.replace(day=1), -1e6, as_of + dt.timedelta(days=3), OPEN)])
    perturbed = pl.concat([noisy, extra])
    a = panel(rows, D(2018, 1, 2), as_of, as_of, mode)
    b = panel(perturbed, D(2018, 1, 2), as_of, as_of, mode)
    assert a.equals(b)


def test_staleness_limit_is_inclusive() -> None:
    rows = vint([(D(2020, 1, 1), 1.0, D(2020, 2, 12), OPEN)])  # visible from Thu 2020-02-13
    out = panel(rows, D(2020, 2, 13), D(2020, 2, 28), D(2020, 3, 31), "realtime", stale=5)
    ages = out["age_sessions"].to_list()
    vals = out["value"].to_list()
    assert ages[:7] == [0, 1, 2, 3, 4, 5, 6]
    assert vals[:6] == [1.0] * 6 and vals[6] is None  # age 5 -> value, age 6 -> NaN
    assert out["ref_date"].null_count() == 0  # the reason stays visible


def test_unknown_before_first_release_and_leading_rows() -> None:
    rows = vint([(D(2020, 1, 1), 1.0, D(2020, 2, 12), OPEN)])
    out = panel(rows, D(2020, 2, 3), D(2020, 2, 14), D(2020, 3, 31), "realtime")
    before = out.filter(pl.col("date") <= D(2020, 2, 12))
    assert before["value"].null_count() == before.height
    assert (before["age_sessions"] == -1).all() and before["ref_date"].null_count() == before.height


def test_deleted_latest_observation_is_nan_in_realtime() -> None:
    rows = vint(
        [
            (D(2020, 1, 1), 1.0, D(2020, 2, 12), D(2020, 2, 19)),
            (D(2020, 1, 1), None, D(2020, 2, 20), OPEN),  # FRED "." from Feb 20 on
        ]
    )
    out = panel(rows, D(2020, 2, 13), D(2020, 2, 25), D(2020, 3, 31), "realtime")
    assert out.filter(pl.col("date") == D(2020, 2, 20))["value"].item() == 1.0  # κ = Feb 19
    assert out.filter(pl.col("date") == D(2020, 2, 21))["value"].item() is None


def test_holiday_missing_values_fall_back_to_previous_session() -> None:
    """A daily '.' (bond-market holiday) is never the latest observation: the prior value carries."""
    rows = vint(
        [
            (D(2020, 10, 9), 0.7, D(2020, 10, 10), OPEN),
            (D(2020, 10, 12), None, D(2020, 10, 13), OPEN),  # Columbus Day: NYSE open, bonds closed
            (D(2020, 10, 13), 0.8, D(2020, 10, 14), OPEN),
        ]
    )
    out = panel(rows, D(2020, 10, 12), D(2020, 10, 15), D(2020, 12, 31), "realtime")
    assert out["value"].to_list() == [0.7, 0.7, 0.7, 0.8]
    assert out["ref_date"].to_list()[:3] == [D(2020, 10, 9)] * 3


def test_constant_series_and_invalid_mode() -> None:
    rows = vint([(d, 3.0, d + dt.timedelta(days=1), OPEN) for d in CAL.filter(CAL < D(2018, 3, 1)).to_list()])
    out = panel(rows, D(2018, 1, 4), D(2018, 2, 28), D(2018, 3, 1), "vintage")
    assert out["value"].drop_nulls().unique().to_list() == [3.0]
    with pytest.raises(ValueError, match="mode"):
        panel(rows, D(2018, 1, 4), D(2018, 2, 28), D(2018, 3, 1), "latest")


# ------------------------------------------------------------- risk free
@hsettings(max_examples=60, deadline=None)
@given(y=st.floats(-0.5, 2.0, allow_nan=False))
def test_daily_rate_compounds_back_to_annual(y: float) -> None:
    d = annual_to_daily_rate([y])[0]
    np.testing.assert_allclose((1 + d) ** TRADING_DAYS - 1, y, rtol=1e-9, atol=1e-12)


def test_daily_rate_nan_and_domain() -> None:
    out = annual_to_daily_rate([np.nan, 0.0])
    assert np.isnan(out[0]) and out[1] == 0.0
    with pytest.raises(ValueError):
        annual_to_daily_rate([-1.0])


# ------------------------------------------------- Rev 2 R6: archive boundary
@hsettings(max_examples=80, deadline=None)
@given(
    archive_month=st.integers(0, 5),
    late_month=st.integers(6, 11),
    late_lag=st.integers(46, 400),
)
def test_late_release_after_archive_start_is_never_advanced(archive_month: int, late_month: int, late_lag: int) -> None:
    """A release later than max_plausible_lag but after the archive start keeps its real
    date: no synthetic row, and the panel never shows it before that date."""
    from quant_os.core.macro_pit import classify_first_vintages

    months = [D(2019, m + 1, 1) for m in range(12)]
    pes = [pl.DataFrame({"r": [m], "f": ["M"]}).select(period_end(pl.col("r"), pl.col("f"))).item() for m in months]
    rows = []
    for k, (ref, pe) in enumerate(zip(months, pes, strict=True)):  # 12-row fixture
        if k < archive_month:
            continue  # not archived yet: archive starts with month `archive_month`
        lag = late_lag if k == late_month else 15
        rows.append((ref, 100.0 + k, pe + dt.timedelta(days=lag), OPEN))
    real = vint(rows).drop("is_lag_assumed")
    registry = reg("M", 14, 45)
    first = classify_first_vintages(real, registry)
    assert first.filter(pl.col("ref_date") == months[late_month])["status"].item() == "late_release"
    assert backfill_rows(real, registry).height == 0

    release = pes[late_month] + dt.timedelta(days=late_lag)
    out = panel(vint(rows), D(2019, 2, 1), D(2020, 12, 31), D(2021, 1, 4), "realtime")
    shown = out.filter(pl.col("ref_date") == months[late_month])
    if shown.height:
        assert shown["date"].min() > release  # first usable strictly after publication


def test_pre_archive_observations_are_still_backfilled() -> None:
    from quant_os.core.macro_pit import classify_first_vintages

    real = vint(
        [
            (D(2000, 1, 1), 1.0, D(2012, 1, 1), OPEN),  # older than the archive -> backfilled
            (D(2011, 12, 1), 2.0, D(2012, 1, 1), OPEN),  # archive start, timely (lag 1)
            (D(2012, 3, 1), 3.0, D(2012, 7, 1), OPEN),  # after archive start, 92 days late
        ]
    ).drop("is_lag_assumed")
    first = classify_first_vintages(real, reg("M", 14, 45))
    assert first["status"].to_list() == ["backfilled", "timely", "late_release"]
    syn = backfill_rows(real, reg("M", 14, 45))
    assert syn["ref_date"].to_list() == [D(2000, 1, 1)]
