"""Spec 08 §13.2: derived vintages (D1–D4, D6), censoring (D3) and PIT features (D5, F6, F7, I3)."""

from __future__ import annotations

import datetime as dt
import math

import numpy as np
import polars as pl
import pytest
from hypothesis import given
from hypothesis import settings as hsettings
from hypothesis import strategies as st

from quant_os.core.macro_pit import (
    VINTAGE_SCHEMA,
    censor_realtime_end,
    derive_vintages,
    knowledge_date,
    long_panel,
    visible_at,
)
from quant_os.data.calendar import nyse_sessions
from quant_os.regimes.features import SOURCE_SERIES, build_features, regime_dates_from_calendar
from quant_os.regimes.models import FeatureSetSpec

D = dt.date
OPEN = D(9999, 12, 31)


def month(i: int) -> dt.date:
    return D(2000 + i // 12, i % 12 + 1, 1)


def table(rows: list[tuple], sid: str = "X") -> pl.DataFrame:
    return pl.DataFrame([{"series_id": sid, "ref_date": r[0], "value": r[1], "realtime_start": r[2],
                          "realtime_end": r[3], "is_lag_assumed": r[4] if len(r) > 4 else False}
                         for r in rows], schema=VINTAGE_SCHEMA)


def g_naive(kind: str, vis: dict[dt.date, float | None], ref: dt.date) -> float | None:
    """Reference transform on one vintage (scalar, used only as an oracle)."""
    def v(lag: int) -> float | None:
        r = month((ref.year - 2000) * 12 + ref.month - 1 - lag)
        return vis.get(r)

    if kind == "level":
        return v(0)
    if kind == "log_yoy":
        a, b = v(0), v(12)
        return None if a is None or b is None or a <= 0 or b <= 0 else math.log(a) - math.log(b)

    def ma3(j: int) -> float | None:
        xs = [v(j + i) for i in range(3)]
        ok = [x for x in xs if x is not None]
        return None if xs[0] is None or len(ok) < 2 else sum(ok) / len(ok)

    if kind == "ma3":
        return ma3(0)
    m0 = ma3(0)
    past = [ma3(j) for j in range(1, 13)]
    okp = [x for x in past if x is not None]
    return None if m0 is None or len(okp) < 8 else m0 - min(okp)


# --------------------------------------------------------------------------------- D1


@st.composite
def vintage_tables(draw):
    n_ref = draw(st.integers(1, 16))
    rows = []
    for i in range(n_ref):  # test-data generator over a handful of refs
        n_v = draw(st.integers(1, 3))
        starts = sorted(draw(st.lists(st.integers(0, 400), min_size=n_v, max_size=n_v, unique=True)))
        gap_after = draw(st.booleans())
        for j, s0 in enumerate(starts):
            s = D(2001, 1, 1) + dt.timedelta(days=s0 + 10 * i)
            end = (D(2001, 1, 1) + dt.timedelta(days=starts[j + 1] + 10 * i - 1 - (5 if gap_after else 0))
                   if j + 1 < n_v else OPEN)
            if end < s:
                continue
            val = draw(st.one_of(st.none(), st.floats(50, 150)))
            rows.append((month(i), val, s, end, draw(st.booleans())))
    return table(rows)


@hsettings(max_examples=60, deadline=None)
@given(vintage_tables(), st.sampled_from(["level", "log_yoy", "ma3", "sahm_gap"]), st.integers(0, 900))
def test_d1_visible_derived_equals_transform_of_visible(r: pl.DataFrame, kind: str, day: int) -> None:
    der = derive_vintages(r, kind)  # type: ignore[arg-type]
    kappa = D(2000, 12, 1) + dt.timedelta(days=day)
    vis = visible_at(r, kappa)
    vmap = dict(zip(vis["ref_date"].to_list(), vis["value"].to_list(), strict=True))
    got = visible_at(der, kappa)
    gmap = dict(zip(got["ref_date"].to_list(), got["value"].to_list(), strict=True))
    for ref in set(vmap):  # refs of the fixture (≤ 16)
        exp = g_naive(kind, vmap, ref)
        val = gmap.get(ref)
        if exp is None:
            assert val is None
        else:
            assert val is not None and val == pytest.approx(exp, rel=1e-12, abs=1e-12)
    assert set(gmap) <= set(vmap)
    o = der.sort("ref_date", "realtime_start")
    prev_end = pl.col("realtime_end").shift(1).over("ref_date")
    assert o.filter(prev_end.is_not_null() & (pl.col("realtime_start") <= prev_end)).height == 0


# --------------------------------------------------------------------------------- D2


def _rebased_fixture() -> pl.DataFrame:
    rows = []
    for i in range(30):  # 30 monthly refs
        pub = month(i + 1) + dt.timedelta(days=14)
        if pub >= D(2002, 3, 1):  # released after the rebase: already on the new base
            rows.append((month(i), 97.45 * 1.003**i, pub, OPEN))
            continue
        rows.append((month(i), 100.0 * 1.003**i, pub, D(2002, 2, 28)))
        rows.append((month(i), 97.45 * 1.003**i, D(2002, 3, 1), OPEN))  # rebase ×0.9745 (INDPRO-like)
    return table(rows, "INDPRO")


def test_d2_log_yoy_rebase_invariant_and_naive_counterexample() -> None:
    r = _rebased_fixture()
    der = derive_vintages(r, "log_yoy")
    cal = nyse_sessions(D(2001, 1, 2), D(2002, 12, 31))
    lp = long_panel(der, cal, cal, ("INDPRO:log_yoy",), {"INDPRO:log_yoy": 100}, mode="realtime",
                    as_of=D(2002, 12, 31))
    vals = lp.filter(pl.col("date") >= D(2002, 1, 2))["value"].drop_nulls().to_numpy()
    np.testing.assert_allclose(vals, 12 * math.log(1.003), atol=1e-12)
    raw = long_panel(r, cal, cal, ("INDPRO",), {"INDPRO": 100}, mode="realtime", as_of=D(2002, 12, 31))
    rv = raw.filter(pl.col("date") == D(2002, 4, 1))
    ref = rv["ref_date"][0]
    old = visible_at(r, D(2001, 4, 30)).filter(pl.col("ref_date") == D(ref.year - 1, ref.month, 1))
    naive = math.log(rv["value"][0]) - math.log(old["value"][0])  # mixes two vintages
    assert abs(naive - 12 * math.log(1.003)) > 0.02


# --------------------------------------------------------------------------------- D3


def test_d3_censoring_reopens_and_ignores_future_rows() -> None:
    r = table([(month(0), 1.0, D(2000, 2, 1), D(2000, 6, 30)), (month(0), 2.0, D(2000, 7, 1), OPEN),
               (month(1), 3.0, D(2000, 3, 1), OPEN)])
    c = censor_realtime_end(r, D(2000, 5, 1))
    assert c.height == 2 and (c["realtime_end"] == OPEN).all()
    for k in (D(2000, 2, 15), D(2000, 4, 30)):
        cols = ["ref_date", "value", "realtime_start"]
        assert visible_at(c, k).select(cols).equals(visible_at(r, k).select(cols))
    r2 = pl.concat([r, table([(month(1), 99.0, D(2000, 5, 1), OPEN)])])
    assert censor_realtime_end(r2, D(2000, 5, 1)).equals(c)  # realtime_start = as_of > κ


# --------------------------------------------------------------------------------- D4


def test_d4_null_inputs_and_min_count_boundaries() -> None:
    rows = [(month(i), None if i in (10, 22) else 4.0 + 0.1 * i, D(2003, 1, 1), OPEN) for i in range(30)]
    der = derive_vintages(table(rows), "log_yoy")
    v = dict(zip(der["ref_date"].to_list(), der["value"].to_list(), strict=True))
    assert v[month(10)] is None and v[month(22)] is None and v[month(23)] is not None
    ma = dict(zip(*derive_vintages(table(rows), "ma3")[["ref_date", "value"]].to_dict(as_series=False).values(),
                  strict=True))
    assert ma[month(11)] == pytest.approx((5.1 + 4.9) / 2)  # 2 of 3 pass
    assert ma[month(10)] is None  # anchor null
    sparse = [(month(i), 1.0 + i if i % 3 == 0 else None, D(2003, 1, 1), OPEN) for i in range(30)]
    assert derive_vintages(table(sparse), "ma3")["value"].drop_nulls().len() == 0  # 1 of 3 fails
    sg = derive_vintages(table(rows), "sahm_gap")
    sgm = dict(zip(sg["ref_date"].to_list(), sg["value"].to_list(), strict=True))
    assert sgm[month(13)] is not None  # lags 1..12 cover 12 past ma3 values
    assert sgm[month(0)] is None


def test_d4_sahm_twelve_month_min_count_boundary() -> None:
    """Past ma3 at lags 1..12 of ref 30 are anchored at months 29..18. Nulling months
    18..20 fails lags 12, 11, 10 (anchor) and 9 (1 of 3): 8 of 12 pass. Nulling 18..21
    also fails lag 8 (1 of 3): 7 of 12 ⇒ null."""
    def gap_with(last_null: int) -> float | None:
        rows = [(month(i), None if 18 <= i <= last_null else 5.0 + 0.01 * i, D(2004, 1, 1), OPEN)
                for i in range(40)]
        der = derive_vintages(table(rows), "sahm_gap")
        return dict(zip(der["ref_date"].to_list(), der["value"].to_list(), strict=True))[month(30)]

    assert gap_with(20) is not None
    assert gap_with(21) is None


# --------------------------------------------------------------------------------- D6


def test_d6_lag_assumed_or_propagation() -> None:
    rows = [(month(i), 1.0 + i, D(2003, 1, 1), OPEN, i == 3) for i in range(20)]
    der = derive_vintages(table(rows), "log_yoy")
    flags = dict(zip(der["ref_date"].to_list(), der["is_lag_assumed"].to_list(), strict=True))
    assert flags[month(15)] is True and flags[month(3)] is True and flags[month(16)] is False


# ------------------------------------------------------------------- features (pure)


CAL = nyse_sessions(D(2014, 1, 2), D(2027, 2, 26))
STALE = {"INDPRO": 70, "UNRATE": 70, "CPIAUCSL": 70, "T10Y2Y": 10, "DGS10": 10, "BAA10Y": 10,
         "VIXCLS": 10, "NFCI": 15}


def synthetic_rows(shutdown: bool = True) -> pl.DataFrame:
    """Monthly macro published ~mid next month; daily series published next session.

    ``shutdown``: Oct-2025 CPI/UNRATE released as null on 2025-12-16/18; Sep-2025 UNRATE
    released late on 2025-11-20 (Spec 03 production pattern).
    """
    out = []
    months = pl.date_range(D(2014, 1, 1), D(2026, 11, 1), "1mo", eager=True).to_list()
    for sid, base in (("INDPRO", 100.0), ("UNRATE", 4.0), ("CPIAUCSL", 250.0)):
        for i, m in enumerate(months):  # monthly fixture (test data)
            pub = (m + dt.timedelta(days=45)).replace(day=12)
            val: float | None = base * (1.002**i) if sid != "UNRATE" else base + 0.3 * math.sin(i / 7)
            if shutdown and sid in ("CPIAUCSL", "UNRATE") and m == D(2025, 10, 1):
                val, pub = None, D(2025, 12, 16 if sid == "UNRATE" else 18)
            if shutdown and sid == "UNRATE" and m == D(2025, 9, 1):
                pub = D(2025, 11, 20)
            if shutdown and m == D(2025, 9, 1) and sid != "UNRATE":
                pub = D(2025, 10, 24)
            out.append({"series_id": sid, "ref_date": m, "value": val, "realtime_start": pub,
                        "realtime_end": OPEN, "is_lag_assumed": False})
    days = CAL.filter(CAL <= D(2026, 12, 8)).to_list()
    rng = np.random.default_rng(0)
    for sid, lvl in (("T10Y2Y", 0.005), ("DGS10", 0.03), ("BAA10Y", 0.018), ("VIXCLS", 18.0)):
        noise = rng.normal(scale=0.02, size=len(days))
        vals = lvl * np.exp(np.cumsum(noise) * 0.1)
        out += [{"series_id": sid, "ref_date": d, "value": float(v), "realtime_start": d + dt.timedelta(days=1),
                 "realtime_end": OPEN, "is_lag_assumed": d < D(2015, 1, 1)} for d, v in zip(days, vals, strict=True)]
    fridays = [d for d in days if d.weekday() == 4]
    out += [{"series_id": "NFCI", "ref_date": d, "value": -0.5 + 0.01 * i, "realtime_start": d + dt.timedelta(days=5),
             "realtime_end": OPEN, "is_lag_assumed": False} for i, d in enumerate(fridays)]
    return pl.DataFrame(out, schema=VINTAGE_SCHEMA)


def features_at(rows: pl.DataFrame, as_of: dt.date):
    c = censor_realtime_end(rows, as_of)
    cal = CAL
    taus, partial = regime_dates_from_calendar(cal, D(2016, 1, 31), as_of)
    return build_features(c, cal, STALE, taus, FeatureSetSpec(), as_of=as_of, partial_last=partial)


ROWS = synthetic_rows()


def test_f6_prefix_invariance_realtime() -> None:
    full = features_at(ROWS, D(2026, 12, 9))
    for t in (D(2020, 3, 31), D(2025, 10, 31), D(2025, 11, 28), D(2026, 1, 30)):
        part = features_at(ROWS, t)
        n = part.n
        assert np.array_equal(part.dates, full.dates[:n])
        unflag = ~(part.is_lag_assumed | full.is_lag_assumed[:n])
        np.testing.assert_array_equal(np.where(unflag, part.values, 0.0), np.where(unflag, full.values[:n], 0.0))


def test_d5_late_release_invisible_then_visible() -> None:
    fmx = features_at(ROWS, D(2026, 1, 30))
    j_oct = int(np.flatnonzero(fmx.dates == np.datetime64("2025-10-31"))[0])
    unemp = fmx.columns.index("unemp_gap")
    # Sep-2025 UNRATE (published 2025-11-20) is invisible at 2025-10-31: Aug value carried
    fm_oct = features_at(ROWS, D(2025, 10, 31))
    assert fm_oct.values[-1, unemp] == fmx.values[j_oct, unemp]
    lp = derive_vintages(ROWS.filter(pl.col("series_id") == "UNRATE"), "sahm_gap")
    assert visible_at(lp, knowledge_date(D(2025, 10, 31))).filter(pl.col("ref_date") == D(2025, 9, 1)).height == 0
    assert visible_at(lp, knowledge_date(D(2025, 11, 28))).filter(pl.col("ref_date") == D(2025, 9, 1)).height == 1


def test_i3_shutdown_replay_runs_and_cpi_null_marginalized() -> None:
    for t in (D(2025, 10, 31), D(2025, 11, 28), D(2025, 12, 31), D(2026, 1, 30)):
        f = features_at(ROWS, t)
        assert f.values.shape[1] == 8 and not np.isinf(f.values).any()
    f = features_at(ROWS, D(2026, 12, 9))
    cpi = f.columns.index("cpi_yoy")
    j = int(np.flatnonzero(f.dates == np.datetime64("2026-11-30"))[0])
    # Oct-2026 CPI-YoY uses the null Oct-2025 base: never 0, never interpolated
    lp = derive_vintages(ROWS.filter(pl.col("series_id") == "CPIAUCSL"), "log_yoy")
    oct26 = visible_at(lp, knowledge_date(D(2026, 11, 30))).filter(pl.col("ref_date") == D(2026, 10, 1))
    assert oct26["value"][0] is None
    assert f.values[j, cpi] != 0.0


def test_f7_month_average_and_partial_month() -> None:
    f = features_at(ROWS, D(2026, 12, 9))
    assert f.partial_last and f.dates[-1] == np.datetime64("2026-12-09")
    vix = ROWS.filter((pl.col("series_id") == "VIXCLS") & (pl.col("ref_date") >= D(2026, 12, 1))
                      & (pl.col("realtime_start") <= D(2026, 12, 8)))
    sess = CAL.filter((CAL >= D(2026, 12, 1)) & (CAL <= D(2026, 12, 9)))
    known = vix.filter(pl.col("ref_date") <= D(2026, 12, 7))["value"].to_numpy()
    # each session sees the latest daily value published by its knowledge date
    assert sess.len() == 7 and known.shape[0] == 5
    assert np.isfinite(f.values[-1, f.columns.index("ln_vix")])


def test_dirty_features_raise_on_bad_inputs() -> None:
    with pytest.raises(ValueError, match="empty"):
        build_features(ROWS, CAL, STALE, [], FeatureSetSpec(), as_of=D(2020, 1, 31))
    with pytest.raises(ValueError, match="staleness"):
        build_features(ROWS, CAL, {}, [D(2020, 1, 31)], FeatureSetSpec(), as_of=D(2020, 1, 31))
    with pytest.raises(ValueError, match="after as_of"):
        build_features(ROWS, CAL, STALE, [D(2020, 2, 28)], FeatureSetSpec(), as_of=D(2020, 1, 31))
    assert set(SOURCE_SERIES) == set(STALE)
