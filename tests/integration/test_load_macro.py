"""Point-in-time macro loaders through the DuckDB layer (Spec 03 §3, §6, §11; CLAUDE.md rule 3)."""

from __future__ import annotations

import datetime as dt
from pathlib import Path

import numpy as np
import pytest

from quant_os.core.constants import TRADING_DAYS
from quant_os.core.errors import InsufficientDataError
from quant_os.data import MacroPanel, ingest_fred, load_macro, load_macro_vintage, load_risk_free
from quant_os.data.settings import Settings
from tests.fred_fake import OPEN, FakeFred, daily_rows, monthly_revised_rows

D = dt.date

# CPI-like releases chosen for their weekday (Spec 03 §11):
RELEASES = {
    "2019-12-01": "2020-01-14",  # Tuesday
    "2020-01-01": "2020-02-12",  # Wednesday
    "2020-02-01": "2020-03-14",  # Saturday
    "2020-03-01": "2020-04-10",  # Good Friday (NYSE closed)
    "2020-04-01": "2020-05-12",  # Tuesday
    "2020-05-01": "2020-07-02",  # Thursday before the 2020-07-03 NYSE holiday
}


def cpi_rows() -> list[dict[str, str]]:
    return [
        {"date": ref, "value": f"{250 + i:.1f}", "realtime_start": rel, "realtime_end": OPEN}
        for i, (ref, rel) in enumerate(RELEASES.items())
    ]


def ingest(fake: FakeFred, provider, settings, ids) -> None:
    ingest_fred(ids, provider=provider, settings=settings)


def settings_at(path: Path) -> Settings:
    return Settings(_env_file=None, QOS_DATA_DIR=path)  # type: ignore[call-arg]


def cell(panel: MacroPanel, day: dt.date, col: int = 0) -> tuple[float, np.datetime64, int]:
    i = int(np.searchsorted(panel.dates, np.datetime64(day, "D")))
    assert panel.dates[i] == np.datetime64(day, "D"), f"{day} is not a session in the panel"
    return float(panel.values[i, col]), panel.ref_dates[i, col], int(panel.age_sessions[i, col])


@pytest.fixture
def releases(fake_fred, fred_provider, settings) -> Settings:
    fake_fred.rows["CPIAUCSL"] = cpi_rows()
    ingest(fake_fred, fred_provider, settings, ["CPIAUCSL"])
    return settings


@pytest.fixture
def revised(fake_fred, fred_provider, settings, sessions) -> Settings:
    fake_fred.rows["CPIAUCSL"] = monthly_revised_rows(D(2019, 1, 1), 20)
    fake_fred.rows["DTB3"] = daily_rows(sessions)
    ingest(fake_fred, fred_provider, settings, ["CPIAUCSL", "DTB3"])
    return settings


# ------------------------------------------------------------------ release timing
@pytest.mark.parametrize(
    ("release", "invisible_on", "visible_on"),
    [
        ("2020-02-12", D(2020, 2, 12), D(2020, 2, 13)),  # Wednesday -> Thursday
        ("2020-03-14", D(2020, 3, 13), D(2020, 3, 16)),  # Saturday -> Monday (Spec 01 §7.1 G1 case)
        ("2020-04-10", D(2020, 4, 9), D(2020, 4, 13)),   # NYSE holiday -> next session
        ("2020-07-02", D(2020, 7, 2), D(2020, 7, 6)),    # day before a holiday -> after it
    ],
)
def test_release_becomes_visible_at_first_session_after(releases, release, invisible_on, visible_on) -> None:
    ref = next(r for r, rel in RELEASES.items() if rel == release)
    panel = load_macro(["CPIAUCSL"], D(2020, 1, 2), D(2020, 7, 31), as_of=D(2020, 7, 31), mode="realtime",
                       settings=releases)
    _, ref_before, _ = cell(panel, invisible_on)
    value, ref_after, age = cell(panel, visible_on)
    assert ref_before < np.datetime64(ref, "D")
    assert ref_after == np.datetime64(ref, "D") and age == 0
    assert value == 250 + list(RELEASES).index(ref)


def test_as_of_cuts_knowledge_not_only_rows(releases) -> None:
    """as_of = release day: the release is unknown even on the last row of the panel."""
    panel = load_macro(["CPIAUCSL"], D(2020, 2, 3), D(2020, 3, 31), as_of=D(2020, 2, 12), mode="vintage",
                       settings=releases)
    assert panel.dates[-1] == np.datetime64("2020-02-12")
    assert panel.ref_dates[-1, 0] == np.datetime64("2019-12-01")
    assert load_macro_vintage("CPIAUCSL", as_of=D(2020, 2, 12), settings=releases)["ref_date"].max() == D(2019, 12, 1)
    assert load_macro_vintage("CPIAUCSL", as_of=D(2020, 2, 13), settings=releases)["ref_date"].max() == D(2020, 1, 1)


# ------------------------------------------------------------------ revisions
def test_vintage_returns_first_release_until_revision_is_known(revised) -> None:
    # 2019-01: first release 250.0 on 2019-02-12, revised to 250.5 on 2019-03-12.
    v = lambda as_of: load_macro_vintage("CPIAUCSL", as_of=as_of, settings=revised).row(0, named=True)  # noqa: E731
    assert v(D(2019, 3, 12))["value"] == 250.0  # revision released that day: not yet usable
    assert v(D(2019, 3, 13))["value"] == 250.5
    assert v(D(2019, 3, 13))["realtime_start"] == D(2019, 3, 12)
    assert load_macro_vintage("CPIAUCSL", as_of=D(2019, 2, 12), settings=revised).height == 0  # nothing yet


def test_modes_share_placement_and_differ_only_by_revisions(revised) -> None:
    kw = dict(start=D(2019, 4, 1), end=D(2020, 6, 30), as_of=D(2021, 1, 4), settings=revised)
    rt = load_macro(["CPIAUCSL"], mode="realtime", **kw)
    vi = load_macro(["CPIAUCSL"], mode="vintage", **kw)
    np.testing.assert_array_equal(rt.ref_dates, vi.ref_dates)
    np.testing.assert_array_equal(rt.age_sessions, vi.age_sessions)
    np.testing.assert_allclose(vi.values - rt.values, 0.5, atol=1e-9)  # realtime = first releases
    assert rt.mode == "realtime" and vi.mode == "vintage"


# ------------------------------------------------------------------ look-ahead guard
@pytest.mark.parametrize("mode", ["realtime", "vintage"])
@pytest.mark.parametrize("as_of", [D(2019, 6, 14), D(2020, 2, 3), D(2020, 3, 12)])
def test_data_released_on_or_after_as_of_is_inert(fake_fred, fred_provider, tmp_path, sessions, mode, as_of) -> None:
    """Spec 00 §7 / CLAUDE.md rule 3: change everything released at or after as_of; nothing moves.

    Scope (Spec 03 §3.3 / Rev 1 proposal): holds for every observation whose first
    *archived* vintage precedes as_of. Backfilled observations are covered separately
    by ``test_backfill_is_the_only_hindsight_channel``.
    """
    base = monthly_revised_rows(D(2019, 1, 1), 20)
    fake_fred.rows["CPIAUCSL"] = base
    fake_fred.rows["DTB3"] = daily_rows(sessions)
    a = settings_at(tmp_path / "a")
    ingest(fake_fred, fred_provider, a, ["CPIAUCSL", "DTB3"])

    cut = as_of.isoformat()
    perturbed = [{**r, "value": f"{float(r['value']) * 3 + 7:.3f}"} if r["realtime_start"] >= cut else r for r in base]
    fake_fred.rows["CPIAUCSL"] = perturbed
    fake_fred.rows["DTB3"] = [
        {**r, "value": "9.9999"} if r["realtime_start"] >= cut else r for r in daily_rows(sessions)
    ]
    b = settings_at(tmp_path / "b")
    ingest(fake_fred, fred_provider, b, ["CPIAUCSL", "DTB3"])

    kw = dict(start=D(2019, 1, 2), end=D(2020, 12, 31), as_of=as_of, mode=mode)
    pa = load_macro(["CPIAUCSL", "DTB3"], settings=a, **kw)
    pb = load_macro(["CPIAUCSL", "DTB3"], settings=b, **kw)
    np.testing.assert_array_equal(pa.values, pb.values)
    np.testing.assert_array_equal(pa.ref_dates, pb.ref_dates)
    np.testing.assert_array_equal(pa.age_sessions, pb.age_sessions)
    assert load_macro_vintage("CPIAUCSL", as_of=as_of, settings=a).equals(
        load_macro_vintage("CPIAUCSL", as_of=as_of, settings=b)
    )


def test_backfill_is_the_only_hindsight_channel(fake_fred, fred_provider, tmp_path, sessions) -> None:
    """An old observation first archived at or after as_of gets a synthetic row placed
    before as_of (Spec 03 §3.3, accepted in Q4). Its cells are always flagged."""
    as_of = D(2020, 2, 3)
    fake_fred.rows["CPIAUCSL"] = monthly_revised_rows(D(2019, 1, 1), 20)
    a = settings_at(tmp_path / "a")
    ingest(fake_fred, fred_provider, a, ["CPIAUCSL"])
    fake_fred.rows["CPIAUCSL"].append(
        {"date": "2018-06-01", "value": "1.0", "realtime_start": as_of.isoformat(), "realtime_end": OPEN}
    )
    b = settings_at(tmp_path / "b")
    ingest(fake_fred, fred_provider, b, ["CPIAUCSL"])
    kw = dict(start=D(2018, 8, 1), end=D(2018, 12, 31), as_of=as_of, mode="realtime")
    pa = load_macro(["CPIAUCSL"], settings=a, **kw)
    pb = load_macro(["CPIAUCSL"], settings=b, **kw)
    changed = ~(np.isnan(pa.values) & np.isnan(pb.values)) & (pa.values != pb.values)
    assert changed.any()  # the archive published on as_of leaks into 2018 rows ...
    assert pb.is_lag_assumed[changed].all()  # ... but only through flagged cells


def test_backfilled_cells_are_flagged(fake_fred, fred_provider, settings) -> None:
    """Observations older than the archive use the assumed lag and carry is_lag_assumed (§3.3)."""
    fake_fred.rows["CPIAUCSL"] = [
        {**r, "realtime_start": "2021-06-01"} for r in monthly_revised_rows(D(2019, 1, 1), 6) if r["realtime_end"] == OPEN
    ]
    ingest(fake_fred, fred_provider, settings, ["CPIAUCSL"])
    panel = load_macro(["CPIAUCSL"], D(2019, 3, 1), D(2019, 12, 31), as_of=D(2020, 1, 2), mode="realtime",
                       settings=settings)
    # 2019-01 is visible from the first session after 2019-01-31 + 45 days = 2019-03-17
    value, ref, _ = cell(panel, D(2019, 3, 18))
    assert ref == np.datetime64("2019-01-01") and value == 250.5
    known = ~np.isnat(panel.ref_dates[:, 0])
    assert panel.is_lag_assumed[known, 0].all()
    assert not panel.is_lag_assumed[~known, 0].any()


# ------------------------------------------------------------------ dirty data / shapes
def test_panel_shape_order_types_and_immutability(revised, sessions) -> None:
    p = load_macro(["DTB3", "CPIAUCSL"], D(2020, 1, 1), D(2020, 12, 31), as_of=D(2020, 6, 30), mode="realtime",
                   settings=revised)
    window = sessions.filter(sessions.is_between(D(2020, 1, 1), D(2020, 6, 30)))
    assert p.columns == ("DTB3", "CPIAUCSL") and p.values.shape == (window.len(), 2)
    assert p.dates[-1] == np.datetime64("2020-06-30")  # truncated at as_of
    assert p.values.dtype == np.float64 and p.age_sessions.dtype == np.int64 and p.is_lag_assumed.dtype == bool
    with pytest.raises(ValueError):
        p.values[0, 0] = 1.0


def test_leading_nans_before_first_release(revised) -> None:
    p = load_macro(["CPIAUCSL"], D(2019, 1, 2), D(2019, 3, 29), as_of=D(2019, 12, 31), mode="realtime", settings=revised)
    first = int(np.argmax(~np.isnan(p.values[:, 0])))
    assert p.dates[first] == np.datetime64("2019-02-13")  # 2019-01 released Tue 2019-02-12
    assert np.isnan(p.values[:first, 0]).all() and (p.age_sessions[:first, 0] == -1).all()
    assert np.isnat(p.ref_dates[:first, 0]).all()


def test_series_that_stops_goes_stale(fake_fred, fred_provider, settings, sessions) -> None:
    head = sessions.filter(sessions <= D(2019, 6, 28))
    fake_fred.rows["DTB3"] = daily_rows(head, [2.0] * head.len())  # constant series, then nothing
    ingest(fake_fred, fred_provider, settings, ["DTB3"])
    p = load_macro(["DTB3"], D(2019, 6, 24), D(2019, 7, 31), as_of=D(2019, 7, 31), mode="realtime", settings=settings)
    ages = p.age_sessions[:, 0]
    assert np.all(p.values[ages <= 5, 0] == 0.02)  # Spec 03 §4.2: DTB3 max_staleness = 5
    assert np.isnan(p.values[ages > 5, 0]).all() and (ages > 5).any()


def test_invalid_requests(revised) -> None:
    kw = dict(as_of=D(2020, 6, 30), mode="realtime", settings=revised)
    with pytest.raises(ValueError, match="empty"):
        load_macro([], D(2020, 1, 1), D(2020, 2, 1), **kw)
    with pytest.raises(ValueError, match="duplicate"):
        load_macro(["DTB3", "dtb3"], D(2020, 1, 1), D(2020, 2, 1), **kw)
    with pytest.raises(ValueError, match="unknown"):
        load_macro(["DTB3", "BAMLH0A0HYM2"], D(2020, 1, 1), D(2020, 2, 1), **kw)
    with pytest.raises(ValueError, match="after"):
        load_macro(["DTB3"], D(2020, 2, 1), D(2020, 1, 1), **kw)
    with pytest.raises(ValueError, match="mode"):
        load_macro(["DTB3"], D(2020, 1, 1), D(2020, 2, 1), as_of=D(2020, 6, 30), mode="latest", settings=revised)  # type: ignore[arg-type]
    with pytest.raises(InsufficientDataError):
        load_macro(["DTB3"], D(2020, 7, 1), D(2020, 7, 31), **kw)  # window entirely after as_of
    with pytest.raises(TypeError):
        load_macro(["DTB3"], D(2020, 1, 1), D(2020, 2, 1), mode="realtime", settings=revised)  # type: ignore[call-arg]


def test_missing_database_is_reported(tmp_path) -> None:
    with pytest.raises(FileNotFoundError):
        load_macro(["DTB3"], D(2020, 1, 1), D(2020, 2, 1), as_of=D(2020, 6, 30), mode="realtime",
                   settings=settings_at(tmp_path))


# ------------------------------------------------------------------ risk-free
def test_risk_free_matches_spec00_formula(revised) -> None:
    kw = dict(as_of=D(2020, 6, 30), settings=revised)
    rf = load_risk_free(D(2020, 1, 2), D(2020, 6, 30), **kw)
    y = load_macro(["DTB3"], D(2020, 1, 2), D(2020, 6, 30), mode="realtime", **kw).values[:, 0]
    # rtol 1e-9 (Spec 00 §5 allows a justified looser tolerance): the implementation uses
    # expm1(log1p(y)/252), the naive power form below loses ~1e-10 relative to cancellation.
    np.testing.assert_allclose(rf.values, (1 + y) ** (1 / TRADING_DAYS) - 1, rtol=1e-9)
    assert rf.dates.shape == rf.values.shape and not np.isnan(rf.values).any()
