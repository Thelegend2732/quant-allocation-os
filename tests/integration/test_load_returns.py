"""Point-in-time loader (Spec 01 §8, §10; CLAUDE.md rule 3)."""

from __future__ import annotations

import datetime as dt

import numpy as np
import polars as pl
import pytest
from hypothesis import HealthCheck, given, settings as hsettings
from hypothesis import strategies as st

from quant_os.core.errors import InsufficientDataError
from quant_os.data import ReturnPanel, ingest_prices, load_returns
from quant_os.data.settings import Settings
from tests.conftest import TICKERS, WINDOW, make_payload

START, END = WINDOW
T = dt.date(2020, 6, 30)


@pytest.fixture
def loaded(fake_tiingo, provider, settings):
    ingest_prices(TICKERS, START, END, provider, settings=settings)
    return fake_tiingo


def test_panel_shape_order_and_types(loaded, settings, sessions) -> None:
    cols = ("VNQ", "SPY", "GLD")
    panel = load_returns(cols, START, END, kind="log", settings=settings)
    assert isinstance(panel, ReturnPanel)
    assert panel.columns == cols
    assert panel.values.shape == (sessions.len(), 3) and panel.values.dtype == np.float64
    np.testing.assert_array_equal(panel.dates, sessions.to_numpy().astype("datetime64[D]"))
    assert np.isnan(panel.values[0]).all()  # no return on the first observation
    assert not np.isnan(panel.values[1:]).any()
    with pytest.raises(ValueError):
        panel.values[1, 1] = 0.0  # immutable


def test_log_and_simple_kinds_are_consistent(loaded, settings) -> None:
    log = load_returns(["SPY", "TLT"], START, END, kind="log", settings=settings)
    simple = load_returns(["SPY", "TLT"], START, END, kind="simple", settings=settings)
    np.testing.assert_allclose(np.expm1(log.values), simple.values, rtol=1e-12, equal_nan=True)


def test_matches_vendor_close_for_single_asset(loaded, settings) -> None:
    p = loaded.data["GLD"]
    c, d = p["close"].to_numpy(), p["divCash"].to_numpy()
    panel = load_returns(["GLD"], START, END, kind="simple", settings=settings)
    np.testing.assert_allclose(panel.values[1:, 0], (c[1:] + d[1:]) / c[:-1] - 1.0, rtol=1e-12)


def test_as_of_truncates_window(loaded, settings) -> None:
    panel = load_returns(["SPY"], START, END, kind="log", as_of=T, settings=settings)
    assert panel.dates[-1] == np.datetime64(T)


def test_future_revisions_do_not_change_the_past(loaded, provider, settings, sessions) -> None:
    before = load_returns(TICKERS, START, END, kind="log", as_of=T, settings=settings)
    latest_before = load_returns(TICKERS, START, END, kind="log", settings=settings)
    # Vendor rewrites every price after T (consistent payload, new random path).
    for i, t in enumerate(TICKERS):
        loaded.data[t] = make_payload(sessions, seed=i, start_price=50.0 + 25 * i, perturb_after=T)
    ingest_prices(TICKERS, START, END, provider, settings=settings)
    after = load_returns(TICKERS, START, END, kind="log", as_of=T, settings=settings)
    latest_after = load_returns(TICKERS, START, END, kind="log", settings=settings)
    np.testing.assert_array_equal(before.values, after.values)
    cut = int(np.searchsorted(latest_after.dates, np.datetime64(T), side="right"))
    np.testing.assert_array_equal(latest_before.values[:cut], latest_after.values[:cut])
    assert not np.allclose(latest_before.values[cut + 1 :], latest_after.values[cut + 1 :])


def test_forward_fill_decision_uses_only_data_up_to_as_of(fake_tiingo, provider, settings, sessions) -> None:
    s = sessions.to_list()
    i = s.index(T)
    gap = [d.isoformat() for d in s[i - 1 : i + 1]]  # T-1 and T missing, T+1 present
    fake_tiingo.data["SPY"] = fake_tiingo.data["SPY"].filter(~pl.col("date").str.slice(0, 10).is_in(gap))
    ingest_prices(["SPY"], START, END, provider, settings=settings)
    latest = load_returns(["SPY"], START, END, kind="simple", settings=settings)
    pit = load_returns(["SPY"], START, END, kind="simple", as_of=T, settings=settings)
    # With hindsight the 2-day gap is interior -> filled with 0.
    np.testing.assert_array_equal(latest.values[i - 1 : i + 1, 0], 0.0)
    # As of T the gap is trailing -> unknown, never filled.
    assert np.isnan(pit.values[i - 1 : i + 1, 0]).all()


@hsettings(max_examples=15, deadline=None, suppress_health_check=[HealthCheck.function_scoped_fixture])
@given(offset=st.integers(5, 480))
def test_as_of_equals_latest_truncated_without_gaps(loaded, settings, sessions, offset) -> None:
    as_of = sessions[offset]
    pit = load_returns(TICKERS, START, END, kind="log", as_of=as_of, settings=settings)
    latest = load_returns(TICKERS, START, as_of, kind="log", settings=settings)
    np.testing.assert_array_equal(pit.dates, latest.dates)
    np.testing.assert_allclose(pit.values, latest.values, rtol=0, atol=0, equal_nan=True)


def test_window_before_listing_is_all_nan(fake_tiingo, provider, settings, sessions) -> None:
    fake_tiingo.data["VNQ"] = make_payload(sessions.filter(sessions >= sessions[300]), seed=7)
    ingest_prices(TICKERS, START, END, provider, settings=settings)
    panel = load_returns(["SPY", "VNQ"], START, END, kind="log", settings=settings)
    assert np.isnan(panel.values[:301, 1]).all()
    assert not np.isnan(panel.values[301:, 1]).any()
    assert not np.isnan(panel.values[1:, 0]).any()


def test_registered_asset_without_data_is_all_nan(fake_tiingo, provider, settings) -> None:
    ingest_prices(["SPY"], START, END, provider, settings=settings)
    panel = load_returns(["SPY", "EFA"], START, END, kind="log", settings=settings)
    assert np.isnan(panel.values[:, 1]).all()


def test_invalid_requests(loaded, settings) -> None:
    with pytest.raises(ValueError, match="unknown"):
        load_returns(["SPY", "XYZ"], START, END, kind="log", settings=settings)
    with pytest.raises(ValueError, match="duplicate"):
        load_returns(["SPY", "spy"], START, END, kind="log", settings=settings)
    with pytest.raises(ValueError, match="after"):
        load_returns(["SPY"], END, START, kind="log", settings=settings)
    with pytest.raises(ValueError, match="empty"):
        load_returns([], START, END, kind="log", settings=settings)
    with pytest.raises(ValueError, match="kind"):
        load_returns(["SPY"], START, END, kind="pct", settings=settings)  # type: ignore[arg-type]
    with pytest.raises(InsufficientDataError):
        load_returns(["SPY"], dt.date(2020, 7, 4), dt.date(2020, 7, 5), kind="log", settings=settings)
    with pytest.raises(InsufficientDataError):
        load_returns(["SPY"], dt.date(2020, 7, 1), END, kind="log", as_of=dt.date(2020, 6, 1), settings=settings)


def test_missing_database_is_reported(tmp_path) -> None:
    cfg = Settings(_env_file=None, QOS_DATA_DIR=tmp_path)  # type: ignore[call-arg]
    with pytest.raises(FileNotFoundError, match="ingestion"):
        load_returns(["SPY"], START, END, kind="log", settings=cfg)
