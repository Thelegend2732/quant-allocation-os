"""Spec 11 §10.1: point-in-time raw OHLCV loader."""

from __future__ import annotations

import datetime as dt

import numpy as np
import pytest

from quant_os.core.errors import InsufficientDataError
from quant_os.data import OHLCVPanel, ingest_prices, load_ohlcv, load_returns
from quant_os.data.models import OHLCV_FIELDS
from tests.conftest import TICKERS, WINDOW

START, END = WINDOW
T = dt.date(2020, 6, 30)


@pytest.fixture
def loaded(fake_tiingo, provider, settings):
    ingest_prices(TICKERS, START, END, provider, settings=settings)
    return fake_tiingo


def test_shape_fields_and_raw_values(loaded, settings, sessions) -> None:
    p = load_ohlcv(["GLD", "SPY"], START, END, as_of=END, settings=settings)
    assert isinstance(p, OHLCVPanel) and p.fields == OHLCV_FIELDS
    assert p.values.shape == (len(OHLCV_FIELDS), sessions.len(), 2)
    np.testing.assert_allclose(p.field("close")[:, 0], loaded.data["GLD"]["close"].to_numpy(), rtol=1e-12)
    np.testing.assert_allclose(p.field("volume")[:, 1], loaded.data["SPY"]["volume"].to_numpy(), rtol=1e-12)
    assert np.all(p.field("dividend") >= 0) and np.all(p.field("split_factor") > 0)
    with pytest.raises(ValueError):
        p.values[0, 0, 0] = 1.0  # immutable


def test_total_return_identity_with_load_returns(loaded, settings) -> None:
    p = load_ohlcv(["EFA"], START, END, as_of=END, settings=settings)
    r = load_returns(["EFA"], START, END, kind="simple", as_of=END, settings=settings).values[:, 0]
    c, d, s = p.field("close")[:, 0], p.field("dividend")[:, 0], p.field("split_factor")[:, 0]
    np.testing.assert_allclose((c[1:] * s[1:] + d[1:]) / c[:-1] - 1, r[1:], rtol=1e-12)


def test_point_in_time_truncation(loaded, provider, settings) -> None:
    before = load_ohlcv(TICKERS, START, END, as_of=T, settings=settings)
    assert before.dates[-1] == np.datetime64(T)
    loaded.data["SPY"] = loaded.data["SPY"].with_columns((loaded.data["SPY"]["open"] * 1.1).alias("open"))
    ingest_prices(["SPY"], T + dt.timedelta(days=1), END, provider, settings=settings)
    after = load_ohlcv(TICKERS, START, END, as_of=T, settings=settings)
    np.testing.assert_array_equal(before.values, after.values)


def test_validation(loaded, settings) -> None:
    with pytest.raises(ValueError):
        load_ohlcv([], START, END, as_of=END, settings=settings)
    with pytest.raises(ValueError):
        load_ohlcv(["SPY", "SPY"], START, END, as_of=END, settings=settings)
    with pytest.raises(ValueError):
        load_ohlcv(["XXX"], START, END, as_of=END, settings=settings)
    with pytest.raises(ValueError):
        load_ohlcv(["SPY"], START, END, as_of=END, fields=("vwap",), settings=settings)
    with pytest.raises(ValueError):
        load_ohlcv(["SPY"], END, START, as_of=END, settings=settings)
    with pytest.raises(InsufficientDataError):
        load_ohlcv(["SPY"], dt.date(2019, 1, 5), dt.date(2019, 1, 6), as_of=END, settings=settings)
    sub = load_ohlcv(["SPY"], START, END, as_of=END, fields=("close", "open"), settings=settings)
    assert sub.fields == ("close", "open") and sub.values.shape[0] == 2
