"""Mathematical properties of return transforms and total-return construction.

Spec 00 §3, §4.2, §7 and Spec 01 §3.1, §10.
"""

from __future__ import annotations

import datetime as dt

import numpy as np
import polars as pl
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from hypothesis.extra.numpy import arrays

from quant_os.core.constants import ATOL, MAX_FFILL_DAYS
from quant_os.core.returns import (
    log_to_simple,
    simple_to_log,
    total_return_frame,
    vendor_convention_return,
)

DAYS = pl.Series("date", [dt.date(2021, 1, 1) + dt.timedelta(days=i) for i in range(400)])

simple_returns = arrays(
    np.float64,
    st.integers(1, 300),
    elements=st.floats(-0.99, 10.0, allow_nan=False, allow_infinity=False),
)
positive_prices = arrays(
    np.float64,
    st.integers(2, 300),
    elements=st.floats(0.01, 1e5, allow_nan=False, allow_infinity=False),
)


def _obs(close: np.ndarray, dividend: np.ndarray | None = None, split: np.ndarray | None = None,
         asset: str = "A", days: pl.Series = DAYS) -> pl.DataFrame:
    n = close.shape[0]
    return pl.DataFrame(
        {
            "date": days[:n],
            "asset_id": [asset] * n,
            "close": close,
            "dividend": dividend if dividend is not None else np.zeros(n),
            "split_factor": split if split is not None else np.ones(n),
        }
    )


def _ret(frame: pl.DataFrame, col: str = "simple_return") -> np.ndarray:
    return frame.sort("asset_id", "date")[col].to_numpy().astype(np.float64)


# ---------------------------------------------------------------- conversions
@given(simple_returns)
def test_simple_log_round_trip(R: np.ndarray) -> None:
    np.testing.assert_allclose(log_to_simple(simple_to_log(R)), R, rtol=1e-12, atol=1e-12)


@given(simple_returns)
def test_log_returns_aggregate_over_time(R: np.ndarray) -> None:
    compounded = np.prod(1.0 + R) - 1.0
    via_log = log_to_simple(np.sum(simple_to_log(R)))
    np.testing.assert_allclose(via_log, compounded, rtol=1e-9, atol=ATOL)


def test_simple_to_log_rejects_total_loss_and_keeps_nan() -> None:
    with pytest.raises(ValueError):
        simple_to_log(np.array([0.1, -1.0]))
    out = simple_to_log(np.array([np.nan, 0.0]))
    assert np.isnan(out[0]) and out[1] == 0.0


# ------------------------------------------------------- total-return frame
@given(positive_prices)
def test_no_dividend_no_split_is_price_return(close: np.ndarray) -> None:
    R = _ret(total_return_frame(_obs(close), DAYS))
    assert np.isnan(R[0])
    np.testing.assert_allclose(R[1:], close[1:] / close[:-1] - 1.0, rtol=1e-12, atol=ATOL)


@given(positive_prices, st.floats(0.01, 1e3))
def test_scale_invariance(close: np.ndarray, k: float) -> None:
    div = np.where(np.arange(close.shape[0]) % 7 == 3, 0.01 * close, 0.0)
    a = _ret(total_return_frame(_obs(close, div), DAYS))
    b = _ret(total_return_frame(_obs(close * k, div * k), DAYS))
    np.testing.assert_allclose(a, b, rtol=1e-9, atol=ATOL, equal_nan=True)


@given(
    positive_prices,
    st.sampled_from([2.0, 3.0, 4.0, 1.5, 0.5, 1 / 3, 10.0]),
    st.integers(1, 299),
)
def test_split_preserves_economic_return(close: np.ndarray, ratio: float, at: int) -> None:
    at = min(at, close.shape[0] - 1)
    split = np.ones(close.shape[0])
    split[at] = ratio
    raw_close = close / np.cumprod(split)  # vendor quotes post-split prices
    economic = _ret(total_return_frame(_obs(close), DAYS))
    with_split = _ret(total_return_frame(_obs(raw_close, split=split), DAYS))
    np.testing.assert_allclose(with_split, economic, rtol=1e-9, atol=ATOL, equal_nan=True)


def test_dividend_reinvested_at_close_of_ex_date() -> None:
    close = np.array([100.0, 99.0, 101.0])
    div = np.array([0.0, 2.0, 0.0])
    R = _ret(total_return_frame(_obs(close, div), DAYS))
    np.testing.assert_allclose(R[1:], [(99.0 + 2.0) / 100.0 - 1.0, 101.0 / 99.0 - 1.0], rtol=1e-12)


@given(positive_prices)
def test_tr_index_compounds_simple_returns(close: np.ndarray) -> None:
    frame = total_return_frame(_obs(close), DAYS)
    tr = _ret(frame, "tr_index")
    R = np.nan_to_num(_ret(frame))
    assert tr[0] == pytest.approx(100.0)
    np.testing.assert_allclose(tr, 100.0 * np.cumprod(1.0 + R), rtol=1e-9)


@settings(max_examples=50)
@given(positive_prices)
def test_log_and_simple_columns_consistent(close: np.ndarray) -> None:
    frame = total_return_frame(_obs(close), DAYS)
    np.testing.assert_allclose(
        _ret(frame, "log_return"), np.log1p(_ret(frame)), rtol=1e-12, atol=ATOL, equal_nan=True
    )


def test_vendor_convention_matches_crsp_back_adjustment() -> None:
    close = np.array([100.0, 99.0, 50.0, 51.0])
    div = np.array([0.0, 1.0, 0.0, 0.0])
    split = np.array([1.0, 1.0, 2.0, 1.0])
    prev = np.r_[np.nan, close[:-1]]
    f = np.r_[1.0, (1 - div[1:] / prev[1:]) / split[1:]]
    adj = close * np.r_[np.cumprod(f[::-1])[::-1][1:], 1.0]
    df = pl.DataFrame({"c": close, "d": div, "s": split}).with_columns(
        vendor_convention_return(pl.col("c"), pl.col("c").shift(1), pl.col("d"), pl.col("s")).alias("v")
    )
    np.testing.assert_allclose(df["v"].to_numpy()[1:], adj[1:] / adj[:-1] - 1.0, rtol=1e-12)


# ------------------------------------------------------ missing-data policy
def _gappy(close: list[float | None]) -> pl.DataFrame:
    frame = _obs(np.array([np.nan if c is None else c for c in close]))
    return frame.filter(pl.col("close").is_not_nan())


@pytest.mark.parametrize("gap", range(1, MAX_FFILL_DAYS + 1))
def test_interior_gap_up_to_limit_is_forward_filled(gap: int) -> None:
    close = [100.0, 101.0] + [None] * gap + [103.0]
    frame = total_return_frame(_gappy(close), DAYS).sort("date")
    R = frame["simple_return"].to_numpy()
    assert frame["is_ffilled"].to_list() == [False, False] + [True] * gap + [False]
    np.testing.assert_array_equal(R[2 : 2 + gap], 0.0)
    assert R[-1] == pytest.approx(103.0 / 101.0 - 1.0)


@pytest.mark.parametrize("gap", [MAX_FFILL_DAYS + 1, MAX_FFILL_DAYS + 2, 30])
def test_long_gap_stays_null_in_full(gap: int) -> None:
    close = [100.0, 101.0] + [None] * gap + [103.0, 104.0]
    frame = total_return_frame(_gappy(close), DAYS).sort("date")
    R = frame["simple_return"].to_numpy().astype(np.float64)
    assert not frame["is_ffilled"].any()
    assert np.isnan(R[2 : 2 + gap]).all()
    assert np.isnan(R[2 + gap])  # first print after an unfilled gap: no return
    assert R[-1] == pytest.approx(104.0 / 103.0 - 1.0)


def test_leading_and_trailing_nulls_never_filled() -> None:
    late = _obs(np.array([10.0, 11.0, 12.0]), asset="LATE", days=DAYS[5:8])
    early = _obs(np.array([1.0, 1.1, 1.2, 1.3, 1.4, 1.5, 1.6, 1.7, 1.8, 1.9]), asset="EARLY")
    frame = total_return_frame(pl.concat([early, late]), DAYS).filter(pl.col("asset_id") == "LATE")
    frame = frame.sort("date")
    assert frame.height == 10
    assert frame["tr_index"].to_list()[:5] == [None] * 5  # before listing
    assert frame["tr_index"].to_list()[8:] == [None] * 2  # after last print
    assert not frame["is_ffilled"].any()


def test_dates_off_calendar_are_ignored_and_empty_input() -> None:
    frame = total_return_frame(_obs(np.array([1.0, 2.0, 3.0])), DAYS.gather([0, 2]))
    assert frame["date"].to_list() == [DAYS[0], DAYS[2]]
    assert frame["simple_return"][1] == pytest.approx(2.0)
    empty = total_return_frame(_obs(np.array([1.0]))[:0], DAYS)
    assert empty.height == 0 and empty.columns[0] == "date"
