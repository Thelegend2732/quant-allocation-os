"""Spec 11 §12.5: walk-forward selection (W1–W3)."""

from __future__ import annotations

import numpy as np
import pytest
from hypothesis import given
from hypothesis import settings as hsettings
from hypothesis import strategies as st

from quant_os.backtest.replay import WeightSchedule
from quant_os.backtest.selection import walk_forward_selection
from quant_os.core.errors import DataIntegrityError, InsufficientDataError

DATES = np.arange(np.datetime64("2015-01-01"), np.datetime64("2015-01-01") + 1200).astype("datetime64[D]")
DEC = DATES[20::21]
ASSETS = ("A", "B", "C")


def _trials(m: int, seed: int = 0) -> list[WeightSchedule]:
    rng = np.random.default_rng(seed)
    return [WeightSchedule(label=f"t{j}", dates=DEC, assets=ASSETS, weights=rng.dirichlet(np.ones(3), DEC.size))
            for j in range(m)]


def _rets(m: int, seed: int = 0) -> np.ndarray:
    return np.random.default_rng(seed).normal(0.0002, 0.01, (DATES.size, m))


@hsettings(max_examples=30, deadline=None)
@given(st.integers(0, 1000), st.integers(5, 50))
def test_w1_no_look_ahead(seed: int, k_cut: int) -> None:
    tr, x = _trials(5, seed), _rets(5, seed)
    labs = [s.label for s in tr]
    a = walk_forward_selection(labs, tr, x, DATES, lookback=252)
    cut = int(np.searchsorted(DATES, DEC[k_cut], side="right"))
    y = x.copy()
    y[cut:] = np.random.default_rng(seed + 1).normal(0.0, 0.05, y[cut:].shape)  # rewrite the future
    b = walk_forward_selection(labs, tr, y, DATES, lookback=252)
    m = a.schedule.dates <= DEC[k_cut]
    np.testing.assert_array_equal(a.chosen[m], b.chosen[m])
    np.testing.assert_array_equal(a.schedule.weights[m], b.schedule.weights[m])


def test_w2_single_and_dominant_trial() -> None:
    tr, x = _trials(1), _rets(1)
    one = walk_forward_selection(["t0"], tr, x, DATES, lookback=252)
    np.testing.assert_array_equal(one.schedule.weights, tr[0].weights[-one.schedule.dates.size:])
    tr4, x4 = _trials(4, 3), _rets(4, 3)
    x4[:, 2] += 0.002
    res = walk_forward_selection([s.label for s in tr4], tr4, x4, DATES, lookback=252)
    assert np.all(res.chosen == 2)
    # Warm-up: the first decision is the first t_k with a full lookback of returns dated ≤ t_k.
    assert res.schedule.dates[0] == DEC[np.searchsorted(DATES, DEC, side="right") >= 252][0]


def test_w3_schedule_valid_and_validation() -> None:
    tr, x = _trials(3), _rets(3)
    res = walk_forward_selection([s.label for s in tr], tr, x, DATES, lookback=126)
    assert np.allclose(res.schedule.weights.sum(1), 1.0) and np.all(res.schedule.weights >= 0)
    assert np.all(np.diff(res.schedule.dates) > np.timedelta64(0, "D"))
    with pytest.raises(InsufficientDataError):
        walk_forward_selection([s.label for s in tr], tr, x, DATES, lookback=5000)
    bad = x.copy()
    bad[3, 1] = np.nan
    with pytest.raises(DataIntegrityError):
        walk_forward_selection([s.label for s in tr], tr, bad, DATES)
    other = WeightSchedule(label="z", dates=DEC[1:], assets=ASSETS, weights=np.full((DEC.size - 1, 3), 1 / 3))
    with pytest.raises(ValueError):
        walk_forward_selection(["t0", "z"], [tr[0], other], x[:, :2], DATES)
