"""Spec 10 §12.1–12.2: replay look-ahead (L1, L2, L4), weights (W1), returns consistency (R1–R5, R7)."""

from __future__ import annotations

import numpy as np
import pytest
from hypothesis import given
from hypothesis import settings as hsettings
from hypothesis import strategies as st

from quant_os.backtest.costs import break_even_cost
from quant_os.backtest.replay import WeightSchedule, replay, replay_oracle
from quant_os.core.constants import BPS
from quant_os.core.errors import DataIntegrityError, InsufficientDataError

SESS = np.arange(np.datetime64("2020-01-01"), np.datetime64("2020-01-01") + 400).astype("datetime64[D]")


def _returns(t: int, n: int, seed: int = 0, vol: float = 0.01) -> np.ndarray:
    return np.random.default_rng(seed).normal(0.0003, vol, size=(t, n))


def _schedule(k: int, n: int, seed: int = 1, every: int = 21, label: str = "s") -> WeightSchedule:
    rng = np.random.default_rng(seed)
    w = rng.dirichlet(np.ones(n), size=k)
    return WeightSchedule(label=label, dates=SESS[5 + every * np.arange(k)], assets=tuple(f"A{i}" for i in range(n)),
                          weights=w)


# ---------------------------------------------------------------- W1 weights
@hsettings(max_examples=40, deadline=None)
@given(st.integers(1, 6), st.integers(1, 5), st.integers(0, 10_000))
def test_w1_target_and_drift_weights_on_simplex(n: int, k: int, seed: int) -> None:
    sch = _schedule(k, n, seed)
    res = replay(sch, SESS[:200], _returns(200, n, seed), keep_drift=True)
    assert np.allclose(res.drift_weights.sum(1), 1.0, atol=1e-12)
    assert np.all(res.drift_weights >= 0.0)


@pytest.mark.parametrize("bad", [
    np.array([[0.5, 0.6]]), np.array([[1.2, -0.2]]), np.array([[np.nan, 1.0]]), np.array([[0.5, 0.5 + 2e-8]])])
def test_w1_schedule_rejects_invalid_weights(bad: np.ndarray) -> None:
    with pytest.raises(ValueError):
        WeightSchedule(label="x", dates=SESS[:1], assets=("A", "B"), weights=bad)


def test_w1_schedule_rejects_unsorted_dates_and_shape() -> None:
    with pytest.raises(ValueError):
        WeightSchedule(label="x", dates=SESS[[3, 1]], assets=("A",), weights=np.ones((2, 1)))
    with pytest.raises(ValueError):
        WeightSchedule(label="x", dates=SESS[:2], assets=("A",), weights=np.ones((1, 1)))


def test_decision_off_calendar_raises() -> None:
    sch = WeightSchedule(label="x", dates=np.array(["2030-01-01"], dtype="datetime64[D]"), assets=("A",),
                         weights=np.ones((1, 1)))
    with pytest.raises(ValueError):
        replay(sch, SESS[:50], _returns(50, 1))


# ---------------------------------------------------------------- R1–R5 consistency
def test_r1_single_asset() -> None:
    r = _returns(120, 1)
    sch = WeightSchedule(label="x", dates=SESS[[0, 30, 60]], assets=("A",), weights=np.ones((3, 1)))
    res = replay(sch, SESS[:120], r)
    np.testing.assert_allclose(res.gross, r[2:, 0], rtol=0, atol=1e-14)
    np.testing.assert_allclose(res.turnover_realized[1:], 0.0, atol=1e-15)
    np.testing.assert_allclose(res.wealth()[-1], np.prod(1 + r[2:, 0]), rtol=1e-12)


@pytest.mark.parametrize(("k", "n"), [(1, 1), (2, 3), (50, 14), (9, 3)])
@pytest.mark.parametrize("execution", ["fill_t1", "close_t"])
def test_r2_vectorized_equals_sequential_oracle(k: int, n: int, execution: str) -> None:
    every = 7 if k == 50 else 21
    sch = _schedule(k, n, seed=k + n, every=every)
    t = min(400, 5 + every * k + 30)
    r = _returns(t, n, seed=3, vol=0.02)
    res = replay(sch, SESS[:t], r, execution=execution)  # type: ignore[arg-type]
    gross, to = replay_oracle(sch, SESS[:t], r, execution=execution)  # type: ignore[arg-type]
    np.testing.assert_allclose(res.gross, gross, rtol=0, atol=1e-12)
    np.testing.assert_allclose(res.turnover_realized, to, rtol=0, atol=1e-12, equal_nan=True)


def test_r3_buy_and_hold() -> None:
    r = _returns(100, 4, seed=5)
    w = np.array([[0.1, 0.2, 0.3, 0.4]])
    res = replay(WeightSchedule(label="bh", dates=SESS[:1], assets=tuple("ABCD"), weights=w), SESS[:100], r)
    expected = (w[0] * np.prod(1 + r[2:], axis=0)).sum()
    np.testing.assert_allclose(res.wealth()[-1], expected, rtol=1e-12)


def test_r4_compounding_and_zero_cost() -> None:
    sch = _schedule(6, 3)
    res = replay(sch, SESS[:200], _returns(200, 3))
    np.testing.assert_array_equal(res.net[0.0], res.gross)
    v = res.wealth()
    np.testing.assert_allclose(v, np.cumprod(1 + res.gross), rtol=0, atol=0)
    per = np.expm1(np.bincount(res.segment, weights=np.log1p(res.gross)))
    seg_end = np.flatnonzero(np.diff(np.append(res.segment, -1)) != 0)
    v0 = np.concatenate([[1.0], v[seg_end[:-1]]])
    np.testing.assert_allclose(per, v[seg_end] / v0 - 1, rtol=1e-12)


def test_r5_costs() -> None:
    sch = _schedule(6, 3)
    res = replay(sch, SESS[:200], _returns(200, 3), cost_bps=(0.0, 5.0, 10.0, 20.0))
    fills = np.searchsorted(res.dates, res.fill_dates[1:])
    for c in (5.0, 10.0, 20.0):
        cost = np.zeros(res.gross.size)
        cost[fills] = 2 * c * BPS * res.turnover_realized[1:]
        cost[0] += c * BPS
        np.testing.assert_allclose(res.net[c], (1 + res.gross) * (1 - cost) - 1, rtol=0, atol=1e-15)
    w = [res.wealth(c)[-1] for c in (0.0, 5.0, 10.0, 20.0)]
    assert w[0] > w[1] > w[2] > w[3]
    const = replay(WeightSchedule(label="c", dates=SESS[[0, 10]], assets=("A",), weights=np.ones((2, 1))),
                   SESS[:50], _returns(50, 1), cost_bps=(10.0,))
    assert np.count_nonzero(const.net[10.0] != const.gross) == 1  # initial purchase only


def test_r5_turnover_uses_drifted_not_static_weights() -> None:
    """A3: identical consecutive targets still trade the drift back."""
    r = np.zeros((60, 2))
    r[:, 0] = 0.01
    sch = WeightSchedule(label="x", dates=SESS[[0, 20]], assets=("A", "B"), weights=np.full((2, 2), 0.5))
    res = replay(sch, SESS[:60], r)
    g = 1.01**20  # fill_0 = index 1, fill_1 = index 21: 20 sessions of drift (incl. the fill day)
    assert res.turnover_realized[1] == pytest.approx(g / (g + 1) - 0.5, rel=1e-12)  # static diff = 0


def test_r7_missing_returns() -> None:
    r = _returns(80, 2)
    r[:40, 1] = np.nan  # asset B not listed yet
    ok = WeightSchedule(label="x", dates=SESS[[0, 45]], assets=("A", "B"), weights=np.array([[1.0, 0.0], [0.5, 0.5]]))
    res = replay(ok, SESS[:80], r)
    assert np.all(np.isfinite(res.gross))
    bad = WeightSchedule(label="x", dates=SESS[[0]], assets=("A", "B"), weights=np.array([[0.5, 0.5]]))
    with pytest.raises(DataIntegrityError):
        replay(bad, SESS[:80], r)


def test_dirty_short_panel_and_single_session() -> None:
    sch = WeightSchedule(label="x", dates=SESS[[3]], assets=("A",), weights=np.ones((1, 1)))
    with pytest.raises(InsufficientDataError):
        replay(sch, SESS[:5], _returns(5, 1))  # fill at index 4 = last session
    res = replay(sch, SESS[:6], _returns(6, 1))
    assert res.gross.size == 1 and not res.complete[0]


# ---------------------------------------------------------------- L1, L2, L4 look-ahead
@hsettings(max_examples=40, deadline=None)
@given(st.integers(10, 190), st.integers(0, 10_000))
def test_l1_future_returns_do_not_change_past(cut: int, seed: int) -> None:
    sch = _schedule(8, 3, seed)
    r = _returns(200, 3, seed)
    r2 = r.copy()
    r2[cut + 1:] = np.random.default_rng(seed + 1).normal(0, 0.05, size=r2[cut + 1:].shape)
    a, b = replay(sch, SESS[:200], r), replay(sch, SESS[:200], r2)
    m = a.dates <= SESS[cut]
    np.testing.assert_array_equal(a.gross[m], b.gross[m])
    np.testing.assert_array_equal(a.net[10.0][m], b.net[10.0][m])
    fm = a.fill_dates <= SESS[cut]
    np.testing.assert_array_equal(a.turnover_realized[fm], b.turnover_realized[fm])


@pytest.mark.parametrize(("execution", "lag"), [("fill_t1", 1), ("close_t", 0)])
def test_l2_weights_act_only_after_fill(execution: str, lag: int) -> None:
    sch = _schedule(6, 3)
    w = sch.weights.copy()
    w[3] = np.array([1.0, 0.0, 0.0])
    sch2 = WeightSchedule(label="y", dates=sch.dates, assets=sch.assets, weights=w)
    r = _returns(200, 3)
    a = replay(sch, SESS[:200], r, execution=execution)  # type: ignore[arg-type]
    b = replay(sch2, SESS[:200], r, execution=execution)  # type: ignore[arg-type]
    fill = np.searchsorted(SESS, sch.dates[3]) + lag
    m = a.dates <= SESS[fill]
    np.testing.assert_array_equal(a.gross[m], b.gross[m])
    assert np.any(a.gross[~m] != b.gross[~m])


def test_l4_misaligned_replay_would_be_caught() -> None:
    """If returns on t_k+1 are known at t_k, only the lag-free replay profits from it."""
    rng = np.random.default_rng(0)
    r = rng.normal(0, 0.01, size=(400, 2))
    dates_idx = np.arange(5, 380, 5)
    w = np.zeros((dates_idx.size, 2))
    nxt = r[dates_idx + 1]  # "decision" peeks at the next session
    w[np.arange(dates_idx.size), (nxt[:, 0] < nxt[:, 1]).astype(int)] = 1.0
    sch = WeightSchedule(label="peek", dates=SESS[dates_idx], assets=("A", "B"), weights=w)
    lagged = replay(sch, SESS, r, execution="fill_t1")
    cheat = replay(sch, SESS, r, execution="close_t")
    assert cheat.gross.mean() > lagged.gross.mean() + 5e-4


def test_break_even_cost() -> None:
    assert break_even_cost([0, 5, 10, 20], [0.2, 0.1, 0.0, -0.2]) == pytest.approx(10.0)
    assert break_even_cost([0, 5, 10, 20], [0.2, 0.15, 0.1, 0.0]) == pytest.approx(20.0)
    assert np.isnan(break_even_cost([0, 5], [-0.1, -0.2]))
    assert break_even_cost([0, 5, 10, 20], [0.2, 0.2, 0.2, 0.2]) == float("inf")
