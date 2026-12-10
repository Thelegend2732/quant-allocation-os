"""Spec 09 §12.1: episodes and historical stress replays (S1–S5, E1, E2, E11, E12)."""

from __future__ import annotations

import datetime as dt

import numpy as np
import pytest
from hypothesis import given
from hypothesis import settings as hsettings
from hypothesis import strategies as st

from quant_os.backtest.replay import WeightSchedule, replay
from quant_os.core.errors import DataIntegrityError, InsufficientDataError
from quant_os.simulation.episodes import Episode, ResolvedEpisode, max_drawdown_window, resolve_episode
from quant_os.simulation.stress import stress_replay

SESS = np.arange(np.datetime64("2020-01-01"), np.datetime64("2020-01-01") + 300).astype("datetime64[D]")
ASSETS = ("A", "B", "C", "SHY")


def _rets(seed: int, n: int = 300, k: int = 4) -> np.ndarray:
    return np.random.default_rng(seed).normal(0.0, 0.01, (n, k))


def _oracle_mdd(r: np.ndarray) -> tuple[int, int, float]:
    w = [1.0]
    for x in r:  # oracle: sequential loop (test only)
        w.append(w[-1] * (1.0 + x))
    best, peak_i, out = 1.0, 0, (0, 0, 0.0)
    for i, v in enumerate(w):
        if v > best:
            best, peak_i = v, i
        dd = v / best - 1.0
        if dd < out[2]:
            out = (peak_i, i, dd)
    return out


@hsettings(max_examples=60, deadline=None)
@given(st.integers(0, 10_000), st.integers(5, 200))
def test_s1_peak_trough_matches_loop_oracle(seed: int, n: int) -> None:
    r = np.random.default_rng(seed).normal(0.0, 0.02, n)
    p, t, dd = max_drawdown_window(r)
    po, to, ddo = _oracle_mdd(r)
    assert np.isclose(dd, ddo, atol=1e-12)
    if dd < 0:
        assert t == to
        w = np.concatenate([[1.0], np.cumprod(1 + r)])
        assert np.isclose(w[t] / w[p] - 1.0, dd, atol=1e-12)


def test_s1_resolve_window_is_peak_exclusive() -> None:
    r = np.zeros(300)
    r[100] = 0.05  # peak at session 100
    r[101:120] = -0.01  # trough at session 119
    ep = Episode(key="x", reference="A", search_start=dt.date(2020, 3, 1), search_end=dt.date(2020, 7, 1))
    res = resolve_episode(ep, SESS, r)
    assert res.peak == SESS[100].astype(dt.date) and res.trough == SESS[119].astype(dt.date)
    assert res.n_sessions == 19
    assert np.isclose(res.reference_drawdown, 0.99 ** 19 - 1.0)


def test_e2_monotone_interval_has_zero_drawdown() -> None:
    ep = Episode(key="up", reference="A", search_start=dt.date(2020, 2, 1), search_end=dt.date(2020, 3, 1))
    res = resolve_episode(ep, SESS, np.full(300, 0.001))
    assert res.reference_drawdown == 0.0 and res.n_sessions == 0


def test_episode_validation() -> None:
    with pytest.raises(ValueError):
        Episode(key="bad", reference="A", search_start=dt.date(2020, 1, 1), search_end=dt.date(2020, 2, 1),
                start=dt.date(2020, 1, 1), end=dt.date(2020, 2, 1))
    with pytest.raises(ValueError):
        Episode(key="bad", reference="A", start=dt.date(2020, 2, 1), end=dt.date(2020, 1, 1))


def _ep(lo: int, hi: int) -> ResolvedEpisode:
    return ResolvedEpisode(key="e", reference="A", peak=SESS[lo].astype(dt.date), trough=SESS[hi].astype(dt.date),
                           reference_drawdown=-0.1, n_sessions=hi - lo)


@hsettings(max_examples=40, deadline=None)
@given(st.integers(0, 10_000))
def test_s2_contributions_sum_and_match_replay(seed: int) -> None:
    r = _rets(seed)
    w = np.random.default_rng(seed + 1).dirichlet(np.ones(4))
    ep = _ep(50, 150)
    res = stress_replay(w, ASSETS, ep, SESS, r)
    assert np.isclose(res.contributions.sum(), res.cum_return, atol=1e-12)
    sch = WeightSchedule(label="x", dates=SESS[[50]], assets=ASSETS, weights=w[None, :])
    rp = replay(sch, SESS[:151], r[:151], execution="close_t", cost_bps=(0.0,))
    assert np.isclose(np.prod(1 + rp.gross) - 1.0, res.cum_return, atol=1e-12)


@hsettings(max_examples=40, deadline=None)
@given(st.integers(0, 10_000), st.floats(0.0, 1.0))
def test_s3_linear_in_weights(seed: int, lam: float) -> None:
    r = _rets(seed)
    g = np.random.default_rng(seed)
    w1, w2 = g.dirichlet(np.ones(4)), g.dirichlet(np.ones(4))
    ep = _ep(10, 200)
    a = stress_replay(w1, ASSETS, ep, SESS, r)
    b = stress_replay(w2, ASSETS, ep, SESS, r)
    c = stress_replay(lam * w1 + (1 - lam) * w2, ASSETS, ep, SESS, r)
    assert np.allclose(c.path, lam * a.path + (1 - lam) * b.path, atol=1e-12)


def test_s4_coverage_rules() -> None:
    r = _rets(3)
    r[:120, 1] = np.nan  # B lists at session 120 (inside the window 100 → 200)
    w = np.array([0.4, 0.3, 0.2, 0.1])
    ep = _ep(100, 200)
    cp = stress_replay(w, ASSETS, ep, SESS, r, coverage="cash_proxy")
    assert cp.uncovered == ("B",) and np.isclose(cp.coverage, 1.0 - 0.3 * 19 / 100)
    manual = r[101:201].copy()
    manual[:19, 1] = manual[:19, 3]  # SHY return until B's first return
    v = np.prod(1 + manual, axis=0) @ w - 1.0
    assert np.isclose(cp.cum_return, v, atol=1e-12)
    ex = stress_replay(w, ASSETS, ep, SESS, r, coverage="exclude")
    w_ex = np.array([0.4, 0.0, 0.2, 0.1]) / 0.7
    assert np.isclose(ex.cum_return, np.prod(1 + np.nan_to_num(r[101:201]), axis=0) @ w_ex - 1.0, atol=1e-12)
    with pytest.raises(DataIntegrityError):
        stress_replay(w, ASSETS, ep, SESS, r, coverage="strict")
    full = stress_replay(w, ASSETS, _ep(150, 200), SESS, r)  # B covered: cash_proxy is the plain replay
    assert full.uncovered == () and np.isclose(full.coverage, 1.0)


def test_s5_single_asset_and_zero_weights() -> None:
    r = _rets(5)
    ep = _ep(20, 120)
    e = np.array([0.0, 1.0, 0.0, 0.0])
    res = stress_replay(e, ASSETS, ep, SESS, r)
    g = np.concatenate([[1.0], np.cumprod(1 + r[21:121, 1])])
    assert np.isclose(res.cum_return, g[-1] - 1, atol=1e-12)
    assert np.isclose(res.max_drawdown, np.max(1 - g / np.maximum.accumulate(g)), atol=1e-12)
    assert np.allclose(res.contributions[[0, 2, 3]], 0.0)  # E11
    r2 = r.copy()
    r2[50, 0] = np.nan  # NaN on an unheld asset is irrelevant
    assert np.isclose(stress_replay(e, ASSETS, ep, SESS, r2).cum_return, res.cum_return)


def test_e12_interior_nan_of_held_asset_raises() -> None:
    r = _rets(6)
    r[60, 0] = np.nan
    with pytest.raises(DataIntegrityError):
        stress_replay(np.full(4, 0.25), ASSETS, _ep(20, 120), SESS, r)


def test_dirty_inputs() -> None:
    r = _rets(7)
    with pytest.raises(ValueError):
        stress_replay(np.array([0.5, 0.5, 0.5, -0.5]), ASSETS, _ep(20, 120), SESS, r)
    with pytest.raises(InsufficientDataError):
        resolve_episode(Episode(key="x", reference="A", search_start=dt.date(2030, 1, 1),
                                search_end=dt.date(2030, 2, 1)), SESS, r[:, 0])
    rn = r[:, 0].copy()
    rn[80] = np.nan
    with pytest.raises(InsufficientDataError):
        resolve_episode(Episode(key="x", reference="A", search_start=dt.date(2020, 3, 1),
                                search_end=dt.date(2020, 4, 1)), SESS, rn)
    const = stress_replay(np.full(4, 0.25), ASSETS, _ep(20, 120), SESS, np.zeros_like(r))  # zero variance
    assert const.cum_return == 0.0 and const.max_drawdown == 0.0
