"""Spec 09 §12.5–§12.6: VaR/ES backtest statistics and the PIT month step (Kupiec, Christoffersen, Z₂, L1)."""

from __future__ import annotations

import datetime as dt

import numpy as np
import pytest
from hypothesis import given
from hypothesis import settings as hsettings
from hypothesis import strategies as st

from quant_os.risk.evaluation import kupiec_pof
from quant_os.simulation.backtest import drifted_weights, month_step, pit_month_index
from quant_os.simulation.horizon_risk import (
    backtest_stats,
    christoffersen,
    kupiec_power,
    overlapping_horizon_losses,
    stressed_window,
    z2_null_sum,
    z2_statistic,
)


def test_kupiec_reuses_spec05() -> None:
    lo = np.random.default_rng(0).standard_normal(1000)
    var = np.full(1000, 1.645)
    st_ = backtest_stats(lo, var, np.full(1000, 2.06), 0.95, np.random.default_rng(1).standard_normal((200, 1000)))
    assert (st_.kupiec_lr, st_.kupiec_p) == kupiec_pof(int((lo > var).sum()), 1000, 0.95)
    assert np.isclose(st_.expected, 50.0)


def _oracle_ind(e: np.ndarray) -> float:
    n = np.zeros((2, 2))
    for a, b in zip(e[:-1], e[1:], strict=True):  # oracle transition count (test only)
        n[int(a), int(b)] += 1
    p01, p11 = n[0, 1] / n[0].sum(), n[1, 1] / n[1].sum()
    p = (n[0, 1] + n[1, 1]) / n.sum()

    def xlogy(k: float, q: float) -> float:
        return 0.0 if k == 0 else k * np.log(q)

    l0 = xlogy(n[0, 0] + n[1, 0], 1 - p) + xlogy(n[0, 1] + n[1, 1], p)
    l1 = xlogy(n[0, 0], 1 - p01) + xlogy(n[0, 1], p01) + xlogy(n[1, 0], 1 - p11) + xlogy(n[1, 1], p11)
    return -2 * (l0 - l1)


@hsettings(max_examples=40, deadline=None)
@given(st.integers(0, 10_000), st.floats(0.05, 0.4))
def test_christoffersen_matches_oracle(seed: int, p: float) -> None:
    e = np.random.default_rng(seed).random(300) < p
    if e.all() or not e.any():
        return
    assert np.isclose(christoffersen(e)[0], max(_oracle_ind(e), 0.0), atol=1e-9)


def test_christoffersen_detects_clustering() -> None:
    e = np.zeros(1000, dtype=bool)
    e[100:150] = True  # one cluster of 50 exceedances
    assert christoffersen(e)[1] < 1e-6
    assert christoffersen(np.zeros(10, dtype=bool)) == (0.0, 1.0)


@pytest.mark.slow
def test_z2_size_and_power() -> None:
    rng = np.random.default_rng(0)
    from scipy import stats

    a, t = 0.975, 500
    var = np.full(t, stats.norm.ppf(a))
    es = np.full(t, stats.norm.pdf(stats.norm.ppf(a)) / (1 - a))
    null = rng.standard_normal((400, t))
    rej = np.mean([backtest_stats(rng.standard_normal(t), var, es, a, null).z2_p < 0.05 for _ in range(200)])
    assert rej < 0.1
    rej2 = np.mean([backtest_stats(1.5 * rng.standard_normal(t), var, es, a, null).z2_p < 0.05
                    for _ in range(100)])  # risk under-estimated
    assert rej2 > 0.8


def test_z2_sums_are_additive() -> None:
    rng = np.random.default_rng(1)
    lo = rng.standard_normal((50, 40))
    v, e = np.full(40, 1.6), np.full(40, 2.0)
    full = z2_null_sum(lo, v, e)
    assert np.allclose(full, z2_null_sum(lo[:, :15], v[:15], e[:15]) + z2_null_sum(lo[:, 15:], v[15:], e[15:]))
    z = z2_statistic(lo[0], v, e, 0.95)
    assert np.isclose(z, 1 - full[0] / (40 * 0.05))


def test_kupiec_power_grows_with_n() -> None:
    assert kupiec_power(191, 0.99) < kupiec_power(4000, 0.99)
    assert kupiec_power(4000, 0.95) > 0.99


def test_overlapping_and_stressed_window() -> None:
    r = np.random.default_rng(2).normal(0, 0.01, (300, 2))
    w = np.array([0.6, 0.4])
    lo = overlapping_horizon_losses(r, w, 10)
    assert lo.shape == (291,) and np.isclose(lo[0], -(np.prod(1 + r[:10], axis=0) - 1) @ w)
    r[100:150] *= 5
    s = stressed_window(r, w, 50, 0.975)
    assert 60 <= s <= 140
    with pytest.raises(ValueError):
        overlapping_horizon_losses(np.full((10, 2), np.nan), w, 2)


def test_drifted_weights() -> None:
    r = np.array([[0.1, 0.0], [0.0, 0.0], [-0.5, 0.1]])
    wd = drifted_weights(np.array([0.5, 0.5]), r)
    assert np.allclose(wd[0], [0.5, 0.5]) and np.allclose(wd[1], [0.55 / 1.05, 0.5 / 1.05])
    assert np.allclose(wd.sum(-1), 1.0)


# ------------------------------------------------------------------- PIT month step (L1)

T, N = 1400, 3
SESS = np.arange(np.datetime64("2015-01-01"), np.datetime64("2015-01-01") + T).astype("datetime64[D]")
RD = SESS[20::21]
ASSETS = ("A", "B", "C")


def _data(seed: int = 0) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    r = rng.standard_t(6, (T, N)) * 0.006 + 1e-4
    p = rng.dirichlet(np.ones(3), RD.size)
    return r, np.log1p(r), p


def _step(r: np.ndarray, lr: np.ndarray, p: np.ndarray, j: int, **kw):  # noqa: ANN202
    t_idx = int(np.searchsorted(SESS, RD[j]))
    nxt = int(np.searchsorted(SESS, RD[j + 1]))
    return month_step(sessions=SESS, logret=lr, simple=r, assets=ASSETS, t_idx=t_idx, next_idx=nxt, regime_dates=RD,
                      filtered=p, q=p[j], month_j=j, weights=np.array([[0.5, 0.3, 0.2], [0.2, 0.2, 0.6]]),
                      n_paths=2000, seed=1, b_null=100, hist_window=500, **kw), t_idx, nxt


def test_l1_month_forecasts_are_pit() -> None:
    r, lr, p = _data()
    j = 50
    a, t_idx, nxt = _step(r, lr, p, j)
    # perturb everything after t_k (returns and later regime probabilities): t_k forecasts unchanged
    r2 = r.copy()
    r2[t_idx + 1:] = np.random.default_rng(9).normal(0, 0.03, r2[t_idx + 1:].shape)
    p2 = p.copy()
    p2[j + 1:] = np.random.default_rng(8).dirichlet(np.ones(3), p2[j + 1:].shape[0])
    b, _, _ = _step(r2, np.log1p(r2), p2, j)
    assert np.array_equal(a.m_var, b.m_var) and np.array_equal(a.m_es, b.m_es)
    assert np.array_equal(a.d_var[:, :, :, 0], b.d_var[:, :, :, 0])  # first day of the month
    # perturb from session s on: the forecasts up to s unchanged (daily PIT propagation, P1)
    s = 5
    r3 = r.copy()
    r3[t_idx + 1 + s:] *= 4.0
    c, _, _ = _step(r3, np.log1p(r3), p, j)
    assert np.allclose(a.d_var[..., : s + 1], c.d_var[..., : s + 1], rtol=1e-12, atol=0)
    assert not np.allclose(a.d_var[..., s + 1:], c.d_var[..., s + 1:])


def test_month_step_shapes_and_sanity() -> None:
    r, lr, p = _data(3)
    res, t_idx, nxt = _step(r, lr, p, 55)
    h = nxt - t_idx
    assert res.h == h and res.d_var.shape == (3, 2, 2, h) and res.m_var.shape == (2, 2, 2)
    assert np.all(res.d_es >= res.d_var - 1e-15) and np.all(res.m_es >= res.m_var - 1e-15)
    assert np.all(res.d_var[:, 1] >= res.d_var[:, 0])  # 99 % ≥ 95 %
    assert np.allclose(res.d_loss[:, 0], -(np.array([[0.5, 0.3, 0.2], [0.2, 0.2, 0.6]]) @ r[t_idx + 1]))


def test_pit_month_index() -> None:
    rd = np.array(["2020-01-31", "2020-02-28"], dtype="datetime64[D]")
    s = np.array(["2020-01-02", "2020-01-31", "2020-02-03", "2020-03-02"], dtype="datetime64[D]")
    assert pit_month_index(s, rd).tolist() == [0, 0, 1, -1]
    assert dt.date(2020, 1, 31) == rd[0].astype(dt.date)
