"""Spec 11 §12.4: trading frictions (K1–K6), PIT inputs and dirty data."""

from __future__ import annotations

import numpy as np
import pytest
from hypothesis import given
from hypothesis import settings as hsettings
from hypothesis import strategies as st

from quant_os.backtest.costs import apply_cost
from quant_os.backtest.frictions import (
    CostModel,
    apply_fill_costs,
    break_even,
    compound_to_sessions,
    dollar_adv,
    ewma_vol,
    fill_costs,
    open_schedule,
    overnight_returns,
    rows_at,
    split_fill_days,
    trades,
)
from quant_os.backtest.metrics import sharpe
from quant_os.backtest.replay import WeightSchedule, replay
from quant_os.core.constants import BPS
from quant_os.core.errors import DataIntegrityError

SESS = np.arange(np.datetime64("2020-01-01"), np.datetime64("2020-01-01") + 400).astype("datetime64[D]")
ASSETS = ("A0", "A1", "A2", "A3")


def _returns(t: int, n: int = 4, seed: int = 0) -> np.ndarray:
    return np.random.default_rng(seed).normal(0.0004, 0.01, size=(t, n))


def _schedule(k: int = 12, seed: int = 1, n: int = 4) -> WeightSchedule:
    w = np.random.default_rng(seed).dirichlet(np.ones(n), size=k)
    return WeightSchedule(label="s", dates=SESS[25 + 21 * np.arange(k)], assets=ASSETS[:n], weights=w)


def _setup(seed: int = 0) -> tuple[WeightSchedule, object, np.ndarray, np.ndarray, np.ndarray]:
    r = _returns(300, seed=seed)
    sch = _schedule(seed=seed + 1)
    res = replay(sch, SESS[:300], r, keep_drift=True)
    k = rows_at(SESS[:300], res.decision_dates)
    return sch, res, r, ewma_vol(r)[k], np.full((k.size, 4), 5e7)


# ---------------------------------------------------------------- K1 continuity with Spec 10
@pytest.mark.parametrize("c", [0.0, 5.0, 10.0, 20.0])
def test_k1_uniform_linear_reproduces_spec10(c: float) -> None:
    sch, res, *_ = _setup()
    cost = fill_costs(trades(res, sch), CostModel(linear_bps=c), sch.assets)
    np.testing.assert_allclose(apply_fill_costs(res, cost), res.net[c], rtol=0, atol=1e-14)
    zero = fill_costs(trades(res, sch), CostModel(), sch.assets)
    np.testing.assert_array_equal(apply_fill_costs(res, zero), res.gross)


def test_k1_trades_definition() -> None:
    sch, res, *_ = _setup()
    dw = trades(res, sch)
    np.testing.assert_allclose(dw[0], sch.weights[0])
    np.testing.assert_allclose(0.5 * np.abs(dw[1:]).sum(1), res.turnover_realized[1:], rtol=1e-12)
    np.testing.assert_allclose(dw.sum(1)[1:], 0.0, atol=1e-12)  # buys = sells after the first fill


# ---------------------------------------------------------------- K2 monotonicity
@hsettings(max_examples=25, deadline=None)
@given(st.integers(0, 500), st.sampled_from(["linear_bps", "kappa", "impact_y", "aum", "regime"]))
def test_k2_wealth_and_mean_strictly_decreasing(seed: int, param: str) -> None:
    sch, res, _, sig, adv = _setup(seed)
    dw = trades(res, sch)
    regime = np.random.default_rng(seed).integers(0, 3, dw.shape[0])
    base = {"linear_bps": 5.0, "kappa": 0.05, "impact_y": 0.5, "aum": 1e8, "regime_mult": (1.0, 1.0, 1.5)}
    lo, hi = dict(base), dict(base)
    if param == "regime":
        hi["regime_mult"] = (1.5, 1.5, 3.0)
    else:
        hi[param] = base[param] * 2.0
    out = []
    for kw in (lo, hi):  # two parameter values
        cost = fill_costs(dw, CostModel(**kw), sch.assets, sigma=sig, adv=adv, regime=regime)
        out.append(apply_fill_costs(res, cost))
    assert np.prod(1 + out[1]) < np.prod(1 + out[0])
    assert out[1].mean() < out[0].mean()


def test_k2_sharpe_is_not_monotone_counterexample() -> None:
    """Costs paid on unusually good fill days lower the variance more than the mean: Sharpe can rise."""
    gross = np.full(40, 0.001)
    fills = np.arange(0, 40, 5)
    gross[fills] = 0.05
    srs = []
    for c in (0.0, 0.01, 0.02):  # three cost levels
        cost = np.zeros(40)
        cost[fills] = c
        srs.append(sharpe(apply_cost(gross, cost)))
    assert srs[1] > srs[0] and srs[2] > srs[1]
    # ... while mean and terminal wealth still fall (the K2 theorem).
    assert apply_cost(gross, np.where(np.isin(np.arange(40), fills), 0.01, 0.0)).mean() < gross.mean()


# ---------------------------------------------------------------- K3 impact homogeneity
def test_k3_square_root_impact_scaling() -> None:
    dw = np.array([[0.1, -0.05, 0.0, -0.05]])
    sig = np.full((1, 4), 0.01)
    adv = np.full((1, 4), 1e8)
    f = lambda a, d=dw: fill_costs(d, CostModel(impact_y=0.5, aum=a), ASSETS, sigma=sig, adv=adv)[0, 2]  # noqa: E731
    assert f(4e8) == pytest.approx(2.0 * f(1e8), rel=1e-12)
    assert f(1e8, 4 * dw) == pytest.approx(8.0 * f(1e8), rel=1e-12)  # ∝ |Δw|^{3/2}
    assert f(1e8, 0 * dw) == 0.0
    assert fill_costs(dw, CostModel(impact_y=0.0, aum=1e8), ASSETS, sigma=sig, adv=adv)[0, 2] == 0.0
    expected = 0.5 * 0.01 * (0.1 * np.sqrt(0.1) + 2 * 0.05 * np.sqrt(0.05))
    assert f(1e8) == pytest.approx(expected, rel=1e-12)


def test_k3_components_and_regime_multiplier() -> None:
    dw = np.array([[0.2, -0.2, 0.0, 0.0], [0.1, 0.0, -0.1, 0.0]])
    sig = np.full((2, 4), 0.02)
    m = CostModel(linear_bps={a: 2.0 * (i + 1) for i, a in enumerate(ASSETS)}, kappa=0.1,
                  regime_mult=(1.0, 1.0, 2.0))
    c = fill_costs(dw, m, ASSETS, sigma=sig, regime=np.array([2, -1]))
    assert c[0, 0] == pytest.approx(2.0 * (0.2 * 2 + 0.2 * 4) * BPS)  # stress doubles the linear part
    assert c[1, 0] == pytest.approx((0.1 * 2 + 0.1 * 6) * BPS)  # unknown regime → multiplier 1
    assert c[0, 1] == pytest.approx(0.1 * 0.4 * 0.02)


# ---------------------------------------------------------------- K4 PIT inputs
@hsettings(max_examples=30, deadline=None)
@given(st.integers(30, 280), st.integers(0, 1000))
def test_k4_vol_and_adv_do_not_look_ahead(cut: int, seed: int) -> None:
    rng = np.random.default_rng(seed)
    r = rng.normal(0, 0.01, (300, 3))
    r[:40, 0] = np.nan  # late listing
    close, vol = rng.uniform(50, 60, (300, 3)), rng.uniform(1e5, 1e6, (300, 3))
    r2, c2, v2 = r.copy(), close.copy(), vol.copy()
    r2[cut + 1:] *= 5.0
    c2[cut + 1:] += 10.0
    v2[cut + 1:] *= 3.0
    np.testing.assert_array_equal(ewma_vol(r)[: cut + 1], ewma_vol(r2)[: cut + 1])
    np.testing.assert_array_equal(dollar_adv(close, vol)[: cut + 1], dollar_adv(c2, v2)[: cut + 1])


def test_k4_input_definitions() -> None:
    r = np.random.default_rng(0).normal(0, 0.01, (200, 2))
    r[:50, 1] = np.nan
    s = ewma_vol(r, half_life=21, min_obs=21)
    lam = 0.5 ** (1 / 21)
    w = lam ** np.arange(99, -1, -1)
    assert s[99, 0] == pytest.approx(np.sqrt((w * r[:100, 0] ** 2).sum() / w.sum()), rel=1e-12)
    assert np.isnan(s[69, 1]) and np.isfinite(s[70, 1])  # 21st observation of the late asset
    close, vol = np.full((30, 1), 10.0), np.arange(1, 31, dtype=float)[:, None]
    adv = dollar_adv(close, vol, window=20)
    assert np.isnan(adv[18, 0]) and adv[19, 0] == pytest.approx(10 * np.mean(np.arange(1, 21)))
    assert adv[29, 0] == pytest.approx(10 * np.mean(np.arange(11, 31)))


# ---------------------------------------------------------------- K5 break-even
def test_k5_break_even_analytic() -> None:
    # gap(c) = ΔSR_gross − slope·c  ⇒  c* = ΔSR_gross / slope
    assert break_even(lambda c: 0.12 - 0.004 * c) == pytest.approx(30.0, abs=1e-6)
    assert break_even(lambda c: 0.12 + 0.0 * c) == float("inf")
    assert np.isnan(break_even(lambda c: -0.01 - 0.001 * c))
    assert np.isnan(break_even(lambda c: float("nan")))


# ---------------------------------------------------------------- K6 open-of-t+1
def test_k6_overnight_intraday_compound_to_total_return() -> None:
    rng = np.random.default_rng(2)
    c = 100 * np.cumprod(1 + rng.normal(0, 0.01, (60, 2)), axis=0)
    o = c * (1 + rng.normal(0, 0.003, (60, 2)))
    d = np.zeros((60, 2))
    s = np.ones((60, 2))
    d[20, 0] = 0.8  # ex-dividend
    s[30, 1] = 2.0  # 2-for-1 split: raw prices halve
    c[30:, 1] /= 2.0
    o[30:, 1] /= 2.0
    r = np.full((60, 2), np.nan)
    r[1:] = (c[1:] * s[1:] + d[1:]) / c[:-1] - 1  # Spec 01 total return
    on = overnight_returns(o, c, d, s)
    intraday = (c * s + d) / (o * s + d) - 1
    np.testing.assert_allclose((1 + on[1:]) * (1 + intraday[1:]), 1 + r[1:], rtol=1e-13)
    assert abs(on[30, 1]) < 0.05  # no jump on the split date


def test_k6_open_t1_equals_close_t_without_overnight_moves() -> None:
    r = _returns(300)
    sch = _schedule()
    on = np.zeros_like(r)  # open = previous close: the open fill is a fill at the close of t_k
    fill = rows_at(SESS[:300], sch.dates) + 1
    grid = split_fill_days(SESS[:300], r, on, fill)
    ro = replay(open_schedule(sch, SESS[:300], grid), grid.dates, grid.returns, execution="close_t", keep_drift=True)
    dates, gross = compound_to_sessions(grid, ro.dates, ro.gross, SESS[:300])
    rc = replay(sch, SESS[:300], r, execution="close_t")
    i = np.searchsorted(rc.dates, dates[0])
    np.testing.assert_allclose(gross, rc.gross[i:], rtol=1e-12, atol=1e-15)
    # Costs at the open: uniform linear costs reproduce close_t net returns as well.
    cost = fill_costs(trades(ro, open_schedule(sch, SESS[:300], grid)), CostModel(linear_bps=10.0), sch.assets)
    _, net = compound_to_sessions(grid, ro.dates, apply_fill_costs(ro, cost), SESS[:300])
    assert np.all(net <= gross + 1e-15) and net.sum() < gross.sum()


def test_k6_open_t1_differs_with_overnight_moves() -> None:
    r = _returns(300)
    sch = _schedule()
    on = np.random.default_rng(9).normal(0, 0.004, r.shape)
    fill = rows_at(SESS[:300], sch.dates) + 1
    grid = split_fill_days(SESS[:300], r, on, fill)
    ro = replay(open_schedule(sch, SESS[:300], grid), grid.dates, grid.returns, execution="close_t")
    dates, gross = compound_to_sessions(grid, ro.dates, ro.gross, SESS[:300])
    assert dates.size == np.unique(dates).size and np.all(np.diff(dates) > np.timedelta64(0, "D"))
    rf = replay(sch, SESS[:300], r)  # same non-fill days as fill_t1 after the first fill
    common, ia, ib = np.intersect1d(dates, rf.dates, return_indices=True)
    nonfill = ~np.isin(common, SESS[fill])
    assert not np.allclose(gross[ia][~nonfill], rf.gross[ib][~nonfill])


# ---------------------------------------------------------------- dirty data
def test_dirty_inputs_raise_for_traded_assets() -> None:
    sch, res, _, sig, adv = _setup()
    dw = trades(res, sch)
    bad = sig.copy()
    bad[3, np.argmax(np.abs(dw[3]))] = np.nan
    with pytest.raises(DataIntegrityError):
        fill_costs(dw, CostModel(kappa=0.05), sch.assets, sigma=bad)
    bad_adv = adv.copy()
    bad_adv[2, np.argmax(np.abs(dw[2]))] = np.nan
    with pytest.raises(DataIntegrityError):
        fill_costs(dw, CostModel(impact_y=0.5, aum=1e8), sch.assets, sigma=sig, adv=bad_adv)
    with pytest.raises(ValueError):
        fill_costs(dw, CostModel(impact_y=0.5), sch.assets, sigma=sig, adv=adv)  # no AUM
    with pytest.raises(ValueError):
        CostModel(kappa=-1.0)
    with pytest.raises(ValueError):
        fill_costs(dw, CostModel(linear_bps={"A0": 1.0}), sch.assets)  # missing per-asset cost
    with pytest.raises(ValueError):
        trades(replay(sch, SESS[:300], _returns(300)), sch)  # no drift kept


def test_single_asset_strategy_has_only_the_initial_cost() -> None:
    sch = WeightSchedule(label="one", dates=SESS[25 + 21 * np.arange(5)], assets=("A0",), weights=np.ones((5, 1)))
    res = replay(sch, SESS[:200], _returns(200, 1), keep_drift=True)
    dw = trades(res, sch)
    assert dw[0, 0] == 1.0 and np.all(dw[1:] == 0.0)
    sig = ewma_vol(_returns(200, 1))[rows_at(SESS[:200], res.decision_dates)]
    c = fill_costs(dw, CostModel(linear_bps=10.0, kappa=0.05), ("A0",), sigma=sig)
    assert np.all(c[1:] == 0.0) and c[0, 0] == pytest.approx(10 * BPS)
