"""Spec 10 §12.3–12.4: metrics, inference, conditional diagnostics, dirty data."""

from __future__ import annotations

import datetime as dt
import math
import warnings

import numpy as np
import pytest
from hypothesis import given
from hypothesis import settings as hsettings
from hypothesis import strategies as st
from scipy import stats

from quant_os.backtest.conditional import (
    calibration,
    episode_table,
    newey_west_ols,
    regime_label_agreement,
    regime_labels,
    regime_table,
)
from quant_os.backtest.inference import (
    block_length,
    dsr,
    duplicate_clusters,
    expected_max_sr,
    holm,
    psr,
    sharpe_diff_test,
)
from quant_os.backtest.metrics import (
    ann_vol,
    cagr,
    calmar,
    drawdown,
    drawdown_stats,
    monthly_stats,
    performance_summary,
    period_returns,
    rolling_sharpe_vol,
    segment_max_drawdown,
    sharpe,
    sortino,
)
from quant_os.backtest.replay import WeightSchedule, replay
from quant_os.core.errors import NumericalWarning

SESS = np.arange(np.datetime64("2020-01-01"), np.datetime64("2020-01-01") + 800).astype("datetime64[D]")


# ---------------------------------------------------------------- hand fixtures
def test_cagr_vol_sharpe_hand() -> None:
    r = np.array([0.01, -0.02, 0.03, 0.0])
    assert cagr(r) == pytest.approx((1.01 * 0.98 * 1.03) ** (252 / 4) - 1, rel=1e-12)
    assert ann_vol(r) == pytest.approx(np.std(r, ddof=1) * math.sqrt(252), rel=1e-12)
    rf = 0.0001
    assert sharpe(r, rf) == pytest.approx((r - rf).mean() / (r - rf).std(ddof=1) * math.sqrt(252), rel=1e-12)
    dd = math.sqrt(np.mean(np.minimum(r - rf, 0) ** 2))
    assert sortino(r, rf) == pytest.approx((r - rf).mean() * math.sqrt(252) / dd, rel=1e-12)


def test_drawdown_recovered_and_unrecovered() -> None:
    # wealth: 1.1, 0.99, 0.88, 1.1 (recovery), 1.21, 1.089
    r = np.array([0.10, -0.10, -1 / 9, 0.25, 0.10, -0.10])
    dd = drawdown(r)
    np.testing.assert_allclose(dd, [0, 0.1, 0.2, 0, 0, 0.1], atol=1e-12)
    s = drawdown_stats(r)
    assert s["mdd"] == pytest.approx(0.2)
    assert s["mdd_peak_to_trough"] == 2 and s["mdd_recovery"] == 1
    assert s["longest_underwater"] == 2 and s["longest_peak_to_trough"] == 2
    assert s["underwater_at_end"] is True
    assert calmar(r) == pytest.approx(cagr(r) / 0.2)
    s2 = drawdown_stats(np.array([0.1, -0.5, 0.1]))
    assert math.isnan(s2["mdd_recovery"])


def test_drawdown_starts_from_initial_wealth() -> None:
    assert drawdown(np.array([-0.1]))[0] == pytest.approx(0.1)


def test_monthly_stats_and_period_returns() -> None:
    m = np.array([0.02, -0.05, 0.01, 0.03, -0.01, 0.04, -0.08, 0.0, 0.015, 0.02, -0.02, 0.01] * 2)
    s = monthly_stats(m)
    q = np.quantile(m, 0.05)
    assert s["var95_m"] == pytest.approx(-q)
    assert s["cvar95_m"] == pytest.approx(-m[m <= q].mean())
    assert s["skew_m"] == pytest.approx(stats.skew(m, bias=False))
    assert s["hit_rate"] == pytest.approx((m > 0).mean())
    r = np.array([0.01, 0.02, -0.01, 0.03])
    np.testing.assert_allclose(period_returns(r, [0, 0, 1, 1]), [1.01 * 1.02 - 1, 0.99 * 1.03 - 1], rtol=1e-12)


def test_rolling_matches_direct() -> None:
    r = np.random.default_rng(1).normal(0.0004, 0.01, 900)
    sr, vol = rolling_sharpe_vol(r, 0.0001, window=756)
    assert np.all(np.isnan(sr[:755]))
    x = r[-756:] - 0.0001
    assert sr[-1] == pytest.approx(x.mean() / x.std(ddof=1) * math.sqrt(252), rel=1e-9)
    assert vol[-1] == pytest.approx(r[-756:].std(ddof=1) * math.sqrt(252), rel=1e-9)
    sr_s, _ = rolling_sharpe_vol(r[:100], window=756)  # shorter than the window
    assert np.all(np.isnan(sr_s))


@hsettings(max_examples=40, deadline=None)
@given(st.floats(0.1, 10.0), st.integers(0, 1000))
def test_invariances(scale: float, seed: int) -> None:
    x = np.random.default_rng(seed).normal(0.0003, 0.01, 300)
    assert sharpe(scale * x) == pytest.approx(sharpe(x), rel=1e-9)
    assert sortino(scale * x) == pytest.approx(sortino(x), rel=1e-9)


# ---------------------------------------------------------------- dirty data
def test_dirty_constant_and_nan() -> None:
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        assert math.isnan(sharpe(np.zeros(50)))
        assert any(issubclass(i.category, NumericalWarning) for i in w)
    with pytest.raises(ValueError):
        sharpe(np.array([0.01, np.nan, 0.02]))
    assert math.isnan(monthly_stats(np.array([0.01, 0.02]))["skew_m"])
    s = drawdown_stats(np.full(10, 0.001))
    assert s["mdd"] == 0.0 and s["longest_underwater"] == 0


def test_identical_strategies() -> None:
    x = np.random.default_rng(0).normal(0, 0.01, 500)
    t = sharpe_diff_test(x, x.copy())
    assert t.delta_sr == 0.0 and t.p_value == 1.0
    rep = duplicate_clusters({"a": x, "b": x + 1e-9, "c": x * 2})
    assert rep == {"a": "a", "b": "a", "c": "c"}


# ---------------------------------------------------------------- inference
def test_bootstrap_deterministic_and_sign() -> None:
    rng = np.random.default_rng(3)
    a = rng.normal(0.0008, 0.01, 1500)
    b = rng.normal(0.0000, 0.01, 1500)
    t1 = sharpe_diff_test(a, b, reps=600)
    t2 = sharpe_diff_test(a, b, reps=600)
    assert t1 == t2
    assert t1.delta_sr == pytest.approx(sharpe(a) - sharpe(b), rel=1e-9)
    assert t1.ci_low < t1.delta_sr < t1.ci_high
    assert BOOT_MIN <= t1.block <= BOOT_MAX


BOOT_MIN, BOOT_MAX = 5, 63


def test_bootstrap_detects_large_difference() -> None:
    rng = np.random.default_rng(4)
    a = rng.normal(0.002, 0.01, 3000)
    b = rng.normal(-0.001, 0.01, 3000)
    assert sharpe_diff_test(a, b, reps=600).p_value < 0.01


@pytest.mark.slow
def test_bootstrap_size_under_null() -> None:
    rng = np.random.default_rng(7)
    rej = 0
    sims = 200
    for _ in range(sims):  # Monte Carlo replications (test only)
        z = rng.multivariate_normal([0.0005, 0.0005], [[1e-4, 5e-5], [5e-5, 1e-4]], size=1000)
        rej += sharpe_diff_test(z[:, 0], z[:, 1], reps=399, block=5).p_value < 0.05
    assert 0.01 <= rej / sims <= 0.10


def test_block_length_grows_with_persistence() -> None:
    rng = np.random.default_rng(0)
    e = rng.normal(size=4000)
    ar = np.empty_like(e)
    ar[0] = e[0]
    ar[1:] = e[1:]
    from scipy.signal import lfilter

    ar = lfilter([1.0], [1.0, -0.8], e)
    assert block_length(ar) > block_length(e)


def test_psr_dsr() -> None:
    x = np.random.default_rng(1).normal(0.0005, 0.01, 2000)
    p0 = psr(x, 0.0)
    sr = x.mean() / x.std(ddof=1)
    assert p0 == pytest.approx(stats.norm.cdf(sr * math.sqrt(1999) / math.sqrt(
        1 - stats.skew(x) * sr + (stats.kurtosis(x, fisher=False) - 1) / 4 * sr**2)), rel=1e-12)
    trials = np.random.default_rng(2).normal(0.02, 0.01, 30)
    assert dsr(x, trials) <= p0
    assert expected_max_sr(trials[:5]) < expected_max_sr(np.concatenate([trials, trials[::-1] + 1e-4]))
    # Bailey & López de Prado (2014) example: V = 1/2 annualized-SR variance → E[max] ≈ 2.4 (N = 100)
    v = np.random.default_rng(0).normal(size=100)
    v = (v - v.mean()) / v.std(ddof=1) * math.sqrt(0.5)
    assert expected_max_sr(v) == pytest.approx(math.sqrt(0.5) * 2.5306, rel=1e-4)  # (1-γ)Φ⁻¹(.99)+γΦ⁻¹(1-1/(100e))


def test_holm() -> None:
    np.testing.assert_allclose(holm([0.01, 0.04, 0.03, 0.005]), [0.03, 0.06, 0.06, 0.02])
    assert holm([]).size == 0


# ---------------------------------------------------------------- conditional
def _replayed() -> tuple:
    rng = np.random.default_rng(9)
    r = rng.normal(0.0003, 0.01, size=(400, 2))
    dates_idx = np.arange(0, 380, 21)
    w = rng.dirichlet([1, 1], size=dates_idx.size)
    sch = WeightSchedule(label="x", dates=SESS[dates_idx], assets=("A", "B"), weights=w)
    return replay(sch, SESS[:400], r), sch


def test_regime_labels_and_table() -> None:
    res, sch = _replayed()
    probs = np.tile([[0.7, 0.2, 0.1], [0.1, 0.2, 0.7]], (10, 1))[: sch.dates.size]
    lab = regime_labels(res.decision_dates, sch.dates, probs)
    np.testing.assert_array_equal(lab, probs.argmax(1))
    assert regime_labels(res.decision_dates[:1] + 1, sch.dates, probs)[0] == -1
    rows = regime_table(res, np.zeros(res.gross.size), lab, ["calm", "neutral", "stress"])
    complete_months = int(res.complete.sum())
    assert sum(r["months"] for r in rows) == complete_months  # A1: partial period excluded
    assert rows[1]["months"] == 0
    per = period_returns(res.gross, res.segment)
    calm = per[(lab == 0) & res.complete]
    assert rows[0]["mean_ann_arith"] == pytest.approx(12 * calm.mean())
    assert regime_label_agreement([0, 1, 2, -1], [0, 2, 2, 1]) == pytest.approx(1 / 3)


def test_episode_table() -> None:
    res, _ = _replayed()
    rows = episode_table(res.dates, res.gross, {"e": (dt.date(2020, 2, 1), dt.date(2020, 3, 1)),
                                                "none": (dt.date(1990, 1, 1), dt.date(1990, 2, 1))})
    m = (res.dates >= np.datetime64("2020-02-01")) & (res.dates <= np.datetime64("2020-03-01"))
    assert rows[0]["cum_return"] == pytest.approx(np.prod(1 + res.gross[m]) - 1)
    assert rows[1]["sessions"] == 0


def test_calibration_excludes_partial_and_mz() -> None:
    res, sch = _replayed()
    real = np.sqrt(np.bincount(res.segment, weights=res.gross**2) / np.bincount(res.segment)) * math.sqrt(252)
    out = calibration(res, ex_ante_vol=np.full(sch.dates.size, 0.16), vt_scale=np.ones(sch.dates.size))
    assert out["months"] == int(res.complete.sum())
    assert 0.1 < out["realized_median"] < 0.25
    assert out["vt_binding_share"] == 0.0
    assert out["mz_degenerate"] and math.isnan(out["mz_beta"])  # constant forecast (Rev 1 R6)
    varied = calibration(res, ex_ante_vol=np.linspace(0.08, 0.24, sch.dates.size))
    assert not varied["mz_degenerate"] and np.isfinite(varied["mz_beta"])
    assert real.size == sch.dates.size
    y = np.arange(50.0)
    beta, se = newey_west_ols(2 + 3 * y, y)
    np.testing.assert_allclose(beta, [2, 3], atol=1e-9)


def test_performance_summary_keys() -> None:
    res, _ = _replayed()
    n = res.gross.size
    s = performance_summary(res.gross, np.zeros(n), np.full(n, 1e-5), res.segment, res.complete,
                            res.turnover_realized)
    for k in ("cagr", "sharpe", "sortino", "mdd", "calmar", "cvar95_m", "skew_m", "turnover_m"):
        assert np.isfinite(s[k])
    assert s["months"] == int(res.complete.sum())


@hsettings(max_examples=40, deadline=None)
@given(st.integers(0, 10_000), st.integers(1, 12))
def test_segment_max_drawdown_matches_loop(seed: int, k: int) -> None:
    rng = np.random.default_rng(seed)
    seg = np.sort(rng.integers(0, k, 120))
    r = rng.normal(0.0, 0.03, 120)
    got = segment_max_drawdown(r, seg)
    for s in np.unique(seg):  # oracle loop (test only)
        assert got[s] == pytest.approx(drawdown(r[seg == s]).max(), abs=1e-12)


# ---------------------------------------------------------------- Spec 11 §12.3: DSR N choices (D1) and MinTRL (D2)
from quant_os.backtest.inference import effective_trials, expected_max_sr, min_trl  # noqa: E402


def test_d1_effective_trials_and_dsr_monotone_in_n() -> None:
    rng = np.random.default_rng(0)
    common = rng.normal(0, 0.01, (2000, 1))
    indep = rng.normal(0, 0.01, (2000, 8))
    assert effective_trials(indep, "distinct") == 8.0
    assert abs(effective_trials(indep, "bailey_ldp") - 8.0) < 0.1  # ρ̄ ≈ 0 ⇒ N̂ ≈ M
    same = np.repeat(common, 8, axis=1) + rng.normal(0, 1e-9, (2000, 8))
    assert abs(effective_trials(same, "bailey_ldp") - 1.0) < 1e-3  # ρ̄ ≈ 1 ⇒ N̂ ≈ 1
    assert effective_trials(same, "clusters") == 1.0 and effective_trials(indep, "clusters") == 8.0
    assert effective_trials(same, "participation") == pytest.approx(1.0, abs=1e-3)
    srs = rng.normal(0.03, 0.01, 29)
    x = rng.normal(0.0006, 0.01, 4000)
    vals = [dsr(x, srs, n) for n in (2.0, 5.0, 9.0, 29.0, 35.0)]
    assert all(a > b for a, b in zip(vals, vals[1:], strict=False))  # strictly decreasing in N
    assert dsr(x, srs) == dsr(x, srs, 29.0)  # default N = distinct count: Spec 10 unchanged
    assert expected_max_sr(srs, 1.0) == 0.0


def test_d2_min_trl_identity_and_limits() -> None:
    x = np.random.default_rng(3).standard_t(5, 3000) * 0.01 + 0.0008
    sr = x.mean() / x.std(ddof=1)
    g3, g4 = stats.skew(x), stats.kurtosis(x, fisher=False)
    for sr_star, alpha in ((0.0, 0.05), (0.01, 0.05), (0.02, 0.10)):
        m = min_trl(x, sr_star, alpha)
        z = (sr - sr_star) * np.sqrt(m - 1) / np.sqrt(1 - g3 * sr + (g4 - 1) / 4 * sr**2)
        assert stats.norm.cdf(z) == pytest.approx(1 - alpha, abs=1e-10)  # PSR at T = MinTRL is 1 − α
    assert min_trl(x, sr) == math.inf and min_trl(x, sr + 0.1) == math.inf
    assert min_trl(x, sr - 1e-3) > min_trl(x, sr - 1e-2)  # → ∞ as ŜR ↓ SR*
    with pytest.raises(ValueError):
        min_trl(x[:2])


# ---------------------------------------------------------------- Spec 10 Rev 2: block length on the influence function
from scipy.signal import lfilter  # noqa: E402

from quant_os.backtest.inference import (  # noqa: E402
    _influence,
    block_length,
    influence_block_length,
    sharpe_diff_hac,
)
from quant_os.core.constants import BOOT_BLOCK_MAX, BOOT_BLOCK_MIN  # noqa: E402


def _common_vol_pair(seed: int, t: int = 4000) -> tuple[np.ndarray, np.ndarray]:
    """Two strategies with independent shocks scaled by one persistent volatility (log-AR(1), φ = 0.985)."""
    rng = np.random.default_rng(seed)
    sig = 0.01 * np.exp(lfilter([0.15], [1.0, -0.985], rng.normal(size=t)))
    return sig * rng.normal(size=t) + 0.0003, sig * rng.normal(size=t) + 0.0003


def test_lwb_block_is_politis_white_on_psi() -> None:
    x1, x2 = _common_vol_pair(0)
    y = np.column_stack([x1, x2, x1**2, x2**2])
    m = y.mean(0)
    mu1, mu2, g1, g2 = m
    s1, s2 = np.sqrt(g1 - mu1**2), np.sqrt(g2 - mu2**2)
    grad = np.array([g1 / s1**3, -g2 / s2**3, -0.5 * mu1 / s1**3, 0.5 * mu2 / s2**3])
    psi = (y - m) @ grad
    np.testing.assert_allclose(_influence(x1, x2), psi, rtol=1e-12)
    expected = int(np.clip(round(block_length(psi)), BOOT_BLOCK_MIN, BOOT_BLOCK_MAX))
    assert influence_block_length(x1, x2) == expected
    assert sharpe_diff_test(x1, x2, reps=50).block == expected  # default selector of the test


@hsettings(max_examples=30, deadline=None)
@given(st.integers(0, 10_000), st.floats(0.0, 0.99), st.integers(60, 2000))
def test_lwb_block_within_bounds(seed: int, phi: float, t: int) -> None:
    rng = np.random.default_rng(seed)
    x1 = lfilter([1.0], [1.0, -phi], rng.normal(0, 0.01, t)) + 0.0005
    x2 = rng.normal(0, 0.01, t)
    assert BOOT_BLOCK_MIN <= influence_block_length(x1, x2) <= BOOT_BLOCK_MAX


def test_lwb_floor_and_cap() -> None:
    rng = np.random.default_rng(1)
    x2 = rng.normal(0, 0.01, 3000)
    assert influence_block_length(rng.normal(0.0005, 0.01, 3000), x2) == BOOT_BLOCK_MIN  # iid
    trend = lfilter([1.0], [1.0, -0.995], rng.normal(0, 0.01, 3000))
    assert influence_block_length(trend, x2) == BOOT_BLOCK_MAX  # near unit root: the cap binds
    assert influence_block_length(x2, x2) == BOOT_BLOCK_MIN  # ψ ≡ 0


def test_lwb_common_volatility_cancels_in_psi() -> None:
    """Shared volatility clustering inflates the Rev 1 selector (squares), not the block on ψ."""
    old, new = [], []
    for s in range(8):  # seeds (non-temporal)
        x1, x2 = _common_vol_pair(s)
        old.append(max(block_length(x1), block_length(x2), block_length(x1**2), block_length(x2**2)))
        new.append(influence_block_length(x1, x2))
    assert np.median(old) > BOOT_BLOCK_MAX  # the Rev 1 selector would hit the cap
    assert np.median(new) <= 15


def test_lwb_qs_hac_diagnostic() -> None:
    x1, x2 = _common_vol_pair(2)
    assert sharpe_diff_hac(x1, x1) == (0.0, 1.0)
    se, p = sharpe_diff_hac(x1, x2)
    assert se > 0 and 0.0 <= p <= 1.0
    # iid normal returns: close to the iid delta-method s.e. of Δ = SR1 − SR2 (independent series)
    rng = np.random.default_rng(4)
    a, b = rng.normal(0.0005, 0.01, 20_000), rng.normal(0.0002, 0.01, 20_000)
    sr = lambda z: z.mean() / z.std()  # noqa: E731
    iid = np.sqrt((2 + 0.5 * sr(a) ** 2 + 0.5 * sr(b) ** 2) / a.size)
    assert sharpe_diff_hac(a, b)[0] == pytest.approx(iid, rel=0.1)
    with pytest.raises(ValueError):
        sharpe_diff_hac(a[:5], b[:5])
