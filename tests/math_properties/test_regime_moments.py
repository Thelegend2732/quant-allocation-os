"""Spec 08 §13.3 (M1–M6) moments and mixture; §13.4 (C1–C4, P1–P2) policies and views."""

from __future__ import annotations

import datetime as dt
import math

import numpy as np
import pytest
from hypothesis import given
from hypothesis import settings as hsettings
from hypothesis import strategies as st

from quant_os.core.constants import TRADING_DAYS
from quant_os.core.errors import ConfigurationError, NumericalWarning
from quant_os.optimizers import GMVSpec, HRPSpec, RiskBudgetSpec, allocate, constraint_preset
from quant_os.optimizers.constraints import check_feasibility, violations
from quant_os.optimizers.policies import (
    RegimeBlendPolicy,
    VolTargetOverlay,
    regime_blend,
    vol_scale,
    vol_target_overlay,
)
from quant_os.optimizers.views import SignalViewSpec, build_pick_matrix, regime_tilt_views
from quant_os.regimes.hmm import fit_hmm
from quant_os.regimes.models import (
    FeatureMatrix,
    HMMSpec,
    RegimeContext,
    RegimeMomentsSpec,
    RegimeSpec,
)
from quant_os.regimes.moments import mixture_moments, regime_moments
from quant_os.regimes.state import moments_for_state, regime_state, session_weights
from quant_os.risk.covariance import Covariance
from tests.opt_helpers import CLASSES, TICKERS, inputs, ticker_cov

D = dt.date
AS_OF = D(2020, 12, 31)


def returns(t: int, n: int, seed: int, k: int = 3):
    rng = np.random.default_rng(seed)
    w = rng.dirichlet(np.ones(k), size=t)
    s = ticker_cov()[:n, :n]
    r = rng.multivariate_normal(np.zeros(n), s, size=t) * (1 + 2 * w[:, -1:])
    return r, rng.uniform(0, 1e-4, size=t), w


def mom(r, rf, w, q, prior=126.0, assets=None):
    n = r.shape[1]
    return regime_moments(r, rf, w, q, assets=assets or TICKERS[:n], prior_obs=prior, as_of=AS_OF,
                          window_start=D(2010, 1, 4), window_end=AS_OF)


# --------------------------------------------------------------------------------- M1–M3


def test_m1_k1_reduces_to_sample_moments() -> None:
    r, rf, _ = returns(800, 5, 0)
    m = mom(r, rf, np.ones((800, 1)), np.ones(1))
    s0 = np.cov(r, rowvar=False)
    np.testing.assert_allclose(m.cov[0], s0, atol=1e-12)
    np.testing.assert_allclose(m.cov_mix, s0, atol=1e-12)
    assert m.n_k.sum() == pytest.approx(800)
    w = np.random.default_rng(1).dirichlet(np.ones(3), size=800)
    assert mom(r, rf, w, np.ones(3) / 3).n_k.sum() == pytest.approx(800)


@hsettings(max_examples=25, deadline=None)
@given(st.integers(0, 10_000), st.integers(1, 6))
def test_m2_psd_and_m3_one_hot(seed: int, n: int) -> None:
    r, rf, w = returns(300, n, seed)
    q = np.random.default_rng(seed).dirichlet(np.ones(3))
    m = mom(r, rf, w, q)
    for c in [*m.cov, m.cov_mix]:
        assert np.allclose(c, c.T) and np.linalg.eigvalsh(c).min() >= -1e-15
    for k in range(3):
        e = np.eye(3)[k]
        mu, cov = mixture_moments(m.mu, m.cov, e)
        np.testing.assert_allclose(cov, m.cov[k], atol=1e-15)
        np.testing.assert_allclose(mu, m.mu[k])


def test_m2_mixture_matches_monte_carlo() -> None:
    rng = np.random.default_rng(42)
    mu = np.array([[0.0, 0.0], [0.03, -0.02]])
    cov = np.array([[[1e-4, 2e-5], [2e-5, 4e-5]], [[9e-4, -1e-4], [-1e-4, 2e-4]]])
    q = np.array([0.7, 0.3])
    k = rng.random(1_000_000) < q[1]
    z = rng.standard_normal((1_000_000, 2))
    x = np.where(k[:, None], mu[1] + z @ np.linalg.cholesky(cov[1]).T, mu[0] + z @ np.linalg.cholesky(cov[0]).T)
    _, cm = mixture_moments(mu, cov, q)
    se = np.sqrt(np.diag(cm)[:, None] * np.diag(cm)[None, :] / 1_000_000) * 2
    assert (np.abs(np.cov(x, rowvar=False) - cm) < 3 * se).all()


# ------------------------------------------------------------------------------ M4 / M5


def test_m4_prior_limits_and_monotonicity() -> None:
    r, rf, w = returns(600, 4, 3)
    q = np.ones(3) / 3
    raw = mom(r, rf, w, q, prior=0.0)
    big = mom(r, rf, w, q, prior=1e12)
    s0 = np.cov(r, rowvar=False)
    for k in range(3):
        np.testing.assert_allclose(big.cov[k], s0, rtol=1e-6)
    dists = [np.linalg.norm(mom(r, rf, w, q, prior=p).cov[0] - s0) for p in (0.0, 10.0, 126.0, 1000.0)]
    assert all(b <= a + 1e-18 for a, b in zip(dists, dists[1:], strict=False))
    assert np.linalg.norm(raw.cov[0] - s0) == pytest.approx(dists[0])


def test_m5_permutation_and_scaling() -> None:
    r, rf, w = returns(500, 5, 4)
    q = np.array([0.2, 0.5, 0.3])
    m = mom(r, rf, w, q)
    p = np.array([3, 0, 4, 1, 2])
    mp = mom(r[:, p], rf, w, q, assets=tuple(TICKERS[i] for i in p))
    np.testing.assert_allclose(mp.cov_mix, m.cov_mix[np.ix_(p, p)], atol=1e-15)
    ms = regime_moments(r * 3.0, rf * 3.0, w, q, assets=TICKERS[:5], prior_obs=126.0, as_of=AS_OF,
                        window_start=AS_OF, window_end=AS_OF)
    np.testing.assert_allclose(ms.cov_mix, 9.0 * m.cov_mix, rtol=1e-12)
    np.testing.assert_allclose(ms.mu_mix, 3.0 * m.mu_mix, rtol=1e-12)


# ----------------------------------------------------------------------- M6 and states


def _feature_matrix(n: int = 200, seed: int = 0) -> FeatureMatrix:
    rng = np.random.default_rng(seed)
    s = (np.sin(np.arange(n) / 9.0) > 0).astype(float)
    x = np.column_stack([s * 2 + rng.normal(size=n) * 0.5 for _ in range(3)])
    dates = np.array([np.datetime64(D(2000 + (i // 12), i % 12 + 1, 28)) for i in range(n)], dtype="datetime64[D]")
    return FeatureMatrix(dates=dates, columns=("ln_vix", "credit", "nfci"), values=x,
                         is_lag_assumed=np.zeros(x.shape, bool), age_sessions=np.zeros(x.shape, np.int64),
                         mode="realtime", as_of=dates[-1].astype(dt.date))


SPEC = RegimeSpec(hmm=HMMSpec(min_train=24, n_init=2, n_states=2), moments=RegimeMomentsSpec(min_obs=100))


def _state_and_window():
    f = _feature_matrix()
    st_ = regime_state(f, SPEC)
    sess = np.arange(np.datetime64("2005-01-03"), f.dates[-1] + 1).astype("datetime64[D]")
    sess = sess[np.is_busday(sess)]
    rng = np.random.default_rng(5)
    r = rng.multivariate_normal(np.zeros(4), ticker_cov()[:4, :4], size=sess.shape[0])
    return st_, sess, r, np.zeros(sess.shape[0])


def test_m6_weights_are_filtered_not_smoothed() -> None:
    from quant_os.regimes.hmm import hmm_smoother, used_columns

    st_, sess, r, rf = _state_and_window()
    m = moments_for_state(st_, sess, r, rf, TICKERS[:4], SPEC)
    w = session_weights(st_, sess)
    sm = hmm_smoother(used_columns(st_.features, st_.params), st_.params)
    months = sess.astype("datetime64[M]")
    fm = st_.features.dates.astype("datetime64[M]")
    w_s = sm[np.searchsorted(fm, months)]
    alt = regime_moments(r, rf, w_s, st_.predicted, assets=TICKERS[:4], prior_obs=126.0, as_of=st_.as_of,
                         window_start=AS_OF, window_end=AS_OF)
    assert np.allclose(w.sum(1), 1.0)
    assert np.abs(alt.cov_mix - m.cov_mix).max() > 0


def test_state_truncation_and_moment_look_ahead() -> None:
    """I1 (pure): returns after t and feature rows after t cannot move the state at t."""
    f = _feature_matrix()
    t_n = 150
    s1 = regime_state(f.prefix(t_n), SPEC)
    vals = f.values.copy()
    vals[t_n:] = 99.0
    f2 = FeatureMatrix(dates=f.dates, columns=f.columns, values=vals, is_lag_assumed=f.is_lag_assumed,
                       age_sessions=f.age_sessions, mode="realtime", as_of=f.as_of)
    s2 = regime_state(f2.prefix(t_n), SPEC)
    np.testing.assert_array_equal(s1.filtered, s2.filtered)
    with pytest.raises(ValueError, match="after the regime state"):
        _, sess, _, _ = _state_and_window()
        session_weights(s1, sess)


def test_dirty_moments() -> None:
    r, rf, w = returns(50, 3, 0)
    r[3, 1] = np.nan
    with pytest.raises(ValueError, match="complete"):
        mom(r, rf, w, np.ones(3) / 3)
    with pytest.raises(ValueError, match="probability"):
        mixture_moments(np.zeros((2, 2)), np.zeros((2, 2, 2)), np.array([0.5, 0.6]))
    r1, rf1, w1 = returns(80, 1, 0)
    assert mom(r1, rf1, w1, np.ones(3) / 3).cov_mix.shape == (1, 1)
    rc = np.zeros((80, 2))  # constant asset: Σ singular but finite, never NaN
    assert np.isfinite(mom(rc, rf1, w1, np.ones(3) / 3).cov_mix).all()


# ------------------------------------------------------------------ C1–C4 integration


def _context(q=np.array([0.2, 0.3, 0.5]), seed=0):
    r, rf, w = returns(900, 14, seed)
    m = regime_moments(r, rf, w, q, assets=TICKERS, prior_obs=126.0, as_of=AS_OF, window_start=AS_OF,
                       window_end=AS_OF)
    st_ = regime_state(_feature_matrix(), RegimeSpec(hmm=HMMSpec(min_train=24, n_init=1, n_states=3)))
    st_ = st_.model_copy(update={"predicted": q})
    return RegimeContext(state=st_, moments=m, label="regime[test]"), m


def test_c1_no_regime_bitwise_and_c2_mixture() -> None:
    base = inputs(ticker_cov())
    r0 = allocate(base, RiskBudgetSpec(), constraint_preset("policy"))
    assert "regime" not in r0.params and not any(k.startswith("regime") for k in r0.extras)
    ctx, m = _context()
    cov = Covariance(matrix=np.array(m.cov_mix), assets=TICKERS, n_obs=900, estimator="regime_mixture", end=AS_OF)
    inp = inputs(m.cov_mix).model_copy(update={"cov": cov, "regime": ctx})
    res = allocate(inp, GMVSpec(), constraint_preset("policy"))
    assert res.params["regime"] == "regime[test]"
    idx = [TICKERS.index(a) for a in res.eligible]
    np.testing.assert_array_equal(res.covariance, m.cov_mix[np.ix_(idx, idx)])
    with pytest.raises(ValueError, match="mixture covariance"):
        type(base)(**{**base.__dict__, "regime": ctx})


def test_c4_regime_tilt_omega_and_inactive() -> None:
    _, m = _context()
    spec = SignalViewSpec(name="rt", signal="regime_tilt")
    cands = regime_tilt_views(spec, m, CLASSES)
    assert [c.name for c in cands] == ["rt:equity", "rt:govt", "rt:credit", "rt:real_assets"]
    eq = cands[0]
    p = np.array([eq.long.weights.get(a, 0.0) for a in TICKERS])
    p /= p.sum()
    s2 = sum(m.q[k] ** 2 * p @ m.cov[k] @ p / (m.n_eff[k] + 126.0) for k in range(3))
    ps = build_pick_matrix(cands, TICKERS, np.ones(14) / 14, m.cov_mix, 0.05)
    assert ps.omega[0] == pytest.approx(TRADING_DAYS * s2, rel=1e-12)
    assert ps.q[0] == pytest.approx(p @ m.mu_excess_mix, rel=1e-12)
    assert all(c.reason == "regime_unavailable" for c in regime_tilt_views(spec, None, CLASSES))
    r, rf, _ = returns(900, 14, 0)
    m1 = regime_moments(r, rf, np.ones((900, 1)), np.ones(1), assets=TICKERS, prior_obs=126.0, as_of=AS_OF,
                        window_start=AS_OF, window_end=AS_OF)
    ps1 = build_pick_matrix(regime_tilt_views(spec, m1, CLASSES), TICKERS, np.ones(14) / 14, m1.cov_mix, 0.05)
    assert ps1.omega[0] == pytest.approx(TRADING_DAYS * p @ m1.cov[0] @ p / (900 + 126.0), rel=1e-12)


# ---------------------------------------------------------------------------- P1 / P2


@hsettings(max_examples=12, deadline=None)
@given(st.integers(0, 1000), st.sampled_from(["long_only", "policy"]))
def test_p1_regime_blend_feasible_no_projection(seed: int, preset: str) -> None:
    q = np.random.default_rng(seed).dirichlet(np.ones(3))
    ctx, m = _context(q, seed=seed % 5)
    cov = Covariance(matrix=np.array(m.cov_mix), assets=TICKERS, n_obs=900, estimator="regime_mixture", end=AS_OF)
    w_prev = np.random.default_rng(seed + 1).dirichlet(np.ones(14) * 3)
    inp = inputs(m.cov_mix).model_copy(update={"cov": cov, "regime": ctx, "w_prev": w_prev})
    cs = constraint_preset(preset)  # type: ignore[arg-type]
    res = regime_blend(inp, HRPSpec(), cs, RegimeBlendPolicy())
    np.testing.assert_allclose(res.weights, q @ res.extras["regime_state_weights"], atol=1e-12)
    rc = check_feasibility(cs, res.eligible, CLASSES, universe=TICKERS, w_prev=w_prev)
    pos = {a: i for i, a in enumerate(TICKERS)}
    assert violations(res.weights[[pos[a] for a in res.eligible]], rc, 1e-8) == []
    assert res.constraints.projection_distance == 0.0


@hsettings(max_examples=60, deadline=None)
@given(st.floats(1e-5, 4e-4), st.floats(-1e-5, 1e-5), st.floats(1e-8, 1e-6), st.floats(0.02, 0.2))
def test_p2_vol_scale_properties(a: float, b: float, e: float, target_ann: float) -> None:
    b = max(min(b, 0.99 * math.sqrt(a * e)), -0.99 * math.sqrt(a * e))
    t = target_ann / math.sqrt(TRADING_DAYS)
    s, hot = vol_scale(a, b, e, t, 0.0)
    sig = math.sqrt(s * s * a + 2 * s * (1 - s) * b + (1 - s) ** 2 * e)
    if a <= t * t:
        assert s == 1.0
    elif not hot:
        assert sig == pytest.approx(t, rel=1e-10)
        s_hi, _ = vol_scale(a * 1.5, b, e, t, 0.0)
        s_lo_target, _ = vol_scale(a, b, e, t * 0.9, 0.0)
        assert s_hi <= s + 1e-12 and s_lo_target <= s + 1e-12


def test_p2_overlay_relief_turnover_and_cash_errors() -> None:
    ctx, m = _context()
    cov = Covariance(matrix=np.array(m.cov_mix) * 30, assets=TICKERS, n_obs=900, estimator="mix", end=AS_OF)
    w_prev = np.full(14, 1 / 14)
    inp = inputs(cov.matrix).model_copy(update={"cov": cov, "w_prev": w_prev})
    cs = constraint_preset("policy")
    risky = allocate(inp, RiskBudgetSpec(), cs.model_copy(update={"max_turnover": None}))
    res = vol_target_overlay(risky, inp, cov, VolTargetOverlay(), cs, spec=RiskBudgetSpec())
    s = res.extras["vt_scale"]
    assert 0.25 <= s <= 1.0
    assert res.extras["overlay_cash_relief"] == pytest.approx(1 - s)
    if not res.extras["turnover_cap_relaxed"]:
        assert res.turnover <= 0.20 + 1e-8
    assert res.weight_map()["SHY"] <= 0.10 + (1 - s) + 1e-8
    nocash = Covariance(matrix=np.array(m.cov_mix)[1:, 1:], assets=TICKERS[1:], n_obs=900, end=AS_OF)
    with pytest.raises(ConfigurationError):
        vol_target_overlay(risky, inp, nocash, VolTargetOverlay(cash_asset="XXX"), cs)
    with pytest.warns(NumericalWarning, match="below cash"):
        vol_target_overlay(risky, inp, cov, VolTargetOverlay(target_vol=1e-4), cs, spec=RiskBudgetSpec())


def test_p2_no_leverage_when_below_target() -> None:
    inp = inputs(ticker_cov() * 1e-3)
    risky = allocate(inp, GMVSpec())
    res = vol_target_overlay(risky, inp, inp.cov, VolTargetOverlay(), None, spec=GMVSpec())
    assert res.extras["vt_scale"] == 1.0
    np.testing.assert_allclose(res.weights, risky.weights, atol=1e-12)


def test_k1_regime_fit_hmm_trivial() -> None:
    f = _feature_matrix()
    p = fit_hmm(f, HMMSpec(n_states=1, min_train=24, n_init=1))
    assert p.transmat.shape == (1, 1)
