"""Spec 07 §13.1 (BL1–BL12): Black-Litterman prior and posterior properties."""

from __future__ import annotations

import numpy as np
import pytest
import scipy.optimize as so
from scipy import stats
from hypothesis import given, settings
from hypothesis import strategies as st

from quant_os.core.constants import TRADING_DAYS
from quant_os.core.errors import ConfigurationError, InsufficientDataError, OptimizationError
from quant_os.data.registry import REFERENCE_WEIGHTS
from quant_os.optimizers import (
    BlackLittermanSpec,
    EquilibriumSpec,
    HeLitterman,
    Idzorek,
    Leg,
    Manual,
    PriorSpec,
    ViewCandidate,
    black_litterman,
    build_pick_matrix,
    build_return_model,
    equilibrium_weights,
    idzorek_omega,
    implied_returns,
    risk_aversion,
)
from quant_os.optimizers.views import PickSet
from tests.opt_helpers import TICKERS, covariance, random_cov, ticker_cov

DELTA, TAU = 2.5, 0.05


def setup(n: int = 6, seed: int = 0) -> tuple[np.ndarray, np.ndarray, tuple[str, ...]]:
    s = random_cov(n, seed)
    w = np.random.default_rng(seed).dirichlet(np.ones(n))
    return s, w, tuple(f"A{i}" for i in range(n))


def pick(p: np.ndarray, q: np.ndarray, om: np.ndarray, assets: tuple[str, ...]) -> PickSet:
    return PickSet(assets=assets, p=np.asarray(p, float).reshape(len(q), len(assets)),
                   q=np.asarray(q, float), omega=np.asarray(om, float), records=())


def views_for(s: np.ndarray, assets, conf=(0.3, 0.7), tau: float = TAU):
    n = len(assets)
    p = np.zeros((2, n))
    p[0, 0], p[0, 2] = 1.0, -1.0
    p[1, 1] = 1.0
    q = np.array([3e-4, 1e-4])
    om = np.array([(1 / c - 1) * tau * float(r @ s @ r) for c, r in zip(conf, p, strict=True)])
    return pick(p, q, om, assets)


def empty(assets) -> PickSet:
    return pick(np.zeros((0, len(assets))), np.zeros(0), np.zeros(0), assets)


def test_bl1_no_views_is_equilibrium() -> None:
    s, w, a = setup()
    bl = black_litterman(s, w, DELTA, TAU, empty(a))
    pi = DELTA * s @ w
    np.testing.assert_allclose(bl.mu_bl, pi, rtol=1e-12)
    np.testing.assert_allclose(bl.m, TAU * s, rtol=1e-12, atol=1e-20)
    np.testing.assert_allclose(bl.sigma_bl, (1 + TAU) * s, rtol=1e-12, atol=1e-20)
    assert bl.chi2 == 0.0 and bl.k == 0


def test_bl1_zero_confidence_removes_view() -> None:
    s, w, a = setup()
    c = ViewCandidate("v", "absolute", Leg(assets=("A1",)), None, "static", Idzorek(confidence=0.0),
                      q_ann=0.05)
    ps = build_pick_matrix([c], a, w, s, TAU)
    assert ps.k == 0 and ps.dropped == {"v": "zero_confidence"}


def test_bl2_confidence_asymptotics() -> None:
    s, w, a = setup()
    base = views_for(s, a)
    prior = np.array([TAU * float(r @ s @ r) for r in base.p])
    pi = DELTA * s @ w
    dist = []
    for c in (1e-6, 0.1, 0.5, 0.9, 1.0 - 1e-12, 1.0):  # confidence grid (not a data loop)
        bl = black_litterman(s, w, DELTA, TAU, pick(base.p, base.q, (1 / c - 1) * prior, a))
        dist.append(np.linalg.norm(bl.mu_bl - pi))
        if c == 1.0:
            np.testing.assert_allclose(base.p @ bl.mu_bl, base.q, rtol=1e-10)
        if c == 1e-6:
            np.testing.assert_allclose(bl.mu_bl, pi, rtol=1e-4, atol=1e-12)
    assert np.all(np.diff(dist) >= -1e-18)


def test_bl2_manual_std_asymptotics() -> None:
    s, w, a = setup()
    base = views_for(s, a)
    pi = DELTA * s @ w
    tight = black_litterman(s, w, DELTA, TAU, pick(base.p, base.q, np.full(2, 1e-9**2 / 252), a))
    np.testing.assert_allclose(base.p @ tight.mu_bl, base.q, rtol=1e-6)
    loose = black_litterman(s, w, DELTA, TAU, pick(base.p, base.q, np.full(2, 1e4**2 / 252), a))
    np.testing.assert_allclose(loose.mu_bl, pi, rtol=1e-6)


def test_bl2_single_view_monotone() -> None:
    s, w, a = setup()
    p = np.zeros((1, 6))
    p[0, 3] = 1.0
    prior = TAU * float(p[0] @ s @ p[0])
    d = [np.linalg.norm(black_litterman(s, w, DELTA, TAU, pick(p, [5e-4], [(1 / c - 1) * prior], a)).mu_bl
                        - DELTA * s @ w) for c in np.linspace(0.05, 1, 12)]
    assert np.all(np.diff(d) > 0)


def test_bl3_update_equals_precision_form() -> None:
    s, w, a = setup(8, 3)
    ps = views_for(s, a)
    bl = black_litterman(s, w, DELTA, TAU, ps)
    pi = DELTA * s @ w
    ts_inv = np.linalg.inv(TAU * s)
    om_inv = np.diag(1.0 / ps.omega)
    prec = ts_inv + ps.p.T @ om_inv @ ps.p
    mu = np.linalg.solve(prec, ts_inv @ pi + ps.p.T @ om_inv @ ps.q)
    np.testing.assert_allclose(bl.mu_bl, mu, rtol=1e-10)
    np.testing.assert_allclose(bl.m, np.linalg.inv(prec), rtol=1e-8, atol=1e-18)


def _idzorek_original(s, w, p, q, c):
    """Idzorek (2005) step-by-step: find ω such that the unconstrained tilt equals C × full tilt."""
    pi = DELTA * s @ w

    def w_of(om):
        a_ = TAU * p @ s @ p + om
        mu = pi + TAU * s @ p * (q - p @ pi) / a_
        return np.linalg.solve(DELTA * s, mu)

    full = w_of(0.0) - w
    target = w + c * full
    res = so.minimize_scalar(lambda lo: float(np.sum((w_of(np.exp(lo)) - target) ** 2)),
                             bounds=(-60, 10), method="bounded", options={"xatol": 1e-12})
    return float(np.exp(res.x))


@pytest.mark.parametrize("c", [0.1, 0.25, 0.5, 0.8])
def test_bl4_idzorek_identity(c: float) -> None:
    s, w, a = setup(5, 7)
    p = np.array([1.0, 0, -0.5, -0.5, 0])
    q = 4e-4
    om = idzorek_omega(p, s, TAU, c)
    bl = black_litterman(s, w, DELTA, TAU, pick(p, [q], [om], a))
    bl1 = black_litterman(s, w, DELTA, TAU, pick(p, [q], [0.0], a))
    tilt = np.linalg.solve(DELTA * s, bl.mu_bl) - w
    full = np.linalg.solve(DELTA * s, bl1.mu_bl) - w
    nz = np.abs(full) > 1e-8
    np.testing.assert_allclose(tilt[nz] / full[nz], c, rtol=1e-9)
    np.testing.assert_allclose(_idzorek_original(s, w, p, q, c), om, rtol=1e-6)
    np.testing.assert_allclose(bl.tilt_weights_unconstrained, tilt, rtol=1e-8, atol=1e-12)
    if c == 0.5:
        np.testing.assert_allclose(om, TAU * p @ s @ p, rtol=1e-14)


@pytest.mark.parametrize("tau2", [1e-3, 0.004, 0.2, 1.0])
def test_bl5_tau_invariance_of_mean(tau2: float) -> None:
    s, w, a = setup(7, 2)
    for unc in (HeLitterman(), Idzorek(confidence=0.4)):  # two methods (not a data loop)
        cands = [ViewCandidate("v1", "relative", Leg(assets=("A0",)), Leg(assets=("A2", "A3")),
                               "static", unc, q_ann=0.03),
                 ViewCandidate("v2", "absolute", Leg(assets=("A5",)), None, "static", unc, q_ann=0.01)]
        m1 = black_litterman(s, w, DELTA, TAU, build_pick_matrix(cands, a, w, s, TAU)).mu_bl
        m2 = black_litterman(s, w, DELTA, tau2, build_pick_matrix(cands, a, w, s, tau2)).mu_bl
        np.testing.assert_allclose(m1, m2, rtol=1e-10)
    p = np.zeros((1, 7))
    p[0, 4] = 1
    c1 = black_litterman(s, w, DELTA, TAU, pick(p, [2e-4], [0.0], a)).mu_bl
    c2 = black_litterman(s, w, DELTA, tau2, pick(p, [2e-4], [0.0], a)).mu_bl
    np.testing.assert_allclose(c1, c2, rtol=1e-10)


@settings(max_examples=25, deadline=None)
@given(seed=st.integers(0, 10_000), c=st.floats(1e-3, 1e3))
def test_bl6_scale_invariance(seed: int, c: float) -> None:
    s, w, a = setup(6, seed)
    ps = views_for(s, a)
    b1 = black_litterman(s, w, DELTA, TAU, ps)
    b2 = black_litterman(c * s, w, DELTA, TAU, pick(ps.p, c * ps.q, c * ps.omega, a))
    np.testing.assert_allclose(b2.mu_bl, c * b1.mu_bl, rtol=1e-9)
    np.testing.assert_allclose(b2.sigma_bl, c * b1.sigma_bl, rtol=1e-9, atol=1e-20 * c)


def test_bl6_daily_and_annual_agree_via_manual_omega() -> None:
    """§6.4: Ω_daily = σ_view²/252 makes daily and annual computations identical."""
    s, w, a = setup()
    c = ViewCandidate("v", "absolute", Leg(assets=("A1",)), None, "static", Manual(std_ann=0.04),
                      q_ann=0.06)
    ps = build_pick_matrix([c], a, w, s, TAU)
    daily = black_litterman(s, w, DELTA, TAU, ps)
    annual = black_litterman(TRADING_DAYS * s, w, DELTA, TAU,
                             pick(ps.p, [0.06], [0.04**2], a))
    np.testing.assert_allclose(annual.mu_bl, TRADING_DAYS * daily.mu_bl, rtol=1e-10)


def test_bl7_reverse_optimization_and_target_sharpe() -> None:
    s, w, a = setup()
    pi = implied_returns(s, w, DELTA)
    w_star = np.linalg.solve(DELTA * s, pi)  # unconstrained argmax Πᵀw − δ/2 wᵀΣw
    np.testing.assert_allclose(w_star, w, rtol=1e-10)
    prior = PriorSpec(delta="target_sharpe", target_sharpe=0.4)
    d = risk_aversion(prior, s, w)
    pi2 = implied_returns(s, w, d)
    sr = np.sqrt(TRADING_DAYS) * (w @ pi2) / np.sqrt(w @ s @ w)
    assert sr == pytest.approx(0.4, rel=1e-12)


@settings(max_examples=25, deadline=None)
@given(seed=st.integers(0, 10_000))
def test_bl8_posterior_uncertainty_ordering(seed: int) -> None:
    s, w, a = setup(6, seed)
    ps = views_for(s, a)
    bl = black_litterman(s, w, DELTA, TAU, ps)
    assert np.linalg.eigvalsh(bl.m).min() >= -1e-12 * np.abs(bl.m).max()
    assert np.linalg.eigvalsh(TAU * s - bl.m).min() >= -1e-12 * np.abs(bl.m).max()
    one = black_litterman(s, w, DELTA, TAU, pick(ps.p[:1], ps.q[:1], ps.omega[:1], a))
    assert (np.diag(bl.m) <= np.diag(one.m) + 1e-15).all()


def test_bl9_contributions_and_chi2() -> None:
    s, w, a = setup()
    ps = views_for(s, a)
    bl = black_litterman(s, w, DELTA, TAU, ps)
    np.testing.assert_allclose(bl.contributions.sum(axis=0), bl.mu_bl - bl.pi, rtol=1e-12, atol=1e-20)
    r = ps.q - ps.p @ bl.pi
    a_ = ps.p @ (TAU * s) @ ps.p.T + np.diag(ps.omega)
    assert bl.chi2 == pytest.approx(TRADING_DAYS * float(r @ np.linalg.solve(a_, r)), rel=1e-12)
    agree = black_litterman(s, w, DELTA, TAU, pick(ps.p, ps.p @ bl.pi, ps.omega, a))
    np.testing.assert_allclose(agree.mu_bl, agree.pi, rtol=1e-12)
    assert agree.chi2 == pytest.approx(0.0, abs=1e-20) and agree.chi2_pvalue == pytest.approx(1.0)


def test_bl10_inverse_vol_prior_equal_sharpe_under_constant_correlation() -> None:
    v = np.array([0.001, 0.004, 0.01, 0.02])
    c = np.full((4, 4), 0.3)
    np.fill_diagonal(c, 1.0)
    s = c * v[:, None] * v[None, :]
    a = ("A", "B", "C", "D")
    w = equilibrium_weights(PriorSpec(weights="inverse_vol"), covariance(s, a))
    pi = implied_returns(s, w, DELTA)
    sr = pi / v
    np.testing.assert_allclose(sr, sr[0], rtol=1e-10)


def test_bl11_dependent_views() -> None:
    s, w, a = setup()
    p = np.zeros((2, 6))
    p[0, 1] = p[1, 1] = 1.0
    with pytest.raises(ConfigurationError):
        black_litterman(s, w, DELTA, TAU, pick(p, [1e-4, 2e-4], [0.0, 0.0], a))
    om = 3e-6
    two = black_litterman(s, w, DELTA, TAU, pick(p, [1e-4, 1e-4], [om, om], a))
    one = black_litterman(s, w, DELTA, TAU, pick(p[:1], [1e-4], [om / 2], a))
    np.testing.assert_allclose(two.mu_bl, one.mu_bl, rtol=1e-10)
    np.testing.assert_allclose(two.m, one.m, rtol=1e-8, atol=1e-20)


def test_bl12_permutation_invariance() -> None:
    s, w, a = setup(6, 11)
    ps = views_for(s, a)
    bl = black_litterman(s, w, DELTA, TAU, ps)
    perm = np.random.default_rng(1).permutation(6)
    bp = black_litterman(s[np.ix_(perm, perm)], w[perm], DELTA, TAU,
                         pick(ps.p[:, perm], ps.q, ps.omega, tuple(a[i] for i in perm)))
    np.testing.assert_allclose(bp.mu_bl, bl.mu_bl[perm], rtol=1e-12)
    np.testing.assert_allclose(bp.sigma_bl, bl.sigma_bl[np.ix_(perm, perm)], rtol=1e-12)


# --------------------------------------------------------------------- equilibrium sources


def test_reference_weights_renormalized_over_eligible() -> None:
    a = ("SPY", "IEF", "GLD")
    w = equilibrium_weights(PriorSpec(), covariance(ticker_cov(a), a))
    ref = np.array([REFERENCE_WEIGHTS[x] for x in a])
    np.testing.assert_allclose(w, ref / ref.sum(), rtol=1e-15)


def test_reference_weights_without_support_raise() -> None:
    a = ("SPY", "IEF")
    with pytest.raises(InsufficientDataError):
        equilibrium_weights(PriorSpec(reference_weights={"GLD": 1.0}), covariance(ticker_cov(a), a))


@pytest.mark.parametrize("src", ["reference", "equal", "inverse_vol", "erc"])
def test_equilibrium_sources_are_long_only_budgets(src: str) -> None:
    w = equilibrium_weights(PriorSpec(weights=src), covariance(ticker_cov(), TICKERS))  # type: ignore[arg-type]
    assert (w >= 0).all() and w.sum() == pytest.approx(1.0, abs=1e-12)


def test_reference_weights_lie_inside_policy() -> None:
    from quant_os.optimizers import check_feasibility, constraint_preset
    from quant_os.optimizers.constraints import in_omega
    from tests.opt_helpers import CLASSES

    el = tuple(sorted(TICKERS))
    rc = check_feasibility(constraint_preset("policy"), el, CLASSES)
    assert in_omega(np.array([REFERENCE_WEIGHTS[x] for x in el]), rc)


def test_return_model_equilibrium_and_detoned_rejected() -> None:
    cov = covariance(ticker_cov(), TICKERS)
    rm = build_return_model(EquilibriumSpec(), cov, 1e-4)
    assert rm.kind == "equilibrium" and rm.delta == 2.5 and rm.bl is not None
    np.testing.assert_allclose(rm.cov_posterior, 1.05 * cov.matrix, rtol=1e-12)
    np.testing.assert_allclose(rm.mu_total, rm.mu_excess + 1e-4)
    with pytest.raises(OptimizationError):
        build_return_model(BlackLittermanSpec(), covariance(ticker_cov(), TICKERS, is_singular=True), 0.0)


def test_tau_one_over_t() -> None:
    cov = covariance(ticker_cov(), TICKERS)
    rm = build_return_model(BlackLittermanSpec(tau="1/T"), cov, 0.0)
    assert rm.bl is not None and rm.bl.tau == pytest.approx(1 / 252)


def test_invalid_parameters() -> None:
    s, w, a = setup()
    with pytest.raises(ValueError):
        black_litterman(s, w, 0.0, TAU, empty(a))
    with pytest.raises(ValueError):
        black_litterman(s, w, DELTA, -1.0, empty(a))
    with pytest.raises(ValueError):
        black_litterman(s, w, DELTA, TAU, pick(np.eye(6)[:1], [np.nan], [1e-6], a))
    with pytest.raises(ValueError):
        PriorSpec(delta=-1.0)
    with pytest.raises(ValueError):
        idzorek_omega(np.ones(6), s, TAU, 0.0)


def test_bl9b_chi2_is_annualized_and_horizon_invariant() -> None:
    """Rev 1 R9: χ² equals the quadratic form on annual inputs; same value from daily or annual data."""
    s, w, a = setup()
    ps = views_for(s, a)
    bl = black_litterman(s, w, DELTA, TAU, ps)
    h = float(TRADING_DAYS)
    s_a, pi_a, q_a, om_a = s * h, bl.pi * h, ps.q * h, ps.omega * h
    r = q_a - ps.p @ pi_a
    a_ = ps.p @ (TAU * s_a) @ ps.p.T + np.diag(om_a)
    assert bl.chi2 == pytest.approx(float(r @ np.linalg.solve(a_, r)), rel=1e-10)
    ann = black_litterman(s_a, w, DELTA, TAU, pick(ps.p, q_a, om_a, a))
    assert ann.chi2 == pytest.approx(h * bl.chi2, rel=1e-10)  # the statistic scales with the horizon
    np.testing.assert_allclose(ann.mu_bl, h * bl.mu_bl, rtol=1e-10)  # the posterior is homogeneous
    assert bl.chi2_pvalue == pytest.approx(float(stats.chi2.sf(bl.chi2, df=bl.k)), rel=1e-12)
