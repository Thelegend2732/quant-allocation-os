"""Spec 09 §12.4: regime-switching Monte Carlo and multi-horizon risk (M1–M10, E9, E10, E13, E14)."""

from __future__ import annotations

import warnings

import numpy as np
import pytest
from hypothesis import given
from hypothesis import settings as hsettings
from hypothesis import strategies as st
from scipy import stats

from quant_os.core.errors import NumericalWarning
from quant_os.risk.tail import historical_var_es
from quant_os.simulation.garch import GarchParams
from quant_os.simulation.horizon_risk import horizon_risk, weighted_var_es
from quant_os.simulation.regime_mc import (
    MCSpec,
    ResidualPools,
    regime_inputs,
    simulate_paths,
    simulate_regime_paths,
)

ASSETS = ("A", "B", "C")
A3 = np.array([[0.9, 0.08, 0.02], [0.1, 0.8, 0.1], [0.05, 0.15, 0.8]])


def _pools(n: int = 900, k: int = 3, seed: int = 0) -> ResidualPools:
    rng = np.random.default_rng(seed)
    lab = np.repeat(np.arange(k), n // k)
    rho = np.where(lab == k - 1, 0.8, 0.0)[:, None] if k > 1 else 0.0  # stress pool: co-moving assets
    z = np.sqrt(1 - rho) * rng.standard_normal((n, 3)) + np.sqrt(rho) * rng.standard_normal((n, 1))
    z = z * (1.0 + 0.5 * lab)[:, None]  # scales differ too (removed by the per-pool rescaling)
    probs = np.eye(k)[lab]
    return ResidualPools(assets=ASSETS, dates=np.arange(n).astype("datetime64[D]"), z=z, labels=lab, probs=probs,
                         n_states=k)


def _garch(a: float = 0.05, g: float = 0.05, b: float = 0.9) -> list[GarchParams]:
    return [GarchParams(asset=x, mu=1e-4, omega=1e-6, alpha=a, gamma=g, beta=b, nu=8.0) for x in ASSETS]


@pytest.mark.slow
def test_m1_regime_frequencies() -> None:
    q = np.array([0.2, 0.5, 0.3])
    s = simulate_regime_paths(q, A3, 3, np.random.default_rng(0).random((200_000, 3)))
    f0 = np.bincount(s[:, 0], minlength=3)
    assert stats.chisquare(f0, 200_000 * q).pvalue > 0.001
    for i in range(3):  # transition rows (non-temporal)
        nxt = s[s[:, 0] == i, 1]
        assert stats.chisquare(np.bincount(nxt, minlength=3), nxt.size * A3[i]).pvalue > 0.001
    q2, a2 = regime_inputs("current", np.array([0.1, 0.7, 0.2]), q, A3)
    s2 = simulate_regime_paths(q2, a2, 3, np.random.default_rng(1).random((1000, 3)))
    assert np.all(s2 == 1)


def test_e10_zero_probability_states_never_drawn() -> None:
    s = simulate_regime_paths(np.array([0.0, 1.0, 0.0]), np.array([[1, 0, 0], [0, 1, 0], [0, 0, 1.0]]), 3,
                              np.random.default_rng(0).random((5000, 3)))
    assert np.all(s == 1)


def test_m2_determinism_and_prefix_extension() -> None:
    kw = dict(assets=ASSETS, q=np.array([0.3, 0.4, 0.3]), transmat=A3, garch=_garch(),
              sigma2_next=np.full(3, 1e-4), pools=_pools())
    a = simulate_paths(MCSpec(n_paths=1500, seed=3), **kw)
    b = simulate_paths(MCSpec(n_paths=1500, seed=3), **kw)
    c = simulate_paths(MCSpec(n_paths=3000, seed=3), **kw)
    assert np.array_equal(a.log_returns, b.log_returns)
    assert np.array_equal(a.log_returns, c.log_returns[:1500])
    g = simulate_paths(MCSpec(kernel="gaussian", n_paths=1500, seed=3), assets=ASSETS, q=np.ones(1),
                       transmat=np.ones((1, 1)), mu=np.zeros((1, 3)), cov=np.eye(3)[None] * 1e-4)
    g2 = simulate_paths(MCSpec(kernel="gaussian", n_paths=2500, seed=3), assets=ASSETS, q=np.ones(1),
                        transmat=np.ones((1, 1)), mu=np.zeros((1, 3)), cov=np.eye(3)[None] * 1e-4)
    assert np.array_equal(g.log_returns, g2.log_returns[:1500])


def test_m3_gaussian_k1_moments() -> None:
    mu = np.array([[2e-4, 1e-4, -1e-4]])
    c = np.array([[1e-4, 3e-5, 0], [3e-5, 2e-4, 1e-5], [0, 1e-5, 5e-5]])
    p = simulate_paths(MCSpec(kernel="gaussian", n_paths=40_000, horizon=21, seed=1), assets=ASSETS, q=np.ones(1),
                       transmat=np.ones((1, 1)), mu=mu, cov=c[None])
    x = p.log_returns.sum(axis=1)
    se = np.sqrt(np.diag(21 * c) / 40_000)
    assert np.all(np.abs(x.mean(axis=0) - 21 * mu[0]) < 4 * se)
    assert np.allclose(np.cov(x.T), 21 * c, rtol=0.05, atol=4e-5)


def test_m4_gaussian_es_close_to_analytic() -> None:
    c = np.eye(3) * 1e-4
    w = np.array([1.0, 0.0, 0.0])  # single asset: L = 1 − e^x, x ~ N(0, 10σ²), exact log-normal ES
    p = simulate_paths(MCSpec(kernel="gaussian", n_paths=50_000, horizon=10, seed=2), assets=ASSETS, q=np.ones(1),
                       transmat=np.ones((1, 1)), mu=np.zeros((1, 3)), cov=c[None])
    r = horizon_risk(p, w, horizons=(10,), alphas=(0.95,))[0]
    s_ = np.sqrt(10 * 1e-4)
    za = stats.norm.ppf(0.95)
    es = 1.0 - np.exp(s_ ** 2 / 2) * stats.norm.cdf(-za - s_) / 0.05
    assert abs(r.es - es) < 3 * r.es_se
    assert abs(r.var - (1.0 - np.exp(-s_ * za))) < 0.002


def test_m5_fhs_without_dynamics_is_iid_bootstrap() -> None:
    pools = _pools(k=1, n=600)
    g0 = [GarchParams(asset=x, mu=0.0, omega=1e-4, alpha=0.0, gamma=0.0, beta=0.0) for x in ASSETS]
    p = simulate_paths(MCSpec(n_paths=500, horizon=5, seed=4), assets=ASSETS, q=np.ones(1), transmat=np.ones((1, 1)),
                       garch=g0, sigma2_next=np.full(3, 1e-4), pools=pools)
    z = p.log_returns / 1e-2
    rows = pools.z / np.sqrt((pools.z ** 2).mean(axis=0))  # unit-second-moment rescaling of the pool
    match = (np.abs(z[..., None, :] - rows[None, None]).max(axis=-1) < 1e-12).any(axis=-1)
    assert match.all()  # every simulated day is a whole pool day (synchronous resampling, P2)


def test_m6_simple_returns_and_truncation() -> None:
    kw = dict(assets=ASSETS, q=np.array([0.3, 0.4, 0.3]), transmat=A3, garch=_garch(),
              sigma2_next=np.full(3, 4e-4), pools=_pools())
    p = simulate_paths(MCSpec(n_paths=1000, seed=5), **kw)
    for h in (1, 10, 21, 63):
        assert np.all(p.simple_horizon(h) > -1.0)
    assert np.allclose(p.simple_horizon(1), np.expm1(p.log_returns[:, 0]))
    with pytest.raises(ValueError):
        p.simple_horizon(64)  # E13
    with pytest.raises(ValueError):
        MCSpec(horizon=64)


@hsettings(max_examples=20, deadline=None)
@given(st.integers(0, 1000))
def test_m7_es_ge_var_and_euler(seed: int) -> None:
    kw = dict(assets=ASSETS, q=np.array([0.3, 0.4, 0.3]), transmat=A3, garch=_garch(),
              sigma2_next=np.full(3, 1e-4), pools=_pools())
    p = simulate_paths(MCSpec(n_paths=2000, seed=seed), **kw)
    w = np.random.default_rng(seed).dirichlet(np.ones(3))
    for r in horizon_risk(p, w):
        assert r.es >= r.var - 1e-15
        assert np.isclose(r.component_es.sum(), r.es, rtol=1e-10, atol=1e-14)


def test_m8_certain_stress_raises_es() -> None:
    kw = dict(assets=ASSETS, transmat=np.eye(3), garch=_garch(), sigma2_next=np.full(3, 1e-4), pools=_pools())
    w = np.full(3, 1 / 3)
    calm = simulate_paths(MCSpec(n_paths=5000, horizon=21, seed=6), q=np.array([1.0, 0, 0]), **kw)
    stress = simulate_paths(MCSpec(n_paths=5000, horizon=21, seed=6), q=np.array([0, 0, 1.0]), **kw)
    es = [horizon_risk(x, w, horizons=(21,), alphas=(0.99,))[0].es for x in (calm, stress)]
    assert es[1] > es[0]


@hsettings(max_examples=40, deadline=None)
@given(st.integers(0, 10_000), st.integers(20, 300), st.sampled_from([0.9, 0.95, 0.975, 0.99]))
def test_m9_weighted_tail_estimator(seed: int, n: int, a: float) -> None:
    rng = np.random.default_rng(seed)
    x = rng.standard_normal(n)
    v, e = weighted_var_es(x, np.full(n, 1.0 / n), a)
    ref = historical_var_es(x, a, kind="losses")
    assert np.isclose(v[0], ref.var) and np.isclose(e[0], ref.es)
    k = rng.integers(1, 4, n)  # integer weights = replicated sample
    v2, e2 = weighted_var_es(x, k / k.sum(), a)
    ref2 = historical_var_es(np.repeat(x, k), a, kind="losses")
    assert np.isclose(v2[0], ref2.var) and np.isclose(e2[0], ref2.es)


@pytest.mark.slow
def test_m10_exact_mixture_equals_mc_limit() -> None:
    pools = _pools()
    q = np.array([0.2, 0.3, 0.5])
    g = _garch()
    s2 = np.full(3, 1e-4)
    w = np.array([0.5, 0.3, 0.2])
    p = simulate_paths(MCSpec(n_paths=200_000, horizon=1, seed=7), assets=ASSETS, q=q, transmat=A3, garch=g,
                       sigma2_next=s2, pools=pools)
    loss_mc = -(p.simple_horizon(1) @ w)
    from quant_os.simulation.backtest import mixture_support

    zs, pr, _ = mixture_support(pools, q)
    lx = -(np.expm1(1e-4 + 1e-2 * zs) @ w)
    v, e = weighted_var_es(lx, pr, 0.99)
    ref = historical_var_es(loss_mc, 0.99, kind="losses")
    from quant_os.risk.tail import _mc_se

    assert abs(ref.es - e[0]) < 3 * _mc_se(loss_mc, 0.99) + 1e-4


def test_pool_rescaling_keeps_effective_persistence_below_one() -> None:
    from quant_os.simulation.regime_mc import effective_persistence, pool_index, pool_scales

    pools = _pools()
    rows, wts, _ = pool_index(pools)
    sc = pool_scales(pools, rows, wts)
    for k, rk in enumerate(rows):
        assert np.allclose(((pools.z[rk] * sc[k]) ** 2).mean(axis=0), 1.0)
    raw, sim = effective_persistence(_garch(), pools)
    assert np.allclose(sim, 0.975) and np.all(np.abs(raw - 0.975) < 0.03)  # γ' restores the fitted π (P3)


def test_simulated_variance_mean_reverts_with_skewed_pools() -> None:
    rng = np.random.default_rng(3)
    z = rng.standard_normal((3000, 3))
    z = np.where(z < 0, 1.4 * z, 0.7 * z)  # left-skewed residuals: κ > 1/2 after rescaling
    pools = ResidualPools(assets=ASSETS, dates=np.arange(3000).astype("datetime64[D]"), z=z,
                          labels=np.zeros(3000, dtype=int), probs=np.ones((3000, 1)), n_states=1)
    g = [GarchParams(asset=x, mu=0.0, omega=2e-6, alpha=0.0, gamma=0.2, beta=0.88) for x in ASSETS]
    lr_bar = 2e-6 / (1 - 0.98)
    p = simulate_paths(MCSpec(n_paths=20_000, seed=1), assets=ASSETS, q=np.ones(1), transmat=np.ones((1, 1)),
                       garch=g, sigma2_next=np.full(3, 4 * lr_bar), pools=pools)
    v = (p.log_returns ** 2).mean(axis=0)  # (h, N)
    assert np.all(v[-1] < v[0])  # high starting variance decays toward σ̄²


def test_e9_small_pool_falls_back_and_e14_k1() -> None:
    pools = _pools(n=300)  # 100 days per regime < MC_MIN_POOL
    kw = dict(assets=ASSETS, q=np.array([0.3, 0.4, 0.3]), transmat=A3, garch=_garch(), sigma2_next=np.full(3, 1e-4),
              pools=pools)
    with pytest.warns(NumericalWarning):
        p = simulate_paths(MCSpec(n_paths=200, seed=1), **kw)
    assert len(p.flags) == 3
    k1 = simulate_paths(MCSpec(n_paths=200, seed=1, regime="none"), assets=ASSETS, q=np.ones(1),
                        transmat=np.ones((1, 1)), garch=_garch(), sigma2_next=np.full(3, 1e-4), pools=_pools())
    assert np.all(k1.states == 0)


def test_soft_pools_and_dirty_inputs() -> None:
    pools = _pools()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", NumericalWarning)
        p = simulate_paths(MCSpec(n_paths=300, seed=2, soft_pools=True), assets=ASSETS, q=np.array([0, 0, 1.0]),
                           transmat=np.eye(3), garch=_garch(), sigma2_next=np.full(3, 1e-4), pools=pools)
    assert np.isfinite(p.log_returns).all()
    with pytest.raises(ValueError):
        simulate_paths(MCSpec(n_paths=10), assets=ASSETS, q=np.ones(3) / 3, transmat=A3)  # no GARCH / pools
    bad = _pools().z.copy()
    bad[0, 0] = np.nan
    with pytest.raises(ValueError):
        ResidualPools(assets=ASSETS, dates=np.arange(900).astype("datetime64[D]"), z=bad,
                      labels=np.zeros(900, dtype=int), probs=np.ones((900, 1)), n_states=1)
    with pytest.raises(ValueError):
        simulate_regime_paths(np.array([-0.1, 1.1]), np.eye(2), 1, np.zeros((3, 1)))
