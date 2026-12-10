"""Spec 09 §12.3: GJR-GARCH(1,1)-t (G1–G6, P3 stationarity, E8)."""

from __future__ import annotations

import numpy as np
import pytest
from hypothesis import given
from hypothesis import settings as hsettings
from hypothesis import strategies as st

from quant_os.core.errors import InsufficientDataError, NumericalError
from quant_os.simulation.garch import (
    PI_MAX,
    GarchParams,
    ewma_params,
    fit_gjr_garch,
    forecast_variance,
    garch_filter,
    simulate_variance,
    variance_path,
)


def _loop_variance(eps: np.ndarray, om: float, a: float, g: float, b: float, s1: float) -> np.ndarray:
    out = [s1]
    for e in eps[:-1]:  # oracle: sequential recursion (test only)
        out.append(om + (a + g * (e < 0)) * e * e + b * out[-1])
    return np.array(out)


def simulate_gjr(n: int, mu: float, om: float, a: float, g: float, b: float, nu: float, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    z = rng.standard_t(nu, n) * np.sqrt((nu - 2) / nu)
    x = np.empty(n)
    s2 = om / (1 - a - g / 2 - b)
    for t in range(n):  # oracle simulation (test only)
        e = np.sqrt(s2) * z[t]
        x[t] = mu + e
        s2 = om + (a + g * (e < 0)) * e * e + b * s2
    return x


@hsettings(max_examples=50, deadline=None)
@given(st.integers(0, 10_000), st.floats(0.0, 0.2), st.floats(0.0, 0.2), st.floats(0.0, 0.95))
def test_g1_lfilter_matches_loop(seed: int, a: float, g: float, b: float) -> None:
    eps = np.random.default_rng(seed).normal(0, 0.01, 400)
    v = variance_path(eps, 1e-6, a, g, b, 1e-4)
    assert np.allclose(v, _loop_variance(eps, 1e-6, a, g, b, 1e-4), rtol=1e-12, atol=0)


@hsettings(max_examples=40, deadline=None)
@given(st.integers(0, 10_000), st.floats(0.0, 0.2), st.floats(0.0, 0.3), st.floats(0.0, 0.95))
def test_g2_closed_form_simulated_variance(seed: int, a: float, g: float, b: float) -> None:
    rng = np.random.default_rng(seed)
    z = rng.standard_normal((7, 30, 3))
    s1 = np.array([1e-4, 4e-4, 2e-5])
    om = np.array([1e-6, 2e-6, 5e-7])
    sim = simulate_variance(np.full(3, a), np.full(3, g), np.full(3, b), om, z, s1)
    ref = np.empty_like(sim)
    ref[:, 0] = s1
    for s in range(1, 30):  # oracle loop (test only)
        c = (a + g * (z[:, s - 1] < 0)) * z[:, s - 1] ** 2 + b
        ref[:, s] = om + c * ref[:, s - 1]
    assert np.allclose(sim, ref, rtol=1e-9, atol=1e-18)


@pytest.mark.slow
def test_g3_parameter_recovery() -> None:
    est = np.array([[(p := fit_gjr_garch(simulate_gjr(5000, 3e-4, 2e-6, 0.04, 0.10, 0.88, 7.0, s))).alpha,
                     p.gamma, p.beta, p.nu] for s in range(10)])
    m = est.mean(axis=0)
    assert abs(m[0] - 0.04) < 0.02 and abs(m[1] - 0.10) < 0.04 and abs(m[2] - 0.88) < 0.03
    assert 5.0 < m[3] < 10.0


def test_g4_special_cases() -> None:
    eps = np.random.default_rng(1).normal(0, 0.01, 200)
    v_garch = variance_path(eps, 1e-6, 0.08, 0.0, 0.9, 1e-4)
    assert np.allclose(v_garch, _loop_variance(eps, 1e-6, 0.08, 0.0, 0.9, 1e-4))
    s1 = 1e-6 / (1 - 0.9)
    v_const = variance_path(eps, 1e-6, 0.0, 0.0, 0.9, s1)
    assert np.allclose(v_const, s1, rtol=1e-12)


def test_g5_fit_unit_variance_residuals_and_stationarity() -> None:
    x = simulate_gjr(4000, 2e-4, 3e-6, 0.05, 0.08, 0.86, 6.0, 4)
    p = fit_gjr_garch(x, asset="X")
    s2, z, nxt = garch_filter(x, p)
    assert abs(z.var() - 1.0) < 0.1 and abs(z.mean()) < 0.05
    assert p.persistence <= PI_MAX + 1e-12 and p.alpha >= 0 and p.gamma >= 0 and p.beta >= 0 and p.omega > 0
    assert np.isclose(nxt, forecast_variance(p, s2[-1], x[-1] - p.mu))
    # P3: an integrated process still yields a fit strictly inside the stationary region.
    rng = np.random.default_rng(9)
    s2i, xi = 1e-4, np.empty(3000)
    for t in range(3000):  # oracle IGARCH simulation (test only)
        e = np.sqrt(s2i) * rng.standard_normal()
        xi[t] = e
        s2i = 1e-7 + 0.1 * e * e + 0.9 * s2i
    pi = fit_gjr_garch(xi)
    assert pi.persistence <= PI_MAX + 1e-12 and np.isfinite(pi.long_run_variance)


@hsettings(max_examples=20, deadline=None)
@given(st.integers(0, 1000), st.integers(600, 900))
def test_g6_pit_filter(seed: int, cut: int) -> None:
    x = np.random.default_rng(seed).normal(0, 0.01, 1000)
    p = GarchParams(mu=1e-4, omega=2e-6, alpha=0.05, gamma=0.1, beta=0.85, nu=7.0, sigma2_init=1e-4)
    s2a, za, _ = garch_filter(x, p)
    y = x.copy()
    y[cut:] = np.random.default_rng(seed + 1).normal(0, 0.05, 1000 - cut)
    s2b, zb, _ = garch_filter(y, p)
    assert np.array_equal(s2a[: cut + 1], s2b[: cut + 1])  # σ²_{s|s−1} for s ≤ cut uses ε up to cut − 1
    _, _, n1 = garch_filter(x[:cut], p)
    assert np.isclose(n1, s2a[cut])


def test_e8_dirty_inputs_and_ewma_fallback() -> None:
    with pytest.raises(InsufficientDataError):
        fit_gjr_garch(np.random.default_rng(0).normal(0, 0.01, 100))
    x = np.random.default_rng(0).normal(0, 0.01, 800)
    x[300] = np.nan
    with pytest.raises(InsufficientDataError):
        fit_gjr_garch(x)
    with pytest.raises(NumericalError):
        fit_gjr_garch(np.zeros(800))
    e = ewma_params(np.random.default_rng(0).normal(0, 0.01, 100), "Y")
    assert e.kind == "ewma" and np.isclose(e.alpha + e.beta, 1.0) and e.omega == 0.0
    s2, _, nxt = garch_filter(np.random.default_rng(1).normal(0, 0.01, 100), e)
    assert np.all(s2 > 0) and nxt > 0
