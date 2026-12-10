"""Spec 09 §12.2: hypothetical shocks and reverse stress (H1–H5, E3–E6)."""

from __future__ import annotations

import warnings

import numpy as np
import pytest
from hypothesis import given
from hypothesis import settings as hsettings
from hypothesis import strategies as st

from quant_os.core.errors import NumericalError, NumericalWarning
from quant_os.simulation.shocks import SHOCKS, Shock, apply_shock, conditional_moments, reverse_stress

ASSETS = ("SPY", "TLT", "HYG", "GLD", "IEF")


def _spd(seed: int, n: int = 5) -> np.ndarray:
    g = np.random.default_rng(seed).normal(0, 0.01, (n, n + 3))
    return g @ g.T / (n + 3) + 1e-6 * np.eye(n)


@hsettings(max_examples=50, deadline=None)
@given(st.integers(0, 10_000), st.floats(-0.5, 0.5), st.floats(-0.3, 0.3))
def test_h1_conditional_mean_closed_form(seed: int, x1: float, x2: float) -> None:
    c = _spd(seed)
    sh = Shock(key="s", assets=("SPY", "TLT"), returns=(x1, x2), horizon=21)
    w = np.random.default_rng(seed).dirichlet(np.ones(5))
    res = apply_shock(w, ASSETS, sh, c)
    f, u = [0, 1], [2, 3, 4]
    ch = 21 * c
    lf = np.log1p([x1, x2])
    mu = ch[np.ix_(u, f)] @ np.linalg.inv(ch[np.ix_(f, f)]) @ lf
    assert np.allclose(res.asset_returns[f], [x1, x2], atol=0)
    assert np.allclose(res.asset_returns[u], np.expm1(mu), atol=1e-12)
    assert np.isclose(res.pnl, w @ res.asset_returns) and np.isclose(res.contributions.sum(), res.pnl)


def test_h2_diagonal_no_spillover() -> None:
    c = np.diag([1e-4, 2e-4, 3e-4, 1e-4, 5e-5])
    res = apply_shock(np.full(5, 0.2), ASSETS, SHOCKS[0], c)
    assert np.allclose(res.asset_returns[1:], 0.0)
    m = np.full(5, 1e-4)
    res_m = apply_shock(np.full(5, 0.2), ASSETS, SHOCKS[0], c, mean=m)
    assert np.allclose(res_m.asset_returns[1:], np.expm1(21 * 1e-4))


def test_h3_perfect_correlation_moves_by_beta() -> None:
    s = np.array([0.01, 0.02, 0.015, 0.01, 0.005])
    c = np.outer(s, s) + np.diag([0, 0, 0, 1e-4, 1e-4])  # SPY, TLT, HYG perfectly correlated
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", NumericalWarning)
        res = apply_shock(np.full(5, 0.2), ASSETS, Shock(key="s", assets=("SPY",), returns=(-0.2,)), c)
    lf = np.log(0.8)
    assert np.isclose(np.log1p(res.asset_returns[1]), lf * 0.02 / 0.01)
    assert np.isclose(np.log1p(res.asset_returns[2]), lf * 0.015 / 0.01)


@hsettings(max_examples=50, deadline=None)
@given(st.integers(0, 10_000), st.floats(0.01, 0.5), st.floats(0.1, 10.0))
def test_h4_reverse_stress_optimal_and_scale(seed: int, loss: float, scale: float) -> None:
    c = _spd(seed)
    g = np.random.default_rng(seed)
    w = g.dirichlet(np.ones(5))
    rs = reverse_stress(w, c, loss)
    assert np.isclose(w @ rs.log_moves, -loss, atol=1e-12)
    ch = 21 * c
    inv = np.linalg.inv(ch)
    d_star = np.sqrt(rs.log_moves @ inv @ rs.log_moves)
    assert np.isclose(d_star, rs.distance, rtol=1e-9)
    for _ in range(20):  # random feasible moves are never more plausible
        x = g.normal(0, 0.1, 5)
        x = x - (w @ x + loss) * w / (w @ w)
        assert x @ inv @ x >= d_star ** 2 * (1 - 1e-9)
    rs2 = reverse_stress(w, scale * c, loss)
    assert np.allclose(rs2.log_moves, rs.log_moves, atol=1e-12)
    assert np.isclose(rs2.distance, rs.distance / np.sqrt(scale))


@hsettings(max_examples=40, deadline=None)
@given(st.integers(0, 10_000))
def test_h5_conditional_cov_psd_and_band(seed: int) -> None:
    c = _spd(seed)
    _, cu, _ = conditional_moments(21 * c, [0, 1], np.log1p([-0.1, 0.05]))
    assert np.linalg.eigvalsh(cu).min() >= -1e-14
    res = apply_shock(np.full(5, 0.2), ASSETS, SHOCKS[1], c)
    assert res.pnl_band[0] <= res.pnl <= res.pnl_band[1]


def test_e3_e4_e5_e6() -> None:
    c = _spd(1)
    with pytest.raises(ValueError):
        apply_shock(np.full(5, 0.2), ASSETS, Shock(key="s", assets=("EEM",), returns=(-0.2,)), c)
    with pytest.raises(ValueError):
        Shock(key="s", assets=("SPY",), returns=(-1.0,))
    sing = c.copy()
    sing[1, :] = sing[0, :]
    sing[:, 1] = sing[:, 0]
    with pytest.warns(NumericalWarning):
        apply_shock(np.full(5, 0.2), ASSETS, Shock(key="s", assets=("SPY", "TLT"), returns=(-0.1, -0.1)), sing)
    with pytest.raises(NumericalError):
        reverse_stress(np.array([0, 0, 0, 0, 1.0]), np.diag([1e-4, 1e-4, 1e-4, 1e-4, 0.0]), 0.1)
    with pytest.raises(ValueError):
        reverse_stress(np.full(5, 0.2), c[:4, :4], 0.1)


def test_library_is_well_formed() -> None:
    assert len(SHOCKS) == 8 and len({s.key for s in SHOCKS}) == 8
    assert all(s.horizon == 21 for s in SHOCKS)
