"""Spec 04 §11.2 W1: EWMA weights, effective sample size and limits."""

from __future__ import annotations

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from quant_os.core.constants import DEFAULT_EWMA_HALF_LIFE
from quant_os.risk import ewma_covariance, ewma_weights
from tests.risk_helpers import factor_returns


@settings(max_examples=40, deadline=None)
@given(st.integers(1, 500), st.floats(0.5, 1e4))
def test_weights_sum_to_one_and_increase_toward_last_row(t, h) -> None:
    w, lam = ewma_weights(t, h)
    assert w.shape == (t,) and abs(w.sum() - 1.0) <= 1e-12
    assert np.all(np.diff(w) >= 0.0)
    assert lam == pytest.approx(2 ** (-1 / h))
    if t > 1:  # one half-life apart = half the weight
        k = int(round(h))
        if 1 <= k < t:
            assert w[-1 - k] / w[-1] == pytest.approx(lam**k, rel=1e-9)


def test_n_eff_closed_form() -> None:
    t, h = 252, DEFAULT_EWMA_HALF_LIFE
    res = ewma_covariance(factor_returns(t, 3), half_life=h)
    lam = 2 ** (-1 / h)
    closed = (1 - lam**t) ** 2 * (1 - lam**2) / ((1 - lam) ** 2 * (1 - lam ** (2 * t)))
    assert res.n_eff == pytest.approx(closed, rel=1e-10)
    assert res.n_eff == pytest.approx(160.395, abs=1e-3)


def test_infinite_half_life_is_uncentered_sample() -> None:
    x = factor_returns(200, 5, seed=2)
    res = ewma_covariance(x, half_life=1e12)
    np.testing.assert_allclose(res.matrix, x.T @ x / 200, rtol=1e-9)
    assert res.n_eff == pytest.approx(200, rel=1e-9)


def test_tiny_half_life_is_last_outer_product() -> None:
    x = factor_returns(50, 4, seed=3)
    res = ewma_covariance(x, half_life=1e-3)
    np.testing.assert_allclose(res.matrix, np.outer(x[-1], x[-1]), rtol=1e-12)
    assert np.linalg.matrix_rank(res.matrix) == 1 and res.n_eff == pytest.approx(1.0)


def test_explicit_sum_and_symmetry() -> None:
    x = factor_returns(30, 3, seed=4)
    res = ewma_covariance(x, half_life=7.0)
    lam = 2 ** (-1 / 7.0)
    w = np.array([lam ** (29 - i) for i in range(30)])
    w /= w.sum()
    ref = sum(w[i] * np.outer(x[i], x[i]) for i in range(30))
    np.testing.assert_allclose(res.matrix, ref, rtol=1e-12)
    assert np.array_equal(res.matrix, res.matrix.T)


def test_validation() -> None:
    with pytest.raises(ValueError, match="half_life"):
        ewma_weights(10, 0.0)
    with pytest.raises(ValueError, match="non-finite"):
        ewma_covariance(np.array([[np.nan, 1.0]]), half_life=5.0)
