"""Spec 02 Rev 2 R3–R4: optional ``clustering_corr`` for the HRP tree."""

from __future__ import annotations

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from quant_os.optimizers import hrp_weights
from quant_os.risk import CovarianceSpec, DetoneSpec, cov_to_corr, estimate_covariance, sample_covariance
from tests.risk_helpers import factor_returns, make_window


def _cov(seed: int = 1, n: int = 8):
    return sample_covariance(make_window(factor_returns(252, n, seed, k=3)))


def test_clustering_corr_equal_to_own_corr_is_identical() -> None:
    cov = _cov()
    a = hrp_weights(cov)
    b = hrp_weights(cov, clustering_corr=cov_to_corr(cov.matrix)[0])
    np.testing.assert_array_equal(a.weights, b.weights)
    assert a.order == b.order and b.params["clustering_corr"] is True


@settings(max_examples=20, deadline=None)
@given(st.integers(0, 5000), st.floats(1e-4, 1e4))
def test_detoned_tree_keeps_hrp_properties(seed, c) -> None:
    w = make_window(factor_returns(252, 8, seed, k=3))
    cov = sample_covariance(w)
    tree = cov_to_corr(estimate_covariance(w, CovarianceSpec(detone=DetoneSpec())).matrix)[0]
    res = hrp_weights(cov, clustering_corr=tree)
    assert (res.weights >= 0).all() and abs(res.weights.sum() - 1) <= 1e-8  # P1, P2
    scaled = cov.model_copy(update={"matrix": cov.matrix * c})
    np.testing.assert_allclose(hrp_weights(scaled, clustering_corr=tree).weights, res.weights,
                               rtol=1e-10, atol=1e-14)  # P4
    np.testing.assert_allclose(res.correlation, cov_to_corr(cov.matrix)[0])  # bisection side


def test_different_tree_changes_order() -> None:
    cov = _cov(seed=4)
    base = hrp_weights(cov)
    rng = np.random.default_rng(0)
    a = rng.standard_normal((8, 8))
    other = cov_to_corr(a @ a.T + np.eye(8))[0]
    res = hrp_weights(cov, clustering_corr=other)
    assert res.order != base.order
    assert abs(res.weights.sum() - 1) <= 1e-8


def test_clustering_corr_subset_when_degenerate_excluded() -> None:
    x = factor_returns(252, 5, seed=2)
    x[:, 1] = 0.0
    cov = sample_covariance(make_window(x))
    corr = np.eye(5)
    res = hrp_weights(cov, on_degenerate="exclude", clustering_corr=corr)
    assert res.weight_map()["A01"] == 0.0 and abs(res.weights.sum() - 1) <= 1e-8


@pytest.mark.parametrize(("bad", "msg"), [
    (np.eye(7), "shape"),
    (np.full((8, 8), np.nan), "non-finite"),
    (np.triu(np.full((8, 8), 0.3), 1) + np.eye(8), "symmetric"),
    (2 * np.eye(8), "unit diagonal"),
    (np.full((8, 8), 1.5) - 0.5 * np.eye(8), "\\[-1, 1\\]"),
])
def test_malformed_clustering_corr_raises(bad, msg) -> None:
    with pytest.raises(ValueError, match=msg):
        hrp_weights(_cov(), clustering_corr=bad)
