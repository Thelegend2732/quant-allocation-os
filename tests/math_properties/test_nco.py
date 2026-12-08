"""Spec 06 §13.4 (N1–N4): Nested Clustered Optimization."""

from __future__ import annotations

import numpy as np
import pytest
from scipy.linalg import block_diag

from quant_os.core.errors import OptimizationError
from quant_os.optimizers import NCOSpec, allocate, build_tree, gmv_long_only, nco_weights
from quant_os.optimizers.nco import sub_optimize
from quant_os.optimizers.risk_budgeting import risk_budgeting_newton
from tests.opt_helpers import TICKERS, inputs, random_corr, random_cov


@pytest.mark.parametrize("inner", ["gmv", "erc"])
def test_n1_one_cluster_is_inner(inner: str) -> None:
    s = random_cov(6, 3)
    w, big_w = nco_weights(build_tree(s, n_clusters=1), s, inner=inner, outer="gmv")
    np.testing.assert_allclose(w, sub_optimize(s, inner), atol=1e-12)
    assert big_w.shape == (6, 1)


@pytest.mark.parametrize("outer", ["gmv", "erc"])
def test_n1_singletons_is_outer(outer: str) -> None:
    s = random_cov(6, 3)
    w, big_w = nco_weights(build_tree(s, n_clusters=6), s, inner="gmv", outer=outer)
    np.testing.assert_array_equal(np.sort(big_w.sum(axis=0)), np.ones(6))
    ref = gmv_long_only(s)[0] if outer == "gmv" else risk_budgeting_newton(s, np.full(6, 1 / 6)).weights
    np.testing.assert_allclose(w, ref, atol=1e-7)


def test_n2_block_diagonal_equals_gmv() -> None:
    v = np.array([0.004, 0.006, 0.005, 0.012, 0.015, 0.01])
    blk = np.full((3, 3), 0.7)
    np.fill_diagonal(blk, 1.0)
    c = block_diag(blk, blk * np.array([[1, 0.9, 0.8], [0.9, 1, 0.9], [0.8, 0.9, 1]]))
    s = c * np.outer(v, v)
    tree = build_tree(s, n_clusters=2)
    assert len(set(tree.labels[:3])) == 1 and len(set(tree.labels[3:])) == 1
    w, _ = nco_weights(tree, s, inner="gmv", outer="gmv")
    np.testing.assert_allclose(w, gmv_long_only(s)[0], atol=1e-7)


def test_n3_reduced_covariance() -> None:
    s = random_cov(10, 4)
    tree = build_tree(s, n_clusters=3)
    w, big_w = nco_weights(tree, s)
    red = big_w.T @ s @ big_w
    assert np.linalg.eigvalsh((red + red.T) / 2).min() > -1e-18
    v = np.linalg.lstsq(big_w, w, rcond=None)[0]
    np.testing.assert_allclose(big_w @ v, w, atol=1e-14)
    assert w @ s @ w == pytest.approx(v @ red @ v, rel=1e-12)


def test_n4_singular_covariance_rejected() -> None:
    s = random_cov(5, 1)
    with pytest.raises(OptimizationError, match="singular"):
        allocate(inputs(s, TICKERS[:5], is_singular=True), NCOSpec())


def test_nco_through_allocate_reports_structure() -> None:
    s = random_cov(9, 2)
    res = allocate(inputs(s, TICKERS[:9]), NCOSpec(inner="erc", outer="gmv"))
    assert res.extras["inner_weights"].shape == (9, res.extras["n_clusters"])
    assert abs(res.weights.sum() - 1) <= 1e-8 and (res.weights >= 0).all()
    assert res.method == "nco[erc,gmv]"
