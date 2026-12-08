"""Spec 06 §13.4 (H1–H4): HERC and the shared cluster cut."""

from __future__ import annotations

import numpy as np
import pytest
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st
from scipy.cluster.hierarchy import cut_tree, linkage
from scipy.spatial.distance import squareform

from quant_os.core.errors import OptimizationError
from quant_os.optimizers import (
    HERCSpec,
    allocate,
    build_tree,
    herc_weights,
    optimal_n_clusters,
)
from quant_os.optimizers.clustering import ClusterTree
from quant_os.risk.covariance import cov_to_corr
from quant_os.risk.tail import historical_var_es
from tests.opt_helpers import TICKERS, gaussian_scenarios, inputs, random_cov

SET = settings(max_examples=40, deadline=None, suppress_health_check=[HealthCheck.too_slow])


def _k_star_local(d: np.ndarray, z: np.ndarray) -> int:
    """Test-local transcription of the two-order difference to gap (Yue, Wang & Wei 2009)."""
    n = d.shape[0]
    if n <= 2:
        return n
    k_max = min(n, max(8, round(np.sqrt(n))))
    w = []
    for k in range(1, k_max + 1):
        lab = cut_tree(z, n_clusters=k)[:, 0]
        w.append(sum(squareform(d[np.ix_(lab == c, lab == c)], checks=False).mean()
                     for c in np.unique(lab) if (lab == c).sum() >= 2))
    w = np.array(w)
    return int(np.argmax(w[2:] + w[:-2] - 2 * w[1:-1])) + 2


def _random_distance(seed: int, n: int) -> tuple[np.ndarray, np.ndarray]:
    s = random_cov(n, seed)
    c = cov_to_corr(s)[0]
    d = np.sqrt(np.clip(0.5 * (1 - c), 0, None))
    np.fill_diagonal(d, 0.0)
    return d, linkage(squareform(d, checks=False), method="ward")


# ------------------------------------------------------------------------------- H1


def test_h1_single_cluster_is_inverse_variance() -> None:
    s = random_cov(6, 1)
    tree = build_tree(s, n_clusters=1)
    w = herc_weights(tree, cov=s)
    ivp = 1 / np.diag(s)
    np.testing.assert_allclose(w, ivp / ivp.sum(), rtol=1e-12)


def test_h1_diagonal_two_clusters_is_ivp() -> None:
    vols = np.array([0.002, 0.004, 0.006, 0.01, 0.015])
    s = np.diag(vols**2)
    tree = build_tree(s, n_clusters=2)
    w = herc_weights(tree, cov=s)
    ivp = 1 / vols**2
    np.testing.assert_allclose(w, ivp / ivp.sum(), rtol=1e-12)


@pytest.mark.parametrize("rho", [-0.5, 0.0, 0.7])
def test_h1_two_assets(rho: float) -> None:
    s1, s2 = 0.003, 0.012
    s = np.array([[s1**2, rho * s1 * s2], [rho * s1 * s2, s2**2]])
    w = herc_weights(build_tree(s), cov=s)
    assert w[0] == pytest.approx(s2**2 / (s1**2 + s2**2), rel=1e-12)


# ------------------------------------------------------------------------------- H2


@SET
@given(seed=st.integers(0, 10_000), n=st.integers(3, 15))
def test_h2_k_star_matches_formula_and_skfolio(seed: int, n: int) -> None:
    skstats = pytest.importorskip("skfolio.utils.stats")
    d, z = _random_distance(seed, n)
    k = optimal_n_clusters(d, z)
    assert k == _k_star_local(d, z)
    assert k == skstats.compute_optimal_n_clusters(d, z)
    assert 2 <= k <= min(n, 8)


def test_h2_small_n() -> None:
    assert optimal_n_clusters(np.zeros((1, 1)), np.zeros((0, 4))) == 1
    d = np.array([[0.0, 0.5], [0.5, 0.0]])
    assert optimal_n_clusters(d, linkage(squareform(d), "ward")) == 2


# ------------------------------------------------------------------------------- H3


def test_h3_hand_example_two_blocks() -> None:
    """Blocks {0,1} (ρ=0.8) and {2,3} (ρ=0.6), ρ=0 across; k=2.

    Inside a block: inverse-variance weights ``x ∝ σ⁻²``; block risk
    ``R_c = xᵀΣ_c x``; split ``α = 1 − R_A/(R_A + R_B) = R_B/(R_A + R_B)``.
    """
    v = np.array([0.01, 0.02, 0.005, 0.008])
    c = np.eye(4)
    c[0, 1] = c[1, 0] = 0.8
    c[2, 3] = c[3, 2] = 0.6
    s = c * np.outer(v, v)
    tree = build_tree(s, n_clusters=2, linkage_method="ward")
    assert tree.labels[0] == tree.labels[1] != tree.labels[2] == tree.labels[3]
    w = herc_weights(tree, cov=s)
    xa = (1 / v[:2] ** 2) / (1 / v[:2] ** 2).sum()
    xb = (1 / v[2:] ** 2) / (1 / v[2:] ** 2).sum()
    ra, rb = xa @ s[:2, :2] @ xa, xb @ s[2:, 2:] @ xb
    alpha = rb / (ra + rb)
    np.testing.assert_allclose(w, np.concatenate([alpha * xa, (1 - alpha) * xb]), rtol=0, atol=1e-12)


def test_h3_es_measure_uses_scenario_risk() -> None:
    s = random_cov(5, 2)
    r = gaussian_scenarios(s, 3000, 4)
    tree = build_tree(s, n_clusters=1)
    w = herc_weights(tree, risk_measure="es", scenarios=r, alpha=0.95)
    es = np.array([historical_var_es(r[:, i], 0.95).es for i in range(5)])
    np.testing.assert_allclose(w, (1 / es) / (1 / es).sum(), rtol=1e-12)


def test_h3_es_with_gains_in_tail_raises() -> None:
    r = np.column_stack([np.full(500, 0.001) + np.linspace(0, 1e-4, 500), np.linspace(-0.02, 0.02, 500)])
    tree = ClusterTree(linkage(np.array([0.5]), "ward"), np.array([[0, 0.5], [0.5, 0]]),
                       np.array([0, 1]), np.array([0, 1]), 2)
    with pytest.raises(OptimizationError, match="non-positive"):
        herc_weights(tree, risk_measure="es", scenarios=r, alpha=0.95)


# ------------------------------------------------------------------------------- H4


def test_h4_clustering_corr_equal_to_corr_is_identity() -> None:
    s = random_cov(8, 6)
    a = allocate(inputs(s, TICKERS[:8]), HERCSpec())
    b = allocate(inputs(s, TICKERS[:8], clustering_corr=cov_to_corr(s)[0]), HERCSpec())
    np.testing.assert_allclose(a.weights, b.weights, rtol=0, atol=1e-14)
    assert a.extras["order"] == b.extras["order"]


def test_h4_other_tree_keeps_contract() -> None:
    s = random_cov(8, 6)
    other = cov_to_corr(random_cov(8, 99))[0]
    a = allocate(inputs(s, TICKERS[:8]), HERCSpec())
    b = allocate(inputs(s, TICKERS[:8], clustering_corr=other), HERCSpec())
    assert a.extras["order"] != b.extras["order"] or a.extras["n_clusters"] != b.extras["n_clusters"]
    assert abs(b.weights.sum() - 1) <= 1e-8 and (b.weights >= 0).all()


def test_herc_rejects_non_positive_variance() -> None:
    s = np.diag([1e-4, 0.0, 1e-4])
    tree = ClusterTree(linkage(squareform(np.full((3, 3), 0.5) - np.diag([0.5] * 3)), "ward"),
                       np.zeros((3, 3)), np.arange(3), np.array([0, 1, 2]), 3)
    with pytest.raises(OptimizationError):
        herc_weights(tree, cov=s)


def test_herc_single_asset() -> None:
    tree = build_tree(np.array([[1e-4]]))
    assert herc_weights(tree, cov=np.array([[1e-4]])).tolist() == [1.0]
