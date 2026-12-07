"""Spec 02 §4, §6, §7.1: HRP mathematical properties and edge cases."""

from __future__ import annotations

import warnings

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from scipy.cluster.hierarchy import cophenet, leaves_list, linkage
from scipy.spatial.distance import squareform

from quant_os.core.constants import VAR_FLOOR, WEIGHT_SUM_TOL, WEIGHT_ZERO_THRESHOLD
from quant_os.core.errors import DegenerateAssetError, InsufficientDataError, NumericalWarning
from quant_os.optimizers import hrp_tree, hrp_weights, ivp_weights, recursive_bisection
from quant_os.risk import Covariance

METHODS = ("single", "complete", "average", "ward")
INPUTS = ("distance_of_distances", "distance")


def names(n: int) -> tuple[str, ...]:
    return tuple(f"A{i:02d}" for i in range(n))


def random_cov(seed: int, n: int, *, scale_spread: float = 3.0) -> np.ndarray:
    """Random PSD covariance ``AᵀA/k + εI`` with heterogeneous volatilities."""
    rng = np.random.default_rng(seed)
    a = rng.normal(size=(n + 3, n))
    c = a.T @ a / (n + 3) + 0.05 * np.eye(n)
    vol = 0.01 * np.exp(rng.uniform(-1, 1, n) * np.log(scale_spread))
    d = np.sqrt(np.diag(c))
    return (c / np.outer(d, d)) * np.outer(vol, vol)


def make_cov(matrix: np.ndarray, assets: tuple[str, ...] | None = None, **kw) -> Covariance:
    m = np.array(matrix, dtype=np.float64)
    return Covariance(matrix=m, assets=assets or names(m.shape[0]), n_obs=252, **kw)


def run(matrix: np.ndarray, assets: tuple[str, ...] | None = None, **kw) -> np.ndarray:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", NumericalWarning)
        return hrp_weights(make_cov(matrix, assets), **kw).weights


cov_cases = st.tuples(st.integers(0, 2**32 - 1), st.integers(1, 12))
options = st.tuples(st.sampled_from(METHODS), st.sampled_from(INPUTS)).filter(
    lambda o: not (o[0] == "ward" and o[1] == "distance")
)


# ---------------------------------------------------------------- P1, P2


@settings(max_examples=150, deadline=None)
@given(case=cov_cases, opt=options)
def test_weights_nonnegative_and_fully_invested(case, opt) -> None:
    seed, n = case
    w = run(random_cov(seed, n), linkage_method=opt[0], linkage_input=opt[1])
    assert w.shape == (n,) and w.dtype == np.float64
    assert np.isfinite(w).all()
    assert (w >= 0).all()  # P1
    assert abs(w.sum() - 1.0) <= WEIGHT_SUM_TOL  # P2


# ---------------------------------------------------------------- P3 (Rev 1 R1)


@settings(max_examples=150, deadline=None)
@given(case=cov_cases, perm_seed=st.integers(0, 2**32 - 1), opt=options)
def test_permutation_invariance_of_public_api(case, perm_seed, opt) -> None:
    seed, n = case
    sigma = random_cov(seed, n)
    a = names(n)
    p = np.random.default_rng(perm_seed).permutation(n)
    w = run(sigma, a, linkage_method=opt[0], linkage_input=opt[1])
    wp = run(sigma[np.ix_(p, p)], tuple(a[i] for i in p), linkage_method=opt[0], linkage_input=opt[1])
    np.testing.assert_allclose(wp, w[p], rtol=0, atol=1e-12)


def test_permutation_invariance_with_ties() -> None:
    sigma = np.full((4, 4), 0.3e-4) + np.eye(4) * 0.7e-4  # all pairwise distances tied
    a = ("D", "B", "A", "C")
    for p in ([0, 1, 2, 3], [3, 2, 1, 0], [2, 0, 3, 1]):
        w = dict(zip(a, run(sigma, a), strict=True))
        pa = tuple(a[i] for i in p)
        wp = dict(zip(pa, run(sigma[np.ix_(p, p)], pa), strict=True))
        assert w == wp


@settings(max_examples=100, deadline=None)
@given(case=st.tuples(st.integers(0, 2**32 - 1), st.integers(2, 12)), perm_seed=st.integers(0, 2**32 - 1))
def test_core_tree_is_permutation_equivariant(case, perm_seed) -> None:
    seed, n = case
    sigma = random_cov(seed, n)
    p = np.random.default_rng(perm_seed).permutation(n)
    _, z, _ = hrp_tree(sigma)
    _, zp, _ = hrp_tree(sigma[np.ix_(p, p)])
    coph = squareform(cophenet(z))
    coph_p = squareform(cophenet(zp))
    np.testing.assert_allclose(coph_p, coph[np.ix_(p, p)], rtol=1e-12, atol=1e-15)


# ---------------------------------------------------------------- P4


@settings(max_examples=100, deadline=None)
@given(case=cov_cases, log_c=st.floats(-6, 6), opt=options)
def test_scale_invariance(case, log_c, opt) -> None:
    seed, n = case
    sigma = random_cov(seed, n)
    kw = {"linkage_method": opt[0], "linkage_input": opt[1]}
    np.testing.assert_allclose(run(sigma * 10.0**log_c, **kw), run(sigma, **kw), rtol=1e-9, atol=1e-12)


def test_annualization_does_not_change_weights() -> None:
    sigma = random_cov(42, 5)
    np.testing.assert_allclose(run(252 * sigma), run(sigma), rtol=1e-12, atol=1e-15)


# ---------------------------------------------------------------- P5, P6


@settings(max_examples=100, deadline=None)
@given(var=st.lists(st.floats(1e-8, 1e-2), min_size=1, max_size=12), opt=options)
def test_diagonal_covariance_gives_inverse_variance(var, opt) -> None:
    """Σ diagonal ⇒ V_c = 1/Σ_{i∈c} σ_i⁻², so α = Σ_{C1} σ⁻² / Σ_{C1∪C2} σ⁻²
    at every split and the product telescopes to w_i = σ_i⁻² / Σ_j σ_j⁻² (any tree)."""
    v = np.array(var)
    w = run(np.diag(v), linkage_method=opt[0], linkage_input=opt[1])
    expected = ivp_weights(v)
    expected = np.where(expected < WEIGHT_ZERO_THRESHOLD, 0.0, expected)  # Spec 00 §5 output stage
    np.testing.assert_allclose(w, expected / expected.sum(), rtol=1e-9, atol=1e-12)


@settings(max_examples=100, deadline=None)
@given(s1=st.floats(1e-3, 0.1), s2=st.floats(1e-3, 0.1), rho=st.floats(-0.99, 0.99))
def test_two_assets_closed_form(s1, s2, rho) -> None:
    sigma = np.array([[s1 * s1, rho * s1 * s2], [rho * s1 * s2, s2 * s2]])
    w = run(sigma)
    np.testing.assert_allclose(w, [s2**2 / (s1**2 + s2**2), s1**2 / (s1**2 + s2**2)], rtol=1e-9)


# ---------------------------------------------------------------- P7


def paper_quasi_diag(z: np.ndarray) -> list[int]:
    """López de Prado's getQuasiDiag (Snippet 16.2), re-expressed without pandas."""
    z = z.astype(int)
    n = z[-1, 3]
    items = [z[-1, 0], z[-1, 1]]
    while max(items) >= n:
        out: list[int] = []
        for i in items:
            out.extend([z[i - n, 0], z[i - n, 1]] if i >= n else [i])
        items = out
    return items


@settings(max_examples=100, deadline=None)
@given(case=st.tuples(st.integers(0, 2**32 - 1), st.integers(2, 20)), method=st.sampled_from(METHODS))
def test_leaf_order_matches_paper_quasi_diag(case, method) -> None:
    seed, n = case
    pts = np.random.default_rng(seed).normal(size=(n, 3))
    z = linkage(pts, method=method)
    assert leaves_list(z).tolist() == paper_quasi_diag(z)


def test_hrp_tree_order_is_leaves_list() -> None:
    sigma = random_cov(7, 6)
    _, z, order = hrp_tree(sigma)
    assert order.tolist() == leaves_list(z).tolist() == paper_quasi_diag(z)


# ---------------------------------------------------------------- P8 hand-computed


@pytest.mark.parametrize("linkage_input", INPUTS)
def test_four_asset_hand_example(linkage_input) -> None:
    """Two blocks: (A,B) σ=1%,2% ρ=0.8; (C,D) σ=3%,3% ρ=0.5; no cross-correlation.

    D: AB=√0.1, CD=√0.5·… = 0.5, cross=√0.5 -> tree ((A,B),(C,D)), order A,B,C,D.
    Split 1: [A,B] | [C,D].
      IVP_AB = (0.8, 0.2); V1 = 0.64e-4 + 0.04·4e-4 + 2·0.16·0.8·0.01·0.02 = 1.312e-4
      IVP_CD = (0.5, 0.5); V2 = 0.25·9e-4·2 + 2·0.25·0.5·9e-4 = 6.75e-4
      α = 1 − 1.312 / 8.062
    Split 2: A|B -> 1 − 1/(1+4) = 0.8 ; C|D -> 0.5.
    """
    s = np.array([0.01, 0.02, 0.03, 0.03])
    rho = np.eye(4)
    rho[0, 1] = rho[1, 0] = 0.8
    rho[2, 3] = rho[3, 2] = 0.5
    sigma = rho * np.outer(s, s)
    alpha = 1.0 - 1.312 / 8.062
    expected = [0.8 * alpha, 0.2 * alpha, 0.5 * (1 - alpha), 0.5 * (1 - alpha)]
    res = hrp_weights(make_cov(sigma, ("A", "B", "C", "D")), linkage_input=linkage_input)
    assert res.order == ("A", "B", "C", "D")
    np.testing.assert_allclose(res.weights, expected, rtol=1e-12)


# ---------------------------------------------------------------- P9, P10


def test_duplicated_asset_is_valid() -> None:
    base = random_cov(3, 3)
    dup = np.zeros((4, 4))
    dup[:3, :3] = base
    dup[3, :3] = dup[:3, 3] = base[0]
    dup[3, 3] = base[0, 0]
    w = run(dup)
    assert (w >= 0).all() and abs(w.sum() - 1) <= WEIGHT_SUM_TOL
    np.testing.assert_allclose(run(np.full((2, 2), 1e-4)), [0.5, 0.5], rtol=1e-12)


@settings(max_examples=100, deadline=None)
@given(case=cov_cases)
def test_risk_contributions_sum_to_one(case) -> None:
    seed, n = case
    sigma = np.abs(random_cov(seed, n))  # non-negative covariances -> RC >= 0
    sigma = sigma + np.eye(n) * np.abs(sigma).sum(axis=1)  # keep it PSD (diag dominant)
    res = hrp_weights(make_cov(sigma))
    np.testing.assert_allclose(res.risk_contributions.sum(), 1.0, rtol=1e-12)
    assert (res.risk_contributions >= -1e-15).all()


def test_recursive_bisection_matches_naive_recursion() -> None:
    sigma = random_cov(11, 9)
    order = np.random.default_rng(0).permutation(9)

    def rec(items: np.ndarray, budget: float, out: np.ndarray) -> None:
        if items.size == 1:
            out[items[0]] = budget
            return
        h = items.size // 2
        l, r = items[:h], items[h:]

        def v(c):
            sub = sigma[np.ix_(c, c)]
            u = ivp_weights(np.diag(sub))
            return u @ sub @ u

        a = 1 - v(l) / (v(l) + v(r))
        rec(l, budget * a, out)
        rec(r, budget * (1 - a), out)

    expected = np.zeros(9)
    rec(order, 1.0, expected)
    np.testing.assert_allclose(recursive_bisection(sigma, order), expected, rtol=1e-12)


# ---------------------------------------------------------------- edge cases (§6)


def test_single_asset() -> None:  # E1
    res = hrp_weights(make_cov(np.array([[1e-4]]), ("SPY",)))
    np.testing.assert_array_equal(res.weights, [1.0])
    assert res.linkage.shape == (0, 4) and res.order == ("SPY",)


def test_zero_variance_raises_by_default() -> None:  # E2
    sigma = np.diag([1e-4, 0.0, 2e-4])
    with pytest.raises(DegenerateAssetError) as exc:
        hrp_weights(make_cov(sigma, ("A", "B", "C")))
    assert exc.value.assets == ("B",)


def test_near_zero_variance_at_floor_is_degenerate() -> None:  # E2 boundary
    sigma = np.diag([1e-4, VAR_FLOOR, 2e-4])
    with pytest.raises(DegenerateAssetError):
        hrp_weights(make_cov(sigma, ("A", "B", "C")))
    ok = np.diag([1e-4, VAR_FLOOR * 10, 2e-4])
    w = run(ok, ("A", "B", "C"))
    assert w[1] > 0.99  # IVP concentrates on the tiny-variance asset by design (E3)


def test_zero_variance_exclude_mode() -> None:  # E2 opt-in
    sigma = np.diag([1e-4, 0.0, 2e-4])
    res = hrp_weights(make_cov(sigma, ("A", "B", "C")), on_degenerate="exclude")
    assert res.weights[1] == 0.0 and res.excluded == {"B": "zero_variance"}
    np.testing.assert_allclose(res.weights[[0, 2]], ivp_weights([1e-4, 2e-4]), rtol=1e-12)
    with pytest.raises(InsufficientDataError):
        hrp_weights(make_cov(np.zeros((2, 2)), ("A", "B")), on_degenerate="exclude")


def test_singular_covariance_still_allocates() -> None:  # E5
    rng = np.random.default_rng(42)
    x = rng.normal(size=(4, 8)) * 0.01  # T=4 < N=8 -> rank 3
    sigma = np.cov(x, rowvar=False)
    w = run(sigma)
    assert (w >= 0).all() and abs(w.sum() - 1) <= WEIGHT_SUM_TOL


def test_negative_correlations() -> None:  # E9
    sigma = np.array([[1.0, -0.9], [-0.9, 1.0]]) * 1e-4
    np.testing.assert_allclose(run(sigma), [0.5, 0.5], rtol=1e-12)


def test_excluded_assets_get_zero_weight_in_caller_order() -> None:  # §4.4
    cov = make_cov(random_cov(5, 3), ("GLD", "SPY", "TLT"),
                   universe=("SPY", "EFA", "TLT", "GLD", "VNQ"), excluded={"EFA": "coverage", "VNQ": "coverage"})
    res = hrp_weights(cov)
    assert res.assets == ("SPY", "EFA", "TLT", "GLD", "VNQ")
    assert res.weights[1] == 0.0 and res.weights[4] == 0.0
    assert res.excluded == {"EFA": "coverage", "VNQ": "coverage"}
    assert res.eligible == ("GLD", "SPY", "TLT")
    with pytest.raises(ValueError):
        res.weights[0] = 0.5


def test_invalid_options() -> None:
    cov = make_cov(random_cov(1, 3))
    with pytest.raises(ValueError):
        hrp_weights(cov, linkage_method="centroid")  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        hrp_weights(cov, linkage_input="raw")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="ward"):
        hrp_weights(cov, linkage_method="ward", linkage_input="distance")
    with pytest.raises(ValueError):
        hrp_weights(cov, on_degenerate="ignore")  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        hrp_weights(cov, universe=("A00",))


def test_tiny_weights_are_zeroed_and_renormalized() -> None:  # Spec 00 §5 output stage
    sigma = np.diag([1e-4, 1e-4 * 1e7])  # second weight ≈ 1e-7 < 1e-6
    w = run(sigma)
    assert w[1] == 0.0 and w[0] == 1.0
