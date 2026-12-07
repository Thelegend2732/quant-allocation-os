"""Spec 02 §7.4 (Rev 1 R2): cross-check HRP weights against skfolio (dev-only)."""

from __future__ import annotations

import warnings

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from quant_os.core.errors import NumericalWarning
from quant_os.optimizers import hrp_weights
from quant_os.risk import Covariance

skfolio = pytest.importorskip("skfolio")
from skfolio.cluster import HierarchicalClustering, LinkageMethod  # noqa: E402
from skfolio.distance import PearsonDistance  # noqa: E402
from skfolio.optimization import HierarchicalRiskParity  # noqa: E402
from skfolio.seriation import HierarchicalSeriation  # noqa: E402

TOL = 1e-8
SK_METHOD = {"single": LinkageMethod.SINGLE, "complete": LinkageMethod.COMPLETE,
             "average": LinkageMethod.AVERAGE}


def skfolio_hrp(x: np.ndarray, method: str) -> np.ndarray:
    model = HierarchicalRiskParity(
        distance_estimator=PearsonDistance(),
        seriation_estimator=HierarchicalSeriation(
            hierarchical_clustering_estimator=HierarchicalClustering(linkage_method=SK_METHOD[method]),
            optimal_ordering=False,
        ),
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return np.asarray(model.fit(x).weights_)


def ours(x: np.ndarray, method: str) -> np.ndarray:
    n = x.shape[1]
    assets = tuple(f"A{i:02d}" for i in range(n))  # already canonical (sorted) order
    cov = Covariance(matrix=np.cov(x, rowvar=False, ddof=1), assets=assets, n_obs=x.shape[0])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", NumericalWarning)
        return hrp_weights(cov, linkage_method=method, linkage_input="distance").weights  # type: ignore[arg-type]


def returns(seed: int, t: int, n: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    vol = 0.01 * np.exp(rng.uniform(-1, 1, n))
    return (rng.normal(size=(t, n)) @ rng.normal(size=(n, n))) / np.sqrt(n) * vol


@settings(max_examples=40, deadline=None)
@given(seed=st.integers(0, 2**32 - 1), n=st.integers(2, 12), method=st.sampled_from(list(SK_METHOD)))
def test_matches_skfolio(seed: int, n: int, method: str) -> None:
    x = returns(seed, 300, n)
    np.testing.assert_allclose(ours(x, method), skfolio_hrp(x, method), rtol=0, atol=TOL)


def test_matches_skfolio_on_etf_like_universe() -> None:
    x = returns(42, 252, 5)
    np.testing.assert_allclose(ours(x, "single"), skfolio_hrp(x, "single"), rtol=0, atol=TOL)
