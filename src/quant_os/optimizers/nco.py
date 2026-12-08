"""Nested Clustered Optimization (Spec 06 §7.5; López de Prado 2019, MLAM ch. 7).

``w = W v`` with ``W`` the intra-cluster weights (``N' × k``) and ``v`` the
inter-cluster weights from the outer optimizer on ``Σ_red = WᵀΣW``.
"""

from __future__ import annotations

from typing import Literal

import numpy as np
import numpy.typing as npt

from quant_os.optimizers.baselines import gmv_long_only
from quant_os.optimizers.clustering import ClusterTree
from quant_os.optimizers.risk_budgeting import risk_budgeting_newton

FloatArray = npt.NDArray[np.float64]
SubOptimizer = Literal["gmv", "erc"]


def sub_optimize(cov: npt.ArrayLike, how: SubOptimizer) -> FloatArray:
    """Long-only, fully invested GMV (QP) or ERC (Newton) on a sub-covariance."""
    s = np.asarray(cov, dtype=np.float64)
    n = s.shape[0]
    if n == 1:
        return np.ones(1)
    if how == "gmv":
        return gmv_long_only(s)[0]
    return risk_budgeting_newton(s, np.full(n, 1.0 / n)).weights


def nco_weights(tree: ClusterTree, cov: npt.ArrayLike, *, inner: SubOptimizer = "gmv",
                outer: SubOptimizer = "gmv") -> tuple[FloatArray, FloatArray]:
    """NCO weights and the intra-cluster matrix ``W`` (``N' × k``)."""
    s = np.asarray(cov, dtype=np.float64)
    n, k = s.shape[0], tree.n_clusters
    big_w = np.zeros((n, k))
    for c in range(k):  # ≤ K_max clusters (non-temporal)
        idx = np.flatnonzero(tree.labels == c)
        big_w[idx, c] = sub_optimize(s[np.ix_(idx, idx)], inner)
    reduced = big_w.T @ s @ big_w
    reduced = (reduced + reduced.T) / 2.0
    v = sub_optimize(reduced, outer)
    w = big_w @ v
    return w / w.sum(), big_w
