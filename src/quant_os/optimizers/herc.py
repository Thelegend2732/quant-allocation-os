"""Hierarchical Equal Risk Contribution (Spec 06 §7.4; Raffinot 2018, skfolio parity).

Inside each cluster of the cut: inverse-risk weights. Across clusters: top-down along
the dendrogram, splitting by ``α = 1 − R_L/(R_L + R_R)`` with ``R`` the **sum** of the
member clusters' risks (the published heuristic).
"""

from __future__ import annotations

import numpy as np
import numpy.typing as npt
from scipy.cluster.hierarchy import to_tree

from quant_os.core.errors import OptimizationError
from quant_os.optimizers.clustering import ClusterTree
from quant_os.risk.tail import historical_var_es

FloatArray = npt.NDArray[np.float64]


def _portfolio_risk(w: FloatArray, measure: str, cov: FloatArray | None,
                    scen: FloatArray | None, alpha: float) -> float:
    if measure == "variance":
        assert cov is not None
        return float(w @ cov @ w)
    assert scen is not None
    return historical_var_es(scen @ w, alpha).es


def herc_weights(
    tree: ClusterTree,
    *,
    risk_measure: str = "variance",
    cov: npt.ArrayLike | None = None,
    scenarios: npt.ArrayLike | None = None,
    alpha: float = 0.95,
) -> FloatArray:
    """HERC weights on the tree's assets (same order as ``cov`` / scenario columns).

    Raises
    ------
    OptimizationError
        A non-positive asset or cluster risk (ES of an asset with gains in its tail).
    """
    s = None if cov is None else np.asarray(cov, dtype=np.float64)
    r = None if scenarios is None else np.asarray(scenarios, dtype=np.float64)
    n = tree.labels.size
    if n == 1:
        return np.ones(1)
    eye = np.eye(n)
    # Asset risks: loop over ≤ N' assets (non-temporal).
    asset_risk = np.array([_portfolio_risk(eye[i], risk_measure, s, r, alpha) for i in range(n)])
    if (asset_risk <= 0).any():
        raise OptimizationError(f"non-positive {risk_measure} for an asset: HERC undefined")
    k = tree.n_clusters
    clusters = [np.flatnonzero(tree.labels == c) for c in range(k)]
    weights = np.zeros(n)
    cluster_risk = np.zeros(k)
    for c, idx in enumerate(clusters):  # ≤ K_max clusters
        inv = np.zeros(n)
        inv[idx] = 1.0 / asset_risk[idx]
        inv /= inv.sum()
        weights[idx] = inv[idx]
        cluster_risk[c] = _portfolio_risk(inv, risk_measure, s, r, alpha)
    if (cluster_risk <= 0).any():
        raise OptimizationError("non-positive cluster risk: HERC undefined")
    sets = [frozenset(idx.tolist()) for idx in clusters]
    cw = np.ones(k)
    stack = [to_tree(tree.linkage)]
    # Top-down over ≤ N'−1 dendrogram nodes (non-temporal).
    while stack:
        node = stack.pop()
        members = frozenset(node.pre_order())
        if members in sets:
            continue
        left = frozenset(node.get_left().pre_order())
        right = frozenset(node.get_right().pre_order())
        lc = [i for i, cs in enumerate(sets) if cs <= left]
        rc_ = [i for i, cs in enumerate(sets) if cs <= right]
        if not lc or not rc_:
            raise OptimizationError("cluster cut inconsistent with the dendrogram")
        rl, rr = cluster_risk[lc].sum(), cluster_risk[rc_].sum()
        a = 1.0 - rl / (rl + rr)
        cw[lc] *= a
        cw[rc_] *= 1.0 - a
        stack += [node.get_left(), node.get_right()]
    for c, idx in enumerate(clusters):
        weights[idx] *= cw[c]
    return weights / weights.sum()
