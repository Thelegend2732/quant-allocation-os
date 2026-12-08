"""Tree and cluster cut shared by HERC and NCO (Spec 06 §7.4 steps 1–2, §7.5 step 1).

The tree reuses HRP's machinery (Spec 02 §3.4, §4.1); the number of clusters is the
two-order difference to gap statistic (Yue, Wang & Wei 2009) as in skfolio.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import numpy.typing as npt
from scipy.cluster.hierarchy import cut_tree
from scipy.spatial.distance import squareform

from quant_os.optimizers.hrp import LinkageMethod, hrp_tree
from quant_os.risk.covariance import LinkageInput, corr_distance, distance_of_distances

FloatArray = npt.NDArray[np.float64]
IntArray = npt.NDArray[np.intp]


@dataclass(frozen=True)
class ClusterTree:
    linkage: FloatArray  # (n-1, 4)
    distance: FloatArray  # (n, n) distance fed to the linkage
    order: IntArray  # leaf order
    labels: IntArray  # (n,) cluster id per asset, 0..k-1
    n_clusters: int


def optimal_n_clusters(distance: npt.ArrayLike, linkage_matrix: npt.ArrayLike) -> int:
    """Two-order difference to gap: ``k* = argmax_k (W_{k+1} + W_{k−1} − 2W_k)``.

    ``W_k = Σ_{c ∈ cut_k, |c| ≥ 2} mean_{u<v ∈ c} d(u, v)``, ``k ∈ {2, …, K_max − 1}``,
    ``K_max = min(n, max(8, round(√n)))``; ``n = 2 ⇒ 2``, ``n = 1 ⇒ 1``.
    """
    d = np.asarray(distance, dtype=np.float64)
    n = d.shape[0]
    if n <= 2:
        return n
    cuts = cut_tree(np.asarray(linkage_matrix))
    k_max = min(n, max(8, round(np.sqrt(n))))
    disp = np.zeros(k_max)
    # Loop over ≤ 8 cut levels and their clusters (assets, not dates).
    for k in range(1, k_max + 1):
        lab = cuts[:, n - k]
        total = 0.0
        for c in range(int(lab.max()) + 1):
            idx = np.flatnonzero(lab == c)
            if idx.size >= 2:
                total += float(squareform(d[np.ix_(idx, idx)], checks=False).mean())
        disp[k - 1] = total
    gaps = disp[2:] + disp[:-2] - 2.0 * disp[1:-1]  # gaps[j] ↔ k = j + 2
    return int(np.argmax(gaps)) + 2


def build_tree(
    cov: npt.ArrayLike,
    *,
    clustering_corr: npt.ArrayLike | None = None,
    linkage_method: LinkageMethod = "ward",
    linkage_input: LinkageInput = "distance_of_distances",
    n_clusters: int | None = None,
) -> ClusterTree:
    """Linkage on the (clustering) correlation distance and its ``k``-cluster cut."""
    s = np.asarray(cov, dtype=np.float64)
    cc = None if clustering_corr is None else np.asarray(clustering_corr, dtype=np.float64)
    corr, z, order = hrp_tree(s, linkage_method=linkage_method, linkage_input=linkage_input,
                              clustering_corr=cc)
    n = s.shape[0]
    dist = corr_distance(corr if cc is None else cc)
    if linkage_input == "distance_of_distances":
        dist = distance_of_distances(dist)
    if n == 1:
        return ClusterTree(z, dist, order, np.zeros(1, dtype=np.intp), 1)
    k = optimal_n_clusters(dist, z) if n_clusters is None else min(n_clusters, n)
    labels = np.asarray(cut_tree(z, n_clusters=k)[:, 0], dtype=np.intp)
    return ClusterTree(z, dist, order, labels, k)
