"""Hierarchical Risk Parity (Spec 02 §4; López de Prado 2016).

Stages: (1) tree clustering on a correlation distance, (2) quasi-diagonalization
(leaf order of the dendrogram), (3) recursive bisection with inverse-variance
allocation inside each half. No matrix inversion, no expected returns.
"""

from __future__ import annotations

import datetime as dt
from collections.abc import Mapping, Sequence
from typing import Literal

import numpy as np
import numpy.typing as npt
from pydantic import BaseModel, ConfigDict, model_validator
from scipy.cluster.hierarchy import leaves_list, linkage
from scipy.spatial.distance import squareform

from quant_os.core.constants import WEIGHT_SUM_TOL, WEIGHT_ZERO_THRESHOLD
from quant_os.core.errors import DegenerateAssetError, InsufficientDataError
from quant_os.risk.covariance import (
    Covariance,
    LinkageInput,
    corr_distance,
    cov_to_corr,
    degenerate_mask,
    distance_of_distances,
)

FloatArray = npt.NDArray[np.float64]
IntArray = npt.NDArray[np.intp]
LinkageMethod = Literal["single", "complete", "average", "ward"]
_METHODS = ("single", "complete", "average", "ward")
_INPUTS = ("distance_of_distances", "distance")


class HRPResult(BaseModel):
    """Output of ``hrp_weights`` (Spec 02 §5.2).

    Attributes
    ----------
    as_of : date | None             decision date
    assets : tuple[str, ...]        full universe, caller order
    weights : ndarray (N,)          long-only, sum 1; 0 for excluded assets
    eligible : tuple[str, ...]      clustered assets in **canonical (sorted) order**;
                                    ``covariance``, ``correlation`` and ``linkage``
                                    are indexed by this tuple
    excluded : dict[str, str]       asset -> reason ("coverage", "zero_variance")
    order : tuple[str, ...]         quasi-diagonal (leaf) order of eligible assets
    linkage : ndarray (N'-1, 4)     scipy linkage matrix
    covariance, correlation : ndarray (N', N')  daily units
    risk_contributions : ndarray (N,)  w ⊙ Σw / wᵀΣw (display only)
    n_obs : int
    params : dict
    """

    model_config = ConfigDict(frozen=True, arbitrary_types_allowed=True)

    as_of: dt.date | None
    assets: tuple[str, ...]
    weights: np.ndarray
    eligible: tuple[str, ...]
    excluded: dict[str, str]
    order: tuple[str, ...]
    linkage: np.ndarray
    covariance: np.ndarray
    correlation: np.ndarray
    risk_contributions: np.ndarray
    n_obs: int
    params: dict[str, object]

    @model_validator(mode="after")
    def _check(self) -> HRPResult:
        w = self.weights
        if w.shape != (len(self.assets),) or w.dtype != np.float64:
            raise ValueError("weights must be float64 with one entry per asset")
        if not np.isfinite(w).all() or (w < 0).any() or abs(w.sum() - 1.0) > WEIGHT_SUM_TOL:
            raise ValueError("weights must be finite, >= 0 and sum to 1")
        for a in (
            self.weights,
            self.linkage,
            self.covariance,
            self.correlation,
            self.risk_contributions,
        ):
            a.flags.writeable = False
        return self

    def weight_map(self) -> dict[str, float]:
        """``{asset: weight}`` in caller order."""
        return dict(zip(self.assets, self.weights.tolist(), strict=True))


def ivp_weights(variances: npt.ArrayLike) -> FloatArray:
    """Inverse-variance weights ``u_i = σ_i⁻² / Σ_j σ_j⁻²``."""
    inv = 1.0 / np.asarray(variances, dtype=np.float64)
    return inv / inv.sum()


def cluster_variance(cov: FloatArray, items: IntArray) -> float:
    """Variance of the IVP portfolio of a cluster: ``V_c = u_cᵀ Σ_cc u_c``."""
    sub = cov[np.ix_(items, items)]
    u = ivp_weights(np.diag(sub))
    return float(u @ sub @ u)


def recursive_bisection(cov: FloatArray, order: IntArray) -> FloatArray:
    """Top-down allocation over the quasi-diagonal ``order`` (paper, Snippet 16.4).

    Each cluster ``C`` (a contiguous slice of ``order``) is split by position into
    ``C[:n//2]`` and ``C[n//2:]``; with ``α = 1 − V₁/(V₁+V₂)`` the left half is
    scaled by ``α`` and the right by ``1 − α``.

    Returns weights indexed like ``cov`` (not like ``order``).
    """
    n = cov.shape[0]
    w = np.ones(n, dtype=np.float64)
    clusters: list[IntArray] = [np.asarray(order, dtype=np.intp)]
    # Loop over clusters, not dates (CLAUDE.md rule 2): at most ceil(log2 N) levels
    # and N-1 splits in total, N = number of assets.
    while clusters:
        nxt: list[IntArray] = []
        for c in clusters:
            if c.size < 2:
                continue
            half = c.size // 2
            left, right = c[:half], c[half:]
            v1, v2 = cluster_variance(cov, left), cluster_variance(cov, right)
            total = v1 + v2
            if not total > 0.0:  # impossible after the VAR_FLOOR filter
                raise DegenerateAssetError("cluster with zero total variance")
            alpha = 1.0 - v1 / total
            w[left] *= alpha
            w[right] *= 1.0 - alpha
            nxt.extend((left, right))
        clusters = nxt
    return w


def hrp_tree(
    cov: FloatArray,
    *,
    linkage_method: LinkageMethod = "single",
    linkage_input: LinkageInput = "distance_of_distances",
    clustering_corr: FloatArray | None = None,
) -> tuple[FloatArray, FloatArray, IntArray]:
    """Stages 1–2: correlation, linkage matrix and quasi-diagonal leaf order.

    With ``clustering_corr`` (Spec 02 Rev 2 R3) the tree is built on that
    correlation instead of ``corr(cov)``; the returned correlation is still
    ``corr(cov)``.

    Returns
    -------
    (correlation, linkage, order)
    """
    if linkage_method not in _METHODS:
        raise ValueError(f"linkage_method must be one of {_METHODS}, got {linkage_method!r}")
    if linkage_input not in _INPUTS:
        raise ValueError(f"linkage_input must be one of {_INPUTS}, got {linkage_input!r}")
    if linkage_method == "ward" and linkage_input != "distance_of_distances":
        raise ValueError("ward linkage requires Euclidean input: use 'distance_of_distances'")
    corr, _ = cov_to_corr(cov)
    n = corr.shape[0]
    if n == 1:
        return corr, np.empty((0, 4), dtype=np.float64), np.zeros(1, dtype=np.intp)
    tree_corr = corr if clustering_corr is None else clustering_corr
    dist = corr_distance(tree_corr)
    if linkage_input == "distance_of_distances":
        dist = distance_of_distances(dist)
    z = linkage(squareform(dist, checks=False), method=linkage_method, optimal_ordering=False)
    return corr, np.asarray(z, dtype=np.float64), np.asarray(leaves_list(z), dtype=np.intp)


def _check_clustering_corr(corr: npt.ArrayLike, n: int) -> FloatArray:
    """Validate a tree correlation (Spec 02 Rev 2 R3)."""
    c = np.asarray(corr, dtype=np.float64)
    if c.shape != (n, n):
        raise ValueError(f"clustering_corr must have shape ({n}, {n}), got {c.shape}")
    if not np.isfinite(c).all():
        raise ValueError("clustering_corr contains non-finite values")
    if not np.allclose(c, c.T, rtol=0.0, atol=1e-12):
        raise ValueError("clustering_corr must be symmetric")
    if not np.allclose(np.diag(c), 1.0, rtol=0.0, atol=1e-10):
        raise ValueError("clustering_corr must have a unit diagonal")
    if (np.abs(c) > 1.0 + 1e-12).any():
        raise ValueError("clustering_corr entries must lie in [-1, 1]")
    return c


def hrp_weights(
    cov: Covariance,
    *,
    linkage_method: LinkageMethod = "single",
    linkage_input: LinkageInput = "distance_of_distances",
    universe: Sequence[str] | None = None,
    excluded: Mapping[str, str] | None = None,
    on_degenerate: Literal["raise", "exclude"] = "raise",
    as_of: dt.date | None = None,
    clustering_corr: npt.ArrayLike | None = None,
) -> HRPResult:
    """Hierarchical Risk Parity weights from a covariance (Spec 02 §4).

    Parameters
    ----------
    cov : Covariance
        Daily covariance of the eligible assets (any estimator).
    linkage_method : {"single", "complete", "average", "ward"}
    linkage_input : {"distance_of_distances", "distance"}
        Cluster on ``D̃`` (paper, default) or directly on ``D``.
    universe : sequence of str, optional
        Full universe for the output (caller order). Default ``cov.universe``.
    excluded : mapping, optional
        Extra ``asset -> reason`` of assets outside ``cov``. Default ``cov.excluded``.
    on_degenerate : {"raise", "exclude"}
        Policy for variances ``<= VAR_FLOOR`` (Spec 02 E2).
    as_of : date, optional
        Decision date recorded in the result. Default ``cov.end``.
    clustering_corr : array_like (N', N'), optional
        Correlation indexed like ``cov.assets`` used **only** to build the tree
        (stage 1), e.g. a detoned correlation (Spec 02 Rev 2 R3). Bisection always
        uses ``cov``.

    Returns
    -------
    HRPResult
        Weights ``w ≥ 0``, ``Σw = 1``, exact 0 for excluded assets. Assets are sorted
        by id before clustering, so the result is invariant to column order (E8).

    Raises
    ------
    DegenerateAssetError
        Zero-variance asset with ``on_degenerate="raise"``.
    InsufficientDataError
        No asset left to allocate.
    ValueError
        Invalid options or a universe that does not contain ``cov.assets``.
    """
    if on_degenerate not in ("raise", "exclude"):
        raise ValueError(f"on_degenerate must be 'raise' or 'exclude', got {on_degenerate!r}")
    uni = tuple(cov.universe if universe is None else universe)
    excl = dict(cov.excluded if excluded is None else excluded)
    if len(set(uni)) != len(uni):
        raise ValueError("duplicate assets in universe")
    if not set(cov.assets) <= set(uni):
        raise ValueError("universe must contain every asset of the covariance")

    sigma = cov.matrix
    cc = None if clustering_corr is None else _check_clustering_corr(clustering_corr, len(cov.assets))
    bad = degenerate_mask(sigma)
    if bad.any():
        names = tuple(a for a, b in zip(cov.assets, bad, strict=True) if b)
        if on_degenerate == "raise":
            raise DegenerateAssetError(f"zero-variance assets: {list(names)}", names)
        excl.update(dict.fromkeys(names, "zero_variance"))
    keep = [a for a, b in zip(cov.assets, bad, strict=True) if not b]
    if not keep:
        raise InsufficientDataError("no asset with positive variance to allocate")

    # Canonical order (Spec 02 E8): sort by asset id so ties never depend on input order.
    pos = {a: i for i, a in enumerate(cov.assets)}
    eligible = tuple(sorted(keep))
    idx = np.array([pos[a] for a in eligible], dtype=np.intp)
    s = sigma[np.ix_(idx, idx)]

    cc_sub = None if cc is None else cc[np.ix_(idx, idx)]
    corr, z, order = hrp_tree(
        s, linkage_method=linkage_method, linkage_input=linkage_input, clustering_corr=cc_sub
    )
    w_e = recursive_bisection(s, order)

    # Output stage (Spec 02 §4.4, Spec 00 §5): threshold tiny weights, renormalize.
    w_e = np.where(np.abs(w_e) < WEIGHT_ZERO_THRESHOLD, 0.0, w_e)
    w_e = w_e / w_e.sum()
    loc = {a: i for i, a in enumerate(uni)}
    weights = np.zeros(len(uni), dtype=np.float64)
    weights[[loc[a] for a in eligible]] = w_e

    port_var = float(w_e @ s @ w_e)
    rc_e = w_e * (s @ w_e) / port_var
    rc = np.zeros(len(uni), dtype=np.float64)
    rc[[loc[a] for a in eligible]] = rc_e

    return HRPResult(
        as_of=cov.end if as_of is None else as_of,
        assets=uni,
        weights=weights,
        eligible=eligible,
        excluded={a: r for a, r in excl.items() if a in loc and a not in eligible},
        order=tuple(eligible[i] for i in order),
        linkage=z,
        covariance=np.array(s, dtype=np.float64),
        correlation=corr,
        risk_contributions=rc,
        n_obs=cov.n_obs,
        params={
            "linkage_method": linkage_method,
            "linkage_input": linkage_input,
            "on_degenerate": on_degenerate,
            "estimator": cov.estimator,
            "clustering_corr": clustering_corr is not None,
        },
    )
