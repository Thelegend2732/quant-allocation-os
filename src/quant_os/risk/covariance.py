"""Estimation windows, sample covariance, correlation and distances (Spec 02 §3).

All functions are pure and vectorized (CLAUDE.md rule 2): no loops over dates.
"""

from __future__ import annotations

import datetime as dt
import math
from typing import Literal

import numpy as np
import numpy.typing as npt
from pydantic import BaseModel, ConfigDict, model_validator
from scipy.spatial.distance import pdist, squareform

from quant_os.core.constants import DEFAULT_COV_WINDOW, MIN_COVERAGE, VAR_FLOOR
from quant_os.core.errors import DegenerateAssetError, InsufficientDataError
from quant_os.core.numerics import ensure_psd, symmetrize
from quant_os.data.models import ReturnKind, ReturnPanel
from quant_os.risk.specs import CovarianceSpec, EstimatorDiagnostics

FloatArray = npt.NDArray[np.float64]


def _freeze(*arrays: np.ndarray) -> None:
    for a in arrays:
        a.flags.writeable = False


class EstimationWindow(BaseModel):
    """Complete-case window of returns for eligible assets (Spec 02 §3.1, Rev 3).

    Attributes
    ----------
    values : ndarray (L', N') float64   daily returns of type ``kind``, no NaN
    dates : ndarray (L',) datetime64[D]
    assets : tuple[str, ...]            eligible assets, in the panel's column order
    universe : tuple[str, ...]          every column of the source panel, in order
    excluded : dict[str, str]           ineligible asset -> reason ("coverage")
    end : date                          last date allowed in the window
    length : int                        requested window length (sessions)
    kind : "simple" | "log"             return type (Spec 02 Rev 3 R2)
    """

    model_config = ConfigDict(frozen=True, arbitrary_types_allowed=True)

    values: np.ndarray
    dates: np.ndarray
    assets: tuple[str, ...]
    universe: tuple[str, ...]
    excluded: dict[str, str]
    end: dt.date
    length: int
    kind: ReturnKind = "simple"

    @model_validator(mode="after")
    def _check(self) -> EstimationWindow:
        if self.values.dtype != np.float64 or self.values.shape != (
            self.dates.shape[0],
            len(self.assets),
        ):
            raise ValueError("values must be float64 with shape (len(dates), len(assets))")
        _freeze(self.values, self.dates)
        return self


class Covariance(BaseModel):
    """A covariance estimate in daily simple-return units (Spec 02 §3.2, Rev 2 R1).

    ``universe`` / ``excluded`` carry the eligibility outcome of the window so that
    optimizers can return weights over the full requested universe. ``spec`` and
    ``diagnostics`` describe the estimator (Spec 04 §9.3); ``is_singular`` marks a
    matrix that is singular by construction (detoning) and must never be inverted.
    """

    model_config = ConfigDict(frozen=True, arbitrary_types_allowed=True)

    matrix: np.ndarray
    assets: tuple[str, ...]
    n_obs: int
    estimator: str = "sample"
    annualization_factor: int = 1
    universe: tuple[str, ...] = ()
    excluded: dict[str, str] = {}
    end: dt.date | None = None
    spec: CovarianceSpec = CovarianceSpec()
    is_singular: bool = False
    diagnostics: EstimatorDiagnostics | None = None

    @model_validator(mode="after")
    def _check(self) -> Covariance:
        n = len(self.assets)
        if self.matrix.dtype != np.float64 or self.matrix.shape != (n, n):
            raise ValueError(f"matrix must be float64 with shape ({n}, {n})")
        if len(set(self.assets)) != n:
            raise ValueError("duplicate assets")
        if not self.universe:
            object.__setattr__(self, "universe", self.assets)
        missing = set(self.assets) - set(self.universe)
        if missing:
            raise ValueError(f"assets not in universe: {sorted(missing)}")
        _freeze(self.matrix)
        return self


def estimation_window(
    panel: ReturnPanel,
    end: dt.date,
    length: int = DEFAULT_COV_WINDOW,
    *,
    min_obs: int | None = None,
    kind: ReturnKind = "simple",
) -> EstimationWindow:
    """Select the last ``length`` sessions up to ``end`` and apply eligibility.

    Eligibility (Spec 00 §4.3): an asset is kept iff its non-NaN fraction in the
    window is ``>= MIN_COVERAGE`` and it has ``>= min_obs`` non-NaN rows. Then only
    rows where *every* eligible asset has a return are kept (complete case; no
    pairwise deletion).

    Parameters
    ----------
    panel : ReturnPanel
        Must have ``panel.kind == kind``.
    end : date
        Last date allowed in the window (inclusive).
    length : int
        Window length in sessions (rows of the panel).
    min_obs : int, optional
        Minimum observations; default ``ceil(length * MIN_COVERAGE)``.
    kind : {"simple", "log"}
        Expected return type (Spec 02 Rev 3): ``"simple"`` for covariance fed to
        optimizers (Spec 00 §3), ``"log"`` for dependence / copula models (Spec 05).

    Returns
    -------
    EstimationWindow

    Raises
    ------
    TypeError
        ``panel.kind`` differs from ``kind``.
    ValueError
        ``length < 2``, ``min_obs < 2`` or infinite values in the window.
    InsufficientDataError
        No eligible asset, or fewer than ``min_obs`` complete-case rows.
    """
    if kind not in ("simple", "log"):
        raise ValueError(f"kind must be 'simple' or 'log', got {kind!r}")
    if panel.kind != kind:
        if kind == "simple":
            raise TypeError("covariance for optimizers requires simple returns (Spec 00 §3)")
        raise TypeError(f"expected a {kind!r} return panel, got {panel.kind!r}")
    if length < 2:
        raise ValueError(f"length must be >= 2, got {length}")
    min_obs = math.ceil(length * MIN_COVERAGE) if min_obs is None else min_obs
    if min_obs < 2:
        raise ValueError(f"min_obs must be >= 2, got {min_obs}")

    stop = int(np.searchsorted(panel.dates, np.datetime64(end, "D"), side="right"))
    lo = max(0, stop - length)
    vals = panel.values[lo:stop]
    dates = panel.dates[lo:stop]
    if np.isinf(vals).any():
        raise ValueError("returns contain infinite values")

    rows = vals.shape[0]
    present = ~np.isnan(vals)
    counts = present.sum(axis=0)
    coverage = counts / rows if rows else np.zeros(len(panel.columns))
    ok = (coverage >= MIN_COVERAGE) & (counts >= min_obs)
    assets = tuple(c for c, keep in zip(panel.columns, ok, strict=True) if keep)
    excluded = {c: "coverage" for c, keep in zip(panel.columns, ok, strict=True) if not keep}
    if not assets:
        raise InsufficientDataError(
            f"no eligible asset in the {length}-session window ending {end} "
            f"({rows} rows available, min_obs={min_obs})"
        )
    complete = present[:, ok].all(axis=1)
    x = np.ascontiguousarray(vals[complete][:, ok], dtype=np.float64)
    if x.shape[0] < min_obs:
        raise InsufficientDataError(
            f"{x.shape[0]} complete-case rows < min_obs={min_obs} in window ending {end}"
        )
    return EstimationWindow(
        values=x,
        dates=np.array(dates[complete], dtype="datetime64[D]"),
        assets=assets,
        universe=panel.columns,
        excluded=excluded,
        end=end,
        length=length,
        kind=kind,
    )


def sample_covariance(window: EstimationWindow) -> Covariance:
    """Unbiased sample covariance of the window's simple returns (Spec 02 §3.2).

    ``Σ̂ = (X − 1μ̂)ᵀ(X − 1μ̂) / (L' − 1)``, daily units, then ``ensure_psd``.

    Returns
    -------
    Covariance
        ``matrix`` shape ``(N', N')`` in the window's asset order.

    Raises
    ------
    TypeError
        ``window.kind`` is not ``"simple"`` (Spec 02 Rev 3 R2).
    """
    if window.kind != "simple":
        raise TypeError("covariance for optimizers requires a simple-return window (Spec 00 §3)")
    x = window.values
    centered = x - x.mean(axis=0, keepdims=True)
    sigma = centered.T @ centered / (x.shape[0] - 1)
    return Covariance(
        matrix=ensure_psd(sigma),
        assets=window.assets,
        n_obs=x.shape[0],
        universe=window.universe,
        excluded=dict(window.excluded),
        end=window.end,
    )


def degenerate_mask(cov: npt.ArrayLike) -> npt.NDArray[np.bool_]:
    """Boolean mask of assets with variance ``<= VAR_FLOOR`` (Spec 00 Rev 1 R1)."""
    return np.diag(np.asarray(cov, dtype=np.float64)) <= VAR_FLOOR


def cov_to_corr(cov: npt.ArrayLike) -> tuple[FloatArray, FloatArray]:
    """Correlation and volatilities from a covariance (Spec 02 §3.3).

    ``σ = √diag(Σ)``, ``ρ = diag(σ)⁻¹ Σ diag(σ)⁻¹``, clipped to ``[−1, 1]``, unit
    diagonal, symmetrized.

    Raises
    ------
    DegenerateAssetError
        Any variance ``<= VAR_FLOOR`` (correlation undefined).
    """
    s = np.asarray(cov, dtype=np.float64)
    bad = degenerate_mask(s)
    if bad.any():
        raise DegenerateAssetError(
            f"zero-variance assets at positions {np.flatnonzero(bad).tolist()}"
        )
    sigma = np.sqrt(np.diag(s))
    corr = s / np.outer(sigma, sigma)
    corr = symmetrize(np.clip(corr, -1.0, 1.0))
    np.fill_diagonal(corr, 1.0)
    return corr, sigma


def corr_distance(corr: npt.ArrayLike) -> FloatArray:
    """Correlation distance ``D_ij = √(½(1 − ρ_ij))`` ∈ [0, 1] (Spec 02 §3.4)."""
    rho = np.asarray(corr, dtype=np.float64)
    d = np.sqrt(np.clip(0.5 * (1.0 - rho), 0.0, None))
    d = symmetrize(d)
    np.fill_diagonal(d, 0.0)
    return d


def distance_of_distances(dist: npt.ArrayLike) -> FloatArray:
    """Euclidean distance between columns of ``D``: ``D̃_ij = ‖D_·i − D_·j‖₂`` (Spec 02 §3.4)."""
    d = np.asarray(dist, dtype=np.float64)
    if d.shape[0] < 2:
        return np.zeros_like(d)
    return squareform(pdist(d.T, metric="euclidean"))


LinkageInput = Literal["distance_of_distances", "distance"]
