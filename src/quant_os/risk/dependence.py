"""Rank-based dependence: pseudo-observations, Kendall's tau, tail dependence (Spec 05 §4, §7).

Every function here is a pure function of a complete-case **log**-return window
(Spec 02 Rev 3). Ranks are invariant under strictly increasing transforms, so
log and simple returns of the same prices give identical outputs (Spec 05 §3).
"""

from __future__ import annotations

import datetime as dt
import warnings
from itertools import combinations
from typing import TYPE_CHECKING, Any, Literal

import numpy as np
import numpy.typing as npt
from pydantic import BaseModel, ConfigDict, model_validator
from scipy import stats
from scipy.special import owens_t

from quant_os.core.constants import (
    TAIL_MIN_COUNT,
    TAIL_QUANTILE,
    TIE_WARN_FRACTION,
    VAR_FLOOR,
)
from quant_os.core.errors import DegenerateAssetError, InsufficientDataError, NumericalWarning
from quant_os.risk.covariance import EstimationWindow

if TYPE_CHECKING:
    from quant_os.risk.copulas import CopulaSpec

FloatArray = npt.NDArray[np.float64]


def _freeze(*arrays: np.ndarray) -> None:
    for a in arrays:
        a.flags.writeable = False


class PseudoObservations(BaseModel):
    """Pseudo-observations ``u = R / (T+1)`` of a log-return window (Spec 05 §4.2).

    Attributes
    ----------
    u : ndarray (T, N) float64          in (0, 1)
    ranks : ndarray (T, N) float64      mid-ranks (1 = smallest)
    values : ndarray (T, N) float64     the log returns the ranks come from
    assets, dates, end, excluded        as in the source window (+ "zero_variance")
    tie_fraction : ndarray (N,)         1 − (#distinct values)/T per asset
    """

    model_config = ConfigDict(frozen=True, arbitrary_types_allowed=True)

    u: np.ndarray
    ranks: np.ndarray
    values: np.ndarray
    assets: tuple[str, ...]
    dates: np.ndarray
    tie_fraction: np.ndarray
    end: dt.date
    excluded: dict[str, str]

    @model_validator(mode="after")
    def _check(self) -> PseudoObservations:
        t, n = self.u.shape
        if self.ranks.shape != (t, n) or self.values.shape != (t, n) or n != len(self.assets):
            raise ValueError("u, ranks and values must share shape (T, len(assets))")
        _freeze(self.u, self.ranks, self.values, self.dates, self.tie_fraction)
        return self

    @property
    def n_obs(self) -> int:
        return int(self.u.shape[0])


def require_log_window(window: EstimationWindow) -> None:
    """Dependence and tail functions take log-return windows only (Spec 02 Rev 3 R2)."""
    if window.kind != "log":
        raise TypeError("dependence / tail models require a log-return window (Spec 00 §3)")


def _require_pairs(n: int) -> None:
    if n < 2:
        raise ValueError(f"dependence needs >= 2 assets, got {n}")


def degenerate_guard(
    window: EstimationWindow, on_degenerate: Literal["raise", "exclude"]
) -> tuple[FloatArray, tuple[str, ...], dict[str, str]]:
    """Spec 05 §4.2 (= Spec 04 §4): handle constant series before ranking or fitting."""
    if on_degenerate not in ("raise", "exclude"):
        raise ValueError(f"on_degenerate must be 'raise' or 'exclude', got {on_degenerate!r}")
    x = window.values
    if not np.isfinite(x).all():
        raise ValueError("window contains non-finite values")
    excluded = dict(window.excluded)
    bad = x.var(axis=0, ddof=1) <= VAR_FLOOR if x.shape[0] > 1 else np.ones(x.shape[1], bool)
    if not bad.any():
        return x, window.assets, excluded
    names = tuple(a for a, b in zip(window.assets, bad, strict=True) if b)
    if on_degenerate == "raise":
        raise DegenerateAssetError(f"zero-variance assets: {list(names)}", names)
    excluded.update(dict.fromkeys(names, "zero_variance"))
    keep = ~bad
    if not keep.any():
        raise InsufficientDataError("no asset with positive variance in the window")
    assets = tuple(a for a, k in zip(window.assets, keep, strict=True) if k)
    return np.ascontiguousarray(x[:, keep]), assets, excluded


def tie_fraction(x: npt.ArrayLike) -> FloatArray:
    """``1 − (#distinct values)/T`` per column (vectorized via a column sort)."""
    a = np.sort(np.asarray(x, dtype=np.float64), axis=0)
    t = a.shape[0]
    distinct = 1 + (np.diff(a, axis=0) != 0).sum(axis=0)
    return 1.0 - distinct / t


def pseudo_observations(
    window: EstimationWindow, *, on_degenerate: Literal["raise", "exclude"] = "raise"
) -> PseudoObservations:
    """Mid-rank pseudo-observations ``u_ti = R_ti / (T + 1)`` (Genest et al. 1995).

    Parameters
    ----------
    window : EstimationWindow
        Complete-case **log**-return window (``window.kind == "log"``).
    on_degenerate : {"raise", "exclude"}
        Constant series (variance ``<= VAR_FLOOR``): raise ``DegenerateAssetError``
        or drop with reason ``"zero_variance"``.

    Returns
    -------
    PseudoObservations
        ``u ∈ (0,1)``; each column has mean exactly 1/2.

    Warns
    -----
    NumericalWarning
        Some asset has more than ``TIE_WARN_FRACTION`` tied observations.
    """
    require_log_window(window)
    x, assets, excluded = degenerate_guard(window, on_degenerate)
    t = x.shape[0]
    ranks = stats.rankdata(x, method="average", axis=0).astype(np.float64)
    ties = tie_fraction(x)
    if (ties > TIE_WARN_FRACTION).any():
        heavy = [a for a, f in zip(assets, ties, strict=True) if f > TIE_WARN_FRACTION]
        warnings.warn(f"more than {TIE_WARN_FRACTION:.0%} tied returns in {heavy}",
                      NumericalWarning, stacklevel=2)
    return PseudoObservations(
        u=ranks / (t + 1), ranks=ranks, values=np.array(x, dtype=np.float64), assets=assets,
        dates=np.array(window.dates, dtype="datetime64[D]"), tie_fraction=ties,
        end=window.end, excluded=excluded,
    )


def kendall_tau_matrix(x: npt.ArrayLike) -> FloatArray:
    """Kendall's tau-b for every pair of columns (Spec 05 §4.3).

    ``scipy.stats.kendalltau(variant="b")`` per pair, O(T log T) each. Loop over the
    ``N(N−1)/2`` asset pairs (≤ 91 for our universe): a small, non-temporal set
    (CLAUDE.md rule 2).

    Returns
    -------
    ndarray (N, N)
        Symmetric, unit diagonal, entries in ``[−1, 1]``.
    """
    a = np.asarray(x, dtype=np.float64)
    if a.ndim != 2:
        raise ValueError("x must be 2-D (T, N)")
    n = a.shape[1]
    _require_pairs(n)
    tau = np.eye(n)
    for i, j in combinations(range(n), 2):  # asset pairs, not dates
        v = stats.kendalltau(a[:, i], a[:, j], variant="b").statistic
        if not np.isfinite(v):
            raise DegenerateAssetError("Kendall's tau undefined (constant column)", ())
        tau[i, j] = tau[j, i] = float(v)
    return tau


def tau_to_rho(tau: npt.ArrayLike) -> FloatArray:
    """Elliptical-copula correlation ``ρ = sin(π τ / 2)`` (Lindskog et al. 2003)."""
    return np.sin(np.pi * np.asarray(tau, dtype=np.float64) / 2.0)


class EmpiricalTail(BaseModel):
    """Threshold estimates ``Λ̂_L(p)``, ``Λ̂_U(p)`` (Spec 05 §7.1)."""

    model_config = ConfigDict(frozen=True, arbitrary_types_allowed=True)

    lower: np.ndarray
    upper: np.ndarray
    p: float
    k: int
    n_lower: np.ndarray
    n_upper: np.ndarray
    max_share_single_date: float

    @model_validator(mode="after")
    def _check(self) -> EmpiricalTail:
        _freeze(self.lower, self.upper, self.n_lower, self.n_upper)
        return self


def empirical_tail_dependence(
    pobs: PseudoObservations, p: float = TAIL_QUANTILE, *, min_count: int = TAIL_MIN_COUNT
) -> EmpiricalTail:
    """Rank-threshold tail dependence for all pairs at once (Schmidt & Stadtmüller 2006).

    ``k = ⌊pT⌋``; ``A = 1{R ≤ k}``, ``B = 1{R ≥ T + 1 − k}`` (the second form makes
    the lower/upper swap under negation exact with mid-ranks);
    ``Λ̂_L = AᵀA / √(n nᵀ)`` with ``n = diag(AᵀA)``, likewise ``Λ̂_U``.

    ``max_share_single_date`` is the largest share of any one date among all joint
    lower-tail pair exceedances (Spec 05 E12).

    Raises
    ------
    ValueError
        ``p ∉ (0, 1/2]`` or fewer than 2 assets.
    InsufficientDataError
        ``k < min_count`` (Spec 05 E3).
    """
    if not 0.0 < p <= 0.5:
        raise ValueError(f"p must be in (0, 0.5], got {p}")
    t, n = pobs.ranks.shape
    _require_pairs(n)
    k = int(np.floor(p * t + 1e-9))
    if k < min_count:
        raise InsufficientDataError(
            f"k = floor({p} x {t}) = {k} tail observations < {min_count} (Spec 05 E3)")
    a = (pobs.ranks <= k).astype(np.float64)
    b = (pobs.ranks >= t + 1 - k).astype(np.float64)
    ja, jb = a.T @ a, b.T @ b
    na, nb = np.diag(ja).copy(), np.diag(jb).copy()
    lower = ja / np.sqrt(np.outer(na, na))
    upper = jb / np.sqrt(np.outer(nb, nb))
    per_date = a.sum(axis=1)
    pairs = per_date * (per_date - 1) / 2.0
    total = pairs.sum()
    share = float(pairs.max() / total) if total > 0 else 0.0
    return EmpiricalTail(lower=lower, upper=upper, p=p, k=k, n_lower=na, n_upper=nb,
                         max_share_single_date=share)


def gaussian_tail_concentration(rho: npt.ArrayLike, p: float) -> FloatArray:
    """Exact ``L_Gauss(p; ρ) = Φ₂(h, h; ρ) / p`` with ``h = Φ⁻¹(p)`` (Spec 05 §7.2).

    Owen (1956): ``Φ₂(h, h; ρ) = Φ(h) − 2·T(h, a)``, ``a = √((1−ρ)/(1+ρ))``; at
    ``ρ = −1``, ``Φ₂ = max(0, 2Φ(h) − 1)``. Vectorized over any array of ``ρ``.
    By symmetry of the Gaussian copula it is also the upper concentration at ``1−p``.
    """
    if not 0.0 < p < 1.0:
        raise ValueError(f"p must be in (0, 1), got {p}")
    r = np.clip(np.asarray(rho, dtype=np.float64), -1.0, 1.0)
    h = stats.norm.ppf(p)
    with np.errstate(divide="ignore"):
        a = np.sqrt(np.where(r > -1.0, (1.0 - r) / (1.0 + np.where(r > -1.0, r, 0.0)), 0.0))
    phi2 = np.where(r > -1.0, stats.norm.cdf(h) - 2.0 * owens_t(h, a), max(0.0, 2.0 * p - 1.0))
    return np.clip(phi2 / p, 0.0, 1.0)


def tail_concentration_se(lam: npt.ArrayLike, k: int) -> FloatArray:
    """Binomial standard error ``√(L(1−L)/k)`` of a threshold estimate (Spec 05 §7.2, Q7)."""
    lam = np.clip(np.asarray(lam, dtype=np.float64), 0.0, 1.0)
    return np.sqrt(lam * (1.0 - lam) / k)


class TailDependence(BaseModel):
    """All dependence views of one window side by side (Spec 05 §9.3)."""

    model_config = ConfigDict(frozen=True, arbitrary_types_allowed=True)

    assets: tuple[str, ...]
    end: dt.date
    n_obs: int
    p: float
    k: int
    tau: np.ndarray
    rho_tau: np.ndarray
    pearson: np.ndarray
    empirical_lower: np.ndarray
    empirical_upper: np.ndarray
    gaussian_benchmark: np.ndarray
    excess_lower: np.ndarray
    se_lower: np.ndarray
    t_copula: Any  # StudentTCopulaFit (typed as Any to avoid an import cycle)
    t_lambda: np.ndarray
    archimedean: dict[tuple[str, str], Any] | None = None  # pair -> BivariateSelection
    tie_fraction: np.ndarray
    max_share_single_date: float
    excluded: dict[str, str]

    @model_validator(mode="after")
    def _check(self) -> TailDependence:
        _freeze(self.tau, self.rho_tau, self.pearson, self.empirical_lower, self.empirical_upper,
                self.gaussian_benchmark, self.excess_lower, self.se_lower, self.t_lambda,
                self.tie_fraction)
        return self


def tail_dependence(
    window: EstimationWindow,
    *,
    p: float = TAIL_QUANTILE,
    copula: CopulaSpec | None = None,
    archimedean: bool = True,
    on_degenerate: Literal["raise", "exclude"] = "raise",
    min_count: int = TAIL_MIN_COUNT,
) -> TailDependence:
    """Empirical, Gaussian-benchmark, t-copula and (optionally) Archimedean views (Spec 05 §7).

    ``pearson`` is the Pearson correlation of the window's log returns;
    ``rho_tau = sin(πτ/2)`` is the benchmark correlation; ``excess_lower =
    Λ̂_L(p) − L_Gauss(p; ρ_τ)`` is the headline diagnostic.
    """
    from quant_os.risk.copulas import (  # local import: copulas depends on this module
        CopulaSpec,
        copula_tail_dependence,
        fit_copula,
        select_bivariate,
    )

    spec = CopulaSpec() if copula is None else copula
    if spec.family != "student_t":
        raise ValueError("tail_dependence fits the Student-t copula (Spec 05 §9.3)")
    pobs = pseudo_observations(window, on_degenerate=on_degenerate)
    n = len(pobs.assets)
    _require_pairs(n)
    emp = empirical_tail_dependence(pobs, p, min_count=min_count)
    tau = kendall_tau_matrix(pobs.values)
    rho = tau_to_rho(tau)
    bench = gaussian_tail_concentration(rho, p)
    np.fill_diagonal(bench, 1.0)
    excess = emp.lower - bench
    tfit = fit_copula(pobs, spec, tau=tau)
    t_lambda, _ = copula_tail_dependence(tfit)
    arch = None
    if archimedean:
        # Loop over asset pairs (≤ 91): non-temporal (CLAUDE.md rule 2).
        arch = {
            (pobs.assets[i], pobs.assets[j]): select_bivariate(pobs.u[:, [i, j]])
            for i, j in combinations(range(n), 2)
        }
    return TailDependence(
        assets=pobs.assets, end=pobs.end, n_obs=pobs.n_obs, p=p, k=emp.k, tau=tau,
        rho_tau=rho, pearson=np.corrcoef(pobs.values, rowvar=False),
        empirical_lower=emp.lower, empirical_upper=emp.upper, gaussian_benchmark=bench,
        excess_lower=excess, se_lower=tail_concentration_se(emp.lower, emp.k), t_copula=tfit,
        t_lambda=t_lambda, archimedean=arch, tie_fraction=pobs.tie_fraction,
        max_share_single_date=emp.max_share_single_date, excluded=pobs.excluded,
    )
