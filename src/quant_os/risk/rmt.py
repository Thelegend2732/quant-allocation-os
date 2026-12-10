"""Random Matrix Theory denoising and detoning of correlation matrices (Spec 04 §6).

References: Marčenko & Pastur (1967); Laloux et al. (1999); López de Prado (2020),
*Machine Learning for Asset Managers*, ch. 2 (snippets 2.4–2.6, 2.10).
"""

from __future__ import annotations

import warnings
from typing import Any

import numpy as np
import numpy.typing as npt
from pydantic import BaseModel, ConfigDict, model_validator
from scipy.optimize import minimize

from quant_os.core.constants import (
    DETONE_GAP_TOL,
    MP_CERT_REL_GRAD,
    MP_CERT_STEP,
    MP_GRID_POINTS,
    MP_SIGMA2_BOUNDS,
    RMT_KDE_BANDWIDTH,
    RMT_MIN_ASSETS,
)
from quant_os.core.errors import NumericalError, NumericalWarning
from quant_os.core.numerics import ensure_psd, symmetrize
from quant_os.risk.specs import DenoiseMethod, MPFit

FloatArray = npt.NDArray[np.float64]


def marchenko_pastur_bounds(q: float, sigma2: float) -> tuple[float, float]:
    """``λ± = σ²(1 ± √(1/q))²`` for ``q = T/N > 0``."""
    if not (q > 0.0 and sigma2 > 0.0):
        raise ValueError(f"q and sigma2 must be > 0, got q={q}, sigma2={sigma2}")
    root = np.sqrt(1.0 / q)
    return float(sigma2 * (1.0 - root) ** 2), float(sigma2 * (1.0 + root) ** 2)


def marchenko_pastur_pdf(lam: npt.ArrayLike, q: float, sigma2: float) -> FloatArray:
    """Continuous part of the Marčenko-Pastur density.

    ``f(λ) = q/(2πσ²λ) · √((λ+ − λ)(λ − λ−))`` on ``[λ−, λ+]``, 0 elsewhere. It
    integrates to 1 for ``q ≥ 1`` and to ``q`` for ``q < 1`` (the rest is a point mass
    at 0).
    """
    x = np.asarray(lam, dtype=np.float64)
    lo, hi = marchenko_pastur_bounds(q, sigma2)
    inside = (x > lo) & (x < hi) & (x > 0.0)
    safe = np.where(inside, x, 1.0)
    pdf = q / (2.0 * np.pi * sigma2 * safe) * np.sqrt(np.clip((hi - safe) * (safe - lo), 0.0, None))
    return np.where(inside, pdf, 0.0)


def gaussian_kde(points: npt.ArrayLike, grid: npt.ArrayLike, bandwidth: float) -> FloatArray:
    """Gaussian KDE ``(1/(n b √(2π))) Σ_i exp(−(x − p_i)²/(2b²))`` on ``grid`` (broadcast)."""
    p = np.asarray(points, dtype=np.float64)
    g = np.asarray(grid, dtype=np.float64)
    z = (g[:, None] - p[None, :]) / bandwidth
    return np.exp(-0.5 * z * z).sum(axis=1) / (p.size * bandwidth * np.sqrt(2.0 * np.pi))


class MPFitResult(BaseModel):
    """Fitted noise variance and the implied Marčenko-Pastur edges."""

    model_config = ConfigDict(frozen=True)

    sigma2: float
    lambda_minus: float
    lambda_plus: float
    method: str
    status: str
    certified: bool = False  # Spec 04 Rev 3: ABNORMAL stop accepted at a certified local minimum


def _mp_sse(sigma2: float, eigenvalues: FloatArray, q: float) -> float:
    lo, hi = marchenko_pastur_bounds(q, sigma2)
    grid = np.linspace(lo, hi, MP_GRID_POINTS)
    diff = gaussian_kde(eigenvalues, grid, RMT_KDE_BANDWIDTH) - marchenko_pastur_pdf(grid, q, sigma2)
    # The endpoint λ− can be 0 when q = 1; marchenko_pastur_pdf already returns 0 there.
    return float(diff @ diff)


def fit_mp_sigma2(eigenvalues: npt.ArrayLike, q: float, *, method: MPFit = "kde") -> MPFitResult:
    """Fit the noise variance ``σ²`` of a correlation spectrum (Spec 04 §6.2).

    ``kde``: minimize the squared error between a Gaussian KDE (bandwidth
    ``RMT_KDE_BANDWIDTH``) of the eigenvalues and the MP density on a
    ``MP_GRID_POINTS`` grid over ``[λ−, λ+]``; L-BFGS-B from 0.5, bounds
    ``MP_SIGMA2_BOUNDS`` (MLAM snippet 2.4; skfolio parity). ``laloux``:
    ``σ² = 1 − λ₁/N``.

    Raises
    ------
    NumericalError
        The optimizer reports failure (Spec 04 E10).
    """
    ev = np.asarray(eigenvalues, dtype=np.float64)
    lo_b, hi_b = MP_SIGMA2_BOUNDS
    certified = False
    if method == "laloux":
        sigma2 = float(np.clip(1.0 - ev.max() / ev.size, lo_b, hi_b))
        status = "closed_form"
    elif method == "kde":
        res = minimize(lambda v: _mp_sse(float(v[0]), ev, q), x0=np.array([0.5]),
                       bounds=((lo_b, hi_b),), method="L-BFGS-B")
        sigma2 = float(res.x[0])
        status = str(res.message)
        if not res.success:
            if not _certified_minimum(res, ev, q):
                raise NumericalError(f"Marčenko-Pastur fit did not converge: {res.message}")
            status, certified = "ABNORMAL (certified local minimum)", True
    else:
        raise ValueError(f"unknown mp_fit {method!r}")
    lm, lp = marchenko_pastur_bounds(q, sigma2)
    return MPFitResult(sigma2=sigma2, lambda_minus=lm, lambda_plus=lp, method=method, status=status,
                       certified=certified)


def _certified_minimum(res: Any, eigenvalues: FloatArray, q: float) -> bool:
    """Spec 04 Rev 3 R1: accept an L-BFGS-B ``ABNORMAL`` stop only at a certified local minimum.

    (i) ``f(x ± h) ≥ f(x)`` for each side ``x ± h`` inside ``MP_SIGMA2_BOUNDS`` (at a bound only the
    interior side), ``h = MP_CERT_STEP``; (ii) projected gradient ``|g|·max(x, h) ≤
    MP_CERT_REL_GRAD·f(x)``, with ``g`` set to 0 at a bound when it points outward.
    """
    if not str(res.message).upper().startswith("ABNORMAL"):
        return False
    lo_b, hi_b = MP_SIGMA2_BOUNDS
    x, h = float(res.x[0]), MP_CERT_STEP
    fx = _mp_sse(x, eigenvalues, q)
    if not np.isfinite(fx):
        return False
    sides = [s for s in (x - h, x + h) if lo_b <= s <= hi_b]  # at most two points (non-temporal)
    if not sides or any(_mp_sse(s, eigenvalues, q) < fx for s in sides):
        return False
    jac = getattr(res, "jac", None)
    if jac is None or not np.all(np.isfinite(np.asarray(jac, dtype=np.float64))):
        return False
    g = float(np.asarray(jac, dtype=np.float64).ravel()[0])
    if (x <= lo_b and g > 0.0) or (x >= hi_b and g < 0.0):
        g = 0.0  # outward-pointing gradient at an active bound
    return abs(g) * max(x, h) <= MP_CERT_REL_GRAD * fx


def sorted_eigh(matrix: npt.ArrayLike) -> tuple[FloatArray, FloatArray]:
    """Eigenvalues (descending) and matching eigenvectors (columns) of a symmetric matrix."""
    val, vec = np.linalg.eigh(symmetrize(matrix))
    order = np.argsort(val)[::-1]
    return val[order], vec[:, order]


def unit_diagonal(matrix: npt.ArrayLike) -> FloatArray:
    """``diag(M)^{-½} M diag(M)^{-½}``, clipped to ``[−1, 1]``, unit diagonal, symmetric."""
    m = np.asarray(matrix, dtype=np.float64)
    d = np.sqrt(np.diag(m))
    c = np.clip(m / np.outer(d, d), -1.0, 1.0)
    c = symmetrize(c)
    np.fill_diagonal(c, 1.0)
    return c


def _check_corr(corr: npt.ArrayLike) -> FloatArray:
    c = np.asarray(corr, dtype=np.float64)
    if c.ndim != 2 or c.shape[0] != c.shape[1]:
        raise ValueError(f"correlation must be square, got shape {c.shape}")
    if not np.isfinite(c).all():
        raise ValueError("correlation contains non-finite values")
    if not np.allclose(np.diag(c), 1.0, atol=1e-10):
        raise ValueError("correlation must have a unit diagonal")
    return ensure_psd(c, warn_condition=False)  # NumericalError if materially non-PSD


class DenoiseResult(BaseModel):
    """Output of ``rmt_denoise``.

    Attributes
    ----------
    corr : ndarray (N, N)           denoised correlation (unit diagonal)
    n_factors : int                 eigenvalues above λ+
    fit : MPFitResult | None        None when skipped
    eigenvalues_before : (N,)       of the input correlation, descending
    eigenvalues_after : (N,)        of ``corr``, descending
    skipped : str | None            "small_n" when N < RMT_MIN_ASSETS
    """

    model_config = ConfigDict(frozen=True, arbitrary_types_allowed=True)

    corr: np.ndarray
    n_factors: int | None
    fit: MPFitResult | None
    eigenvalues_before: np.ndarray
    eigenvalues_after: np.ndarray
    skipped: str | None = None

    @model_validator(mode="after")
    def _freeze(self) -> DenoiseResult:
        for a in (self.corr, self.eigenvalues_before, self.eigenvalues_after):
            a.flags.writeable = False
        return self


def rmt_denoise(
    corr: npt.ArrayLike,
    q: float,
    *,
    method: DenoiseMethod = "constant_residual",
    mp_fit: MPFit = "kde",
    alpha: float = 0.0,
) -> DenoiseResult:
    """Marčenko-Pastur denoising of a correlation matrix (Spec 04 §6.3).

    With ``C = VΛVᵀ`` (descending) and ``k = #{λ_i > λ+}``:

    * ``constant_residual``: noise eigenvalues replaced by their mean (trace kept);
    * ``targeted_shrinkage``: ``V_sΛ_sV_sᵀ + αV_nΛ_nV_nᵀ + (1−α)diag(V_nΛ_nV_nᵀ)``;

    then renormalized to a unit diagonal. ``k = N`` returns ``C`` unchanged; with
    ``N < RMT_MIN_ASSETS`` the input passes through with a ``NumericalWarning``.

    Parameters
    ----------
    corr : array_like (N, N)
        Correlation matrix (unit diagonal, PSD).
    q : float
        ``T_eff / N`` of the estimate behind ``corr``.
    method, mp_fit, alpha
        See ``DenoiseSpec``.
    """
    if not 0.0 <= alpha <= 1.0:
        raise ValueError(f"alpha must be in [0, 1], got {alpha}")
    c = _check_corr(corr)
    n = c.shape[0]
    val, vec = sorted_eigh(c)
    if n < RMT_MIN_ASSETS:
        warnings.warn(
            f"RMT denoising skipped: {n} assets < RMT_MIN_ASSETS={RMT_MIN_ASSETS}",
            NumericalWarning,
            stacklevel=2,
        )
        return DenoiseResult(corr=c, n_factors=None, fit=None, eigenvalues_before=val,
                             eigenvalues_after=val.copy(), skipped="small_n")
    fit = fit_mp_sigma2(val, q, method=mp_fit)
    k = int((val > fit.lambda_plus).sum())
    if k == n:
        out = c
    elif method == "constant_residual":
        lam = val.copy()
        lam[k:] = val[k:].sum() / (n - k)
        out = unit_diagonal((vec * lam) @ vec.T)
    elif method == "targeted_shrinkage":
        vs, vn = vec[:, :k], vec[:, k:]
        signal = (vs * val[:k]) @ vs.T
        noise = (vn * val[k:]) @ vn.T
        out = unit_diagonal(signal + alpha * noise + (1.0 - alpha) * np.diag(np.diag(noise)))
    else:
        raise ValueError(f"unknown denoise method {method!r}")
    out = ensure_psd(out, warn_condition=False)
    after, _ = sorted_eigh(out)
    return DenoiseResult(corr=out, n_factors=k, fit=fit, eigenvalues_before=val,
                         eigenvalues_after=after)


class DetoneResult(BaseModel):
    """Output of ``detone``.

    Attributes
    ----------
    corr : ndarray (N, N)    detoned correlation, or the input unchanged when skipped
    skipped : str | None     "no_market_mode" when the spectral-gap guard fired (Rev 2)
    gap : float              relative gap ``(λ_m − λ_{m+1}) / λ_1`` of the input
    """

    model_config = ConfigDict(frozen=True, arbitrary_types_allowed=True)

    corr: np.ndarray
    skipped: str | None = None
    gap: float

    @model_validator(mode="after")
    def _freeze(self) -> DetoneResult:
        self.corr.flags.writeable = False
        return self


def detone(
    corr: npt.ArrayLike, *, n_markets: int = 1, n_factors: int | None = None
) -> DetoneResult:
    """Remove the top ``n_markets`` eigen-modes and renormalize (Spec 04 §6.4, Rev 2).

    ``C_dt = C − Σ_{i≤m} λ_i v_i v_iᵀ`` (eigen-pairs of ``C`` itself), then unit
    diagonal. The result has rank ``N − m``: singular by construction.

    Spectral-gap guard (Rev 2): the removed modes must span a complete, separated
    eigenspace. If ``n_factors`` (signal eigenvalues found by a preceding denoise) is
    ``< n_markets``, or ``λ_m − λ_{m+1} ≤ DETONE_GAP_TOL · λ_1``, the partial projector
    is not unique (``eigh`` picks an arbitrary basis of a degenerate eigenspace), so
    ``C`` is returned unchanged with ``skipped="no_market_mode"`` and a
    ``NumericalWarning``.

    Parameters
    ----------
    corr : array_like (N, N)
        Correlation matrix (unit diagonal, PSD).
    n_markets : int
        Number of leading modes ``m`` to remove, ``1 ≤ m < N``.
    n_factors : int, optional
        ``k`` of a preceding ``rmt_denoise`` (``None`` when there is none).

    Raises
    ------
    ValueError
        ``n_markets < 1`` or ``n_markets >= N``.
    NumericalError
        An asset is fully explained by the removed modes (diagonal ``≤ 1e-12``).
    """
    c = _check_corr(corr)
    n = c.shape[0]
    if not 1 <= n_markets < n:
        raise ValueError(f"n_markets must be in [1, N-1] = [1, {n - 1}], got {n_markets}")
    val, vec = sorted_eigh(c)
    gap = float((val[n_markets - 1] - val[n_markets]) / val[0])
    reason = None
    if n_factors is not None and n_factors < n_markets:
        reason = f"denoise found k={n_factors} < n_markets={n_markets} signal modes"
    elif gap <= DETONE_GAP_TOL:
        reason = f"relative gap λ_m − λ_m+1 = {gap:.2e} ≤ DETONE_GAP_TOL={DETONE_GAP_TOL:g}"
    if reason is not None:
        warnings.warn(f"detoning skipped (no_market_mode): {reason}", NumericalWarning, stacklevel=2)
        return DetoneResult(corr=c.copy(), skipped="no_market_mode", gap=gap)
    vm = vec[:, :n_markets]
    resid = symmetrize(c - (vm * val[:n_markets]) @ vm.T)
    if (np.diag(resid) <= 1e-12).any():
        raise NumericalError("detoning removed all variance of at least one asset")
    return DetoneResult(corr=unit_diagonal(resid), gap=gap)
