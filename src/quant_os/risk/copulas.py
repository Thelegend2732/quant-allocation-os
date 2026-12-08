"""Gaussian, Student-t and bivariate Archimedean copulas (Spec 05 §6).

All fits are semiparametric: they act on pseudo-observations (ranks), never on
return values. Log-likelihoods are vectorized over the ``T`` rows; the only loops
are over solver iterations (Higham projections, a 1-D bounded optimizer) and over
small fixed sets of families / pairs, each justified in place (CLAUDE.md rule 2).
"""

from __future__ import annotations

import warnings
from typing import Literal

import numpy as np
import numpy.typing as npt
from pydantic import BaseModel, ConfigDict, Field, model_validator
from scipy import optimize, special, stats
from scipy.linalg import cholesky, solve_triangular

from quant_os.core.constants import (
    CORR_EIG_FLOOR,
    DEFAULT_SEED,
    NEAR_CORR_MAX_ITER,
    T_COPULA_NU_BOUNDS,
)
from quant_os.core.errors import NumericalError, NumericalWarning
from quant_os.core.numerics import symmetrize
from quant_os.risk.dependence import (
    PseudoObservations,
    _require_pairs,
    kendall_tau_matrix,
    tau_to_rho,
)

FloatArray = npt.NDArray[np.float64]
Seed = int | np.random.Generator
NU_BOUND_TOL = 1e-3  # distance to a ν bound that counts as "at the bound" (Spec 05 §6.2)
COMONOTONIC_TAU = 1.0 - 1e-12
_U_CLIP = 1e-15  # keeps simulated u inside (0, 1) after Φ / t_ν round-off


def _freeze(*arrays: np.ndarray) -> None:
    for a in arrays:
        a.flags.writeable = False


# ───────────────────────────── configuration ─────────────────────────────


class CopulaSpec(BaseModel):
    """Multivariate copula configuration (Spec 05 §9.1)."""

    model_config = ConfigDict(frozen=True)

    family: Literal["gaussian", "student_t"] = "student_t"
    corr_method: Literal["normal_scores", "kendall"] = "kendall"
    nu_bounds: tuple[float, float] = T_COPULA_NU_BOUNDS

    @model_validator(mode="after")
    def _check(self) -> CopulaSpec:
        lo, hi = self.nu_bounds
        if not 0.0 < lo < hi:
            raise ValueError(f"nu_bounds must satisfy 0 < lo < hi, got {self.nu_bounds}")
        if self.family == "student_t" and self.corr_method != "kendall":
            raise ValueError("the Student-t copula uses Kendall-tau inversion (Spec 05 §6.2)")
        return self

    def label(self) -> str:
        return "student_t" if self.family == "student_t" else f"gaussian[{self.corr_method}]"


# ───────────────────────────── fitted models ─────────────────────────────


class GaussianCopulaFit(BaseModel):
    model_config = ConfigDict(frozen=True, arbitrary_types_allowed=True)

    family: Literal["gaussian"] = "gaussian"
    corr: np.ndarray
    method: Literal["normal_scores", "kendall"]
    repair_distance: float
    assets: tuple[str, ...]
    n_obs: int
    loglik: float
    aic: float

    @model_validator(mode="after")
    def _check(self) -> GaussianCopulaFit:
        _freeze(self.corr)
        return self


class StudentTCopulaFit(BaseModel):
    model_config = ConfigDict(frozen=True, arbitrary_types_allowed=True)

    family: Literal["student_t"] = "student_t"
    corr: np.ndarray
    nu: float
    nu_at_bound: Literal["lower", "upper"] | None
    repair_distance: float
    assets: tuple[str, ...]
    n_obs: int
    loglik: float
    aic: float
    solver_status: str

    @model_validator(mode="after")
    def _check(self) -> StudentTCopulaFit:
        _freeze(self.corr)
        return self


CopulaFit = GaussianCopulaFit | StudentTCopulaFit
ArchimedeanFamily = Literal["clayton", "gumbel", "survival_gumbel"]
BivariateFamily = Literal["independence", "gaussian", "student_t", "clayton", "gumbel",
                          "survival_gumbel"]


class ArchimedeanFit(BaseModel):
    """Bivariate Archimedean copula fitted by τ inversion (Spec 05 §6.4)."""

    model_config = ConfigDict(frozen=True)

    family: ArchimedeanFamily
    theta: float
    tau: float
    applicable: bool
    reason: str | None
    lambda_lower: float
    lambda_upper: float
    loglik: float
    aic: float


class BivariateSelection(BaseModel):
    """Pairwise AIC selection among six bivariate families (Spec 05 §6.4)."""

    model_config = ConfigDict(frozen=True)

    family: BivariateFamily
    aic: dict[str, float] = Field(default_factory=dict)
    tau: float
    rho: float
    nu: float | None
    theta: dict[str, float] = Field(default_factory=dict)
    lambda_lower: float
    lambda_upper: float


# ───────────────────────────── correlation repair ─────────────────────────────


def nearest_correlation(
    a: npt.ArrayLike, *, tol: float = 1e-12, max_iter: int = NEAR_CORR_MAX_ITER,
    eig_floor: float = CORR_EIG_FLOOR,
) -> FloatArray:
    """Nearest correlation matrix (Higham 2002, W = I) followed by an eigenvalue floor.

    Alternating projections onto {PSD} and {unit diagonal} with Dykstra's correction,
    stopped when ``‖Y_k − Y_{k−1}‖_F ≤ tol · ‖Y_k‖_F``; then eigenvalues are floored
    at ``eig_floor`` and the diagonal renormalized so the result is strictly PD.
    An input that already is a correlation with ``λ_min ≥ eig_floor`` is returned
    unchanged (up to exact symmetrization). Loop over solver iterations, not dates.

    Raises
    ------
    ValueError
        Not square / not finite.
    NumericalError
        No convergence within ``max_iter`` iterations (Spec 05 E8).
    """
    m = symmetrize(a)
    if m.ndim != 2 or m.shape[0] != m.shape[1] or not np.isfinite(m).all():
        raise ValueError("input must be a finite square matrix")
    n = m.shape[0]
    if n == 0:
        return m
    if np.allclose(np.diag(m), 1.0, rtol=0.0, atol=1e-14) and np.linalg.eigvalsh(m)[0] >= eig_floor:
        out = m.copy()
        np.fill_diagonal(out, 1.0)
        return out
    y = m.copy()
    ds = np.zeros_like(m)
    converged = False
    for _ in range(max_iter):  # solver iterations, not observations
        r = y - ds
        val, vec = np.linalg.eigh(r)
        x = symmetrize((vec * np.clip(val, 0.0, None)) @ vec.T)
        ds = x - r
        y_new = x.copy()
        np.fill_diagonal(y_new, 1.0)
        if np.linalg.norm(y_new - y) <= tol * max(np.linalg.norm(y_new), 1.0):
            y = y_new
            converged = True
            break
        y = y_new
    if not converged:
        raise NumericalError(f"nearest-correlation projection did not converge in {max_iter} "
                             "iterations")
    val, vec = np.linalg.eigh(y)
    if val[0] < eig_floor:
        y = symmetrize((vec * np.clip(val, eig_floor, None)) @ vec.T)
        d = 1.0 / np.sqrt(np.diag(y))
        y = symmetrize(y * np.outer(d, d))
    np.fill_diagonal(y, 1.0)
    return y


def _repair(raw: FloatArray) -> tuple[FloatArray, float]:
    fixed = nearest_correlation(raw)
    return fixed, float(np.linalg.norm(fixed - raw))


# ───────────────────────────── log-densities ─────────────────────────────


def _chol(corr: FloatArray) -> FloatArray:
    try:
        return cholesky(corr, lower=True)
    except np.linalg.LinAlgError as exc:  # pragma: no cover - repaired matrices are PD
        raise NumericalError("copula correlation is not positive definite") from exc


def gaussian_copula_logpdf(u: npt.ArrayLike, corr: npt.ArrayLike) -> FloatArray:
    """Row log-densities ``−½ ln|P| − ½ zᵀ(P⁻¹ − I)z``, ``z = Φ⁻¹(u)``."""
    z = special.ndtri(np.asarray(u, dtype=np.float64))
    lo = _chol(np.asarray(corr, dtype=np.float64))
    w = solve_triangular(lo, z.T, lower=True)
    logdet = 2.0 * np.log(np.diag(lo)).sum()
    return -0.5 * logdet - 0.5 * ((w * w).sum(axis=0) - (z * z).sum(axis=1))


def t_copula_logpdf(u: npt.ArrayLike, corr: npt.ArrayLike, nu: float) -> FloatArray:
    """Row log-densities of the t copula (Spec 05 §6.2), vectorized over all rows."""
    uu = np.asarray(u, dtype=np.float64)
    n = uu.shape[1]
    y = special.stdtrit(nu, uu)
    lo = _chol(np.asarray(corr, dtype=np.float64))
    w = solve_triangular(lo, y.T, lower=True)
    quad = (w * w).sum(axis=0)
    logdet = 2.0 * np.log(np.diag(lo)).sum()
    joint = (special.gammaln((nu + n) / 2.0) - special.gammaln(nu / 2.0)
             - 0.5 * n * np.log(nu * np.pi) - 0.5 * logdet
             - 0.5 * (nu + n) * np.log1p(quad / nu))
    margins = (special.gammaln((nu + 1) / 2.0) - special.gammaln(nu / 2.0)
               - 0.5 * np.log(nu * np.pi) - 0.5 * (nu + 1) * np.log1p(y * y / nu)).sum(axis=1)
    return joint - margins


def clayton_logpdf(u: npt.ArrayLike, theta: float) -> FloatArray:
    """``ln c(u,v) = ln(1+θ) − (1+θ)(ln u + ln v) − (2 + 1/θ) ln(u^−θ + v^−θ − 1)``."""
    a = np.asarray(u, dtype=np.float64)
    lu, lv = np.log(a[:, 0]), np.log(a[:, 1])
    with np.errstate(over="ignore", invalid="ignore"):  # extreme θ → non-finite, skipped by AIC
        s = np.exp(-theta * lu) + np.exp(-theta * lv) - 1.0
        return np.log1p(theta) - (1.0 + theta) * (lu + lv) - (2.0 + 1.0 / theta) * np.log(s)


def gumbel_logpdf(u: npt.ArrayLike, theta: float) -> FloatArray:
    """Gumbel density with ``x = −ln u``, ``y = −ln v``, ``s = x^θ + y^θ``, ``A = s^{1/θ}``:
    ``ln c = −A + x + y + (θ−1)(ln x + ln y) + (1/θ − 2) ln s + ln(A + θ − 1)``.
    """
    a = np.asarray(u, dtype=np.float64)
    x, y = -np.log(a[:, 0]), -np.log(a[:, 1])
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):  # extreme θ, see Clayton
        s = x**theta + y**theta
        big_a = s ** (1.0 / theta)
        return (-big_a + x + y + (theta - 1.0) * (np.log(x) + np.log(y))
                + (1.0 / theta - 2.0) * np.log(s) + np.log(big_a + theta - 1.0))


# ───────────────────────────── multivariate fits ─────────────────────────────


def _n_corr_params(n: int) -> int:
    return n * (n - 1) // 2


def fit_gaussian_copula(
    pobs: PseudoObservations, method: Literal["normal_scores", "kendall"] = "normal_scores",
    *, tau: FloatArray | None = None,
) -> GaussianCopulaFit:
    """Gaussian copula: van der Waerden correlation or ``sin(πτ/2)`` + repair (Spec 05 §6.1)."""
    u = pobs.u
    n = u.shape[1]
    _require_pairs(n)
    if method == "normal_scores":
        raw = np.corrcoef(special.ndtri(u), rowvar=False)
    elif method == "kendall":
        raw = tau_to_rho(kendall_tau_matrix(pobs.values) if tau is None else tau)
    else:
        raise ValueError(f"unknown method {method!r}")
    corr, dist = _repair(raw)
    ll = float(gaussian_copula_logpdf(u, corr).sum())
    return GaussianCopulaFit(corr=corr, method=method, repair_distance=dist, assets=pobs.assets,
                             n_obs=pobs.n_obs, loglik=ll, aic=2.0 * _n_corr_params(n) - 2.0 * ll)


def _fit_nu(u: FloatArray, corr: FloatArray, bounds: tuple[float, float]) -> tuple[float, float, str]:
    """Profile MLE of ν on ``bounds`` (bounded Brent; solver iterations, not dates)."""
    res = optimize.minimize_scalar(
        lambda nu: -float(t_copula_logpdf(u, corr, nu).sum()),
        bounds=bounds, method="bounded", options={"xatol": 1e-6},
    )
    status = f"success={res.success}; nfev={res.nfev}; {getattr(res, 'message', '')}"
    if not res.success or not np.isfinite(res.fun):
        raise NumericalError(f"t-copula ν optimization failed: {status}")
    return float(res.x), -float(res.fun), status


def fit_t_copula(
    pobs: PseudoObservations, nu_bounds: tuple[float, float] = T_COPULA_NU_BOUNDS,
    *, tau: FloatArray | None = None,
) -> StudentTCopulaFit:
    """Two-step t copula: ``P = sin(πτ/2)`` (+ Higham repair), then profile MLE of ν.

    Warns
    -----
    NumericalWarning
        ``ν̂`` at the lower bound (Spec 05 §6.2, E7).
    """
    u = pobs.u
    n = u.shape[1]
    _require_pairs(n)
    raw = tau_to_rho(kendall_tau_matrix(pobs.values) if tau is None else tau)
    corr, dist = _repair(raw)
    nu, ll, status = _fit_nu(u, corr, nu_bounds)
    lo, hi = nu_bounds
    at: Literal["lower", "upper"] | None = None
    if nu >= hi - NU_BOUND_TOL:
        at = "upper"
    elif nu <= lo + NU_BOUND_TOL:
        at = "lower"
        warnings.warn(f"t-copula ν̂ at its lower bound {lo}: extreme tail dependence or "
                      "misspecification", NumericalWarning, stacklevel=2)
    return StudentTCopulaFit(corr=corr, nu=nu, nu_at_bound=at, repair_distance=dist,
                             assets=pobs.assets, n_obs=pobs.n_obs, loglik=ll,
                             aic=2.0 * (_n_corr_params(n) + 1) - 2.0 * ll, solver_status=status)


def fit_copula(pobs: PseudoObservations, spec: CopulaSpec | None = None, *,
               tau: FloatArray | None = None) -> CopulaFit:
    """Dispatch on ``spec.family`` (Spec 05 §9.2). ``tau`` may pass a precomputed matrix."""
    spec = CopulaSpec() if spec is None else spec
    if spec.family == "gaussian":
        return fit_gaussian_copula(pobs, spec.corr_method, tau=tau)
    return fit_t_copula(pobs, spec.nu_bounds, tau=tau)


# ───────────────────────────── tail dependence formulas ─────────────────────────────


def t_tail_dependence(rho: npt.ArrayLike, nu: float) -> FloatArray:
    """``λ = 2 t_{ν+1}(−√((ν+1)(1−ρ)/(1+ρ)))`` (Embrechts et al. 2002), vectorized."""
    r = np.clip(np.asarray(rho, dtype=np.float64), -1.0, 1.0)
    with np.errstate(divide="ignore", invalid="ignore"):
        arg = -np.sqrt((nu + 1.0) * (1.0 - r) / (1.0 + r))
    return np.where(r <= -1.0, 0.0, 2.0 * special.stdtr(nu + 1.0, np.where(r <= -1.0, 0.0, arg)))


def copula_tail_dependence(fit: CopulaFit) -> tuple[FloatArray, FloatArray]:
    """``(λ_L, λ_U)`` matrices of a fitted multivariate copula (unit diagonal)."""
    if isinstance(fit, GaussianCopulaFit):
        lam = np.eye(fit.corr.shape[0])
        return lam, lam.copy()
    lam = t_tail_dependence(fit.corr, fit.nu)
    np.fill_diagonal(lam, 1.0)
    return lam, lam.copy()


def clayton_theta(tau: float) -> float:
    return 2.0 * tau / (1.0 - tau)


def gumbel_theta(tau: float) -> float:
    return 1.0 / (1.0 - tau)


# ───────────────────────────── bivariate Archimedean ─────────────────────────────


def _check_bivariate(u: npt.ArrayLike) -> FloatArray:
    a = np.asarray(u, dtype=np.float64)
    if a.ndim != 2 or a.shape[1] != 2:
        raise ValueError("bivariate copulas need u of shape (T, 2)")
    if not ((a > 0.0) & (a < 1.0)).all():
        raise ValueError("pseudo-observations must lie in (0, 1)")
    return a


def fit_archimedean(u: npt.ArrayLike, family: ArchimedeanFamily, *,
                    tau: float | None = None) -> ArchimedeanFit:
    """τ-inversion fit of Clayton / Gumbel / survival Gumbel (Spec 05 §6.4).

    ``τ ≤ 0`` (Clayton) or ``τ < 0`` (Gumbel family) → ``applicable=False``,
    ``reason="negative_dependence"``, λ reported as NaN (not estimated).
    ``τ ≥ 1 − 1e-12`` → ``θ = inf``, ``λ = 1``, ``reason="comonotonic"``.
    """
    a = _check_bivariate(u)
    t = float(stats.kendalltau(a[:, 0], a[:, 1], variant="b").statistic) if tau is None else tau
    nan = float("nan")
    lower_tail = family in ("clayton", "survival_gumbel")
    if t >= COMONOTONIC_TAU:
        return ArchimedeanFit(family=family, theta=float("inf"), tau=t, applicable=True,
                              reason="comonotonic", lambda_lower=1.0 if lower_tail else 0.0,
                              lambda_upper=0.0 if lower_tail else 1.0, loglik=nan, aic=nan)
    if (family == "clayton" and t <= 0.0) or (family != "clayton" and t < 0.0):
        return ArchimedeanFit(family=family, theta=nan, tau=t, applicable=False,
                              reason="negative_dependence", lambda_lower=nan, lambda_upper=nan,
                              loglik=nan, aic=nan)
    if family == "clayton":
        theta = clayton_theta(t)
        ll = float(clayton_logpdf(a, theta).sum())
        lam_l, lam_u = 2.0 ** (-1.0 / theta), 0.0
    else:
        theta = gumbel_theta(t)
        ll = float(gumbel_logpdf(a if family == "gumbel" else 1.0 - a, theta).sum())
        lam = 2.0 - 2.0 ** (1.0 / theta)
        lam_l, lam_u = (0.0, lam) if family == "gumbel" else (lam, 0.0)
    return ArchimedeanFit(family=family, theta=theta, tau=t, applicable=True, reason=None,
                          lambda_lower=lam_l, lambda_upper=lam_u, loglik=ll, aic=2.0 - 2.0 * ll)


def select_bivariate(u: npt.ArrayLike,
                     nu_bounds: tuple[float, float] = T_COPULA_NU_BOUNDS) -> BivariateSelection:
    """AIC selection among {independence, Gaussian, t, Clayton, Gumbel, survival Gumbel}.

    Gaussian and t use ``ρ = sin(πτ/2)`` (t: profile-MLE ν); Archimedean families use
    τ inversion. Families that are not applicable (negative τ, comonotonic) are
    skipped. Loop over ≤ 6 families: a fixed, non-temporal set. Diagnostic only.
    """
    a = _check_bivariate(u)
    tau = float(stats.kendalltau(a[:, 0], a[:, 1], variant="b").statistic)
    rho = float(np.clip(tau_to_rho(tau), -1.0 + 1e-8, 1.0 - 1e-8))
    corr = np.array([[1.0, rho], [rho, 1.0]])
    aic: dict[str, float] = {"independence": 0.0}
    lams: dict[str, tuple[float, float]] = {"independence": (0.0, 0.0), "gaussian": (0.0, 0.0)}
    thetas: dict[str, float] = {}
    aic["gaussian"] = 2.0 - 2.0 * float(gaussian_copula_logpdf(a, corr).sum())
    nu, ll_t, _ = _fit_nu(a, corr, nu_bounds)
    aic["student_t"] = 4.0 - 2.0 * ll_t
    lt = float(t_tail_dependence(rho, nu))
    lams["student_t"] = (lt, lt)
    for fam in ("clayton", "gumbel", "survival_gumbel"):  # three fixed families
        f = fit_archimedean(a, fam, tau=tau)
        if f.applicable and np.isfinite(f.aic):
            aic[fam] = f.aic
            lams[fam] = (f.lambda_lower, f.lambda_upper)
            thetas[fam] = f.theta
    best = min(aic, key=lambda k: aic[k])
    return BivariateSelection(family=best, aic=aic, tau=tau, rho=rho, nu=nu, theta=thetas,
                              lambda_lower=lams[best][0], lambda_upper=lams[best][1])


# ───────────────────────────── simulation ─────────────────────────────


def _rng(seed: Seed) -> np.random.Generator:
    return seed if isinstance(seed, np.random.Generator) else np.random.default_rng(seed)


def _clip_u(u: FloatArray) -> FloatArray:
    return np.clip(u, _U_CLIP, 1.0 - _U_CLIP)


def simulate_copula(fit: CopulaFit | ArchimedeanFit, n_paths: int, *,
                    seed: Seed = DEFAULT_SEED) -> FloatArray:
    """Draw ``(M, N)`` uniforms from a fitted copula (Spec 05 §6.5), vectorized over M.

    Gaussian: ``U = Φ(G Lᵀ)``; t: ``U = t_ν(G Lᵀ / √(W/ν))``, ``W ~ χ²_ν``;
    Clayton / Gumbel: Marshall–Olkin with Gamma / positive-stable frailty
    (Kanter's representation); survival Gumbel: ``1 − U``.
    """
    if n_paths < 1:
        raise ValueError("n_paths must be >= 1")
    rng = _rng(seed)
    if isinstance(fit, ArchimedeanFit):
        return _simulate_archimedean(fit, n_paths, rng)
    lo = _chol(fit.corr)
    z = rng.standard_normal((n_paths, fit.corr.shape[0])) @ lo.T
    if isinstance(fit, GaussianCopulaFit):
        return _clip_u(special.ndtr(z))
    w = rng.chisquare(fit.nu, size=(n_paths, 1))
    return _clip_u(special.stdtr(fit.nu, z / np.sqrt(w / fit.nu)))


def _simulate_archimedean(fit: ArchimedeanFit, m: int, rng: np.random.Generator) -> FloatArray:
    if not fit.applicable:
        raise ValueError(f"cannot simulate a non-applicable {fit.family} copula ({fit.reason})")
    if not np.isfinite(fit.theta):  # comonotonic
        v = rng.uniform(size=(m, 1))
        return _clip_u(np.repeat(v, 2, axis=1))
    e = rng.exponential(size=(m, 2))
    if fit.family == "clayton":
        v = rng.gamma(1.0 / fit.theta, 1.0, size=(m, 1))
        return _clip_u((1.0 + e / v) ** (-1.0 / fit.theta))
    alpha = 1.0 / fit.theta
    if alpha >= 1.0:  # θ = 1: independence
        u = np.exp(-e)
    else:
        phi = rng.uniform(0.0, np.pi, size=(m, 1))
        w = rng.exponential(size=(m, 1))
        v = (np.sin(alpha * phi) / np.sin(phi) ** (1.0 / alpha)
             * (np.sin((1.0 - alpha) * phi) / w) ** ((1.0 - alpha) / alpha))
        u = np.exp(-((e / v) ** alpha))
    u = _clip_u(u)
    return 1.0 - u if fit.family == "survival_gumbel" else u
