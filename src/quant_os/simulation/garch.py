"""GJR-GARCH(1,1) with Student-t QMLE, vectorized filter and variance simulation (Spec 09 §7). Pure.

``ℓ_s = μ + ε_s``, ``ε_s = σ_s z_s``,
``σ²_s = ω + (α + γ·1{ε_{s−1} < 0}) ε²_{s−1} + β σ²_{s−1}``.

Stationarity is imposed by the parametrization (P3): persistence
``π = α + γ/2 + β = π_max·logistic(u_π)`` with ``π_max = 1 − GARCH_PERSIST_MARGIN``, shares of
``(α, γ/2, β)`` by a softmax, ``ω = σ̄²(1 − π)`` with ``σ̄² = exp(u_v)·Var(ℓ)``,
``ν = ν_lo + (ν_hi − ν_lo)·logistic(u_ν)``.

The filter is linear in ``σ²`` given ``ε`` and runs as one ``scipy.signal.lfilter`` call; the
simulated variance recursion ``σ²_{s+1} = ω + c_s σ²_s`` (random ``c_s``) is solved in closed
form with cumulative sums in log space (no loop over dates).
"""

from __future__ import annotations

import math

import numpy as np
import numpy.typing as npt
from pydantic import BaseModel, ConfigDict
from scipy import optimize, signal, special

from quant_os.core.constants import (
    DEFAULT_EWMA_HALF_LIFE,
    GARCH_INIT_WINDOW,
    GARCH_MIN_OBS,
    GARCH_NU_BOUNDS,
    GARCH_PERSIST_MARGIN,
)
from quant_os.core.errors import InsufficientDataError, NumericalError

FloatArray = npt.NDArray[np.float64]
PI_MAX = 1.0 - GARCH_PERSIST_MARGIN
_NU_LO, _NU_HI = GARCH_NU_BOUNDS


class GarchParams(BaseModel):
    """Fitted GJR-GARCH(1,1)-t parameters of one asset (daily log returns)."""

    model_config = ConfigDict(frozen=True)
    asset: str = ""
    mu: float
    omega: float
    alpha: float
    gamma: float
    beta: float
    nu: float | None = None  # None = Gaussian
    loglik: float = float("nan")
    n_obs: int = 0
    converged: bool = True
    kind: str = "gjr"  # "gjr" | "ewma" (fallback, E8)
    sigma2_init: float = float("nan")

    @property
    def persistence(self) -> float:
        return self.alpha + 0.5 * self.gamma + self.beta

    @property
    def at_bound(self) -> bool:
        return self.kind == "gjr" and self.persistence > PI_MAX - 1e-4

    @property
    def long_run_variance(self) -> float:
        p = self.persistence
        return self.omega / (1.0 - p) if p < 1.0 else float("inf")

    @property
    def half_life(self) -> float:
        p = self.persistence
        return math.log(0.5) / math.log(p) if 0.0 < p < 1.0 else float("inf")


def _logistic(x: float) -> float:
    return float(special.expit(x))


def _unpack(u: FloatArray, scale: float, var: float) -> tuple[float, float, float, float, float, float]:
    """Unconstrained vector → ``(μ, ω, α, γ, β, ν)``."""
    mu = u[0] * scale
    pi = PI_MAX * _logistic(u[1])
    e = np.exp(np.array([u[2], u[3], 0.0]) - max(u[2], u[3], 0.0))
    sh = e / e.sum()
    a, g2, b = pi * sh
    vbar = math.exp(u[4]) * var
    nu = _NU_LO + (_NU_HI - _NU_LO) * _logistic(u[5])
    return mu, vbar * (1.0 - pi), float(a), float(2.0 * g2), float(b), nu


def _pack(mu: float, alpha: float, gamma: float, beta: float, vbar_ratio: float, nu: float, scale: float
          ) -> FloatArray:
    pi = alpha + 0.5 * gamma + beta
    r = min(max(pi / PI_MAX, 1e-6), 1.0 - 1e-6)  # interior start even for a fit at the bound
    lp = math.log(r) - math.log1p(-r)
    sh = np.array([alpha, 0.5 * gamma, beta]) / pi
    sh = np.maximum(sh, 1e-8)
    x = (nu - _NU_LO) / (_NU_HI - _NU_LO)
    return np.array([mu / scale, lp, math.log(sh[0] / sh[2]), math.log(sh[1] / sh[2]), math.log(vbar_ratio),
                     math.log(x / (1.0 - x))])


def variance_path(eps: FloatArray, omega: float, alpha: float, gamma: float, beta: float, sigma2_1: float
                  ) -> FloatArray:
    """``σ²_1 … σ²_T`` given residuals ``ε`` (one ``lfilter`` call, §7.2)."""
    a = (alpha + gamma * (eps[:-1] < 0.0)) * eps[:-1] ** 2
    if eps.shape[0] == 1:
        return np.array([sigma2_1])
    y, _ = signal.lfilter([1.0], [1.0, -beta], omega + a, zi=np.array([beta * sigma2_1]))
    return np.concatenate([[sigma2_1], y])


def _t_logpdf_std(z: FloatArray, nu: float) -> FloatArray:
    """Log density of the unit-variance Student t."""
    c = special.gammaln(0.5 * (nu + 1.0)) - special.gammaln(0.5 * nu) - 0.5 * math.log(math.pi * (nu - 2.0))
    return c - 0.5 * (nu + 1.0) * np.log1p(z * z / (nu - 2.0))


def _nll(u: FloatArray, x: FloatArray, scale: float, var: float, s2_1: float, dist: str) -> float:
    mu, om, a, g, b, nu = _unpack(u, scale, var)
    eps = x - mu
    s2 = variance_path(eps, om, a, g, b, s2_1)
    if not np.all(s2 > 0.0):
        return 1e10
    z = eps / np.sqrt(s2)
    if dist == "t":
        ll = _t_logpdf_std(z, nu) - 0.5 * np.log(s2)
    else:
        ll = -0.5 * (math.log(2.0 * math.pi) + np.log(s2) + z * z)
    val = -float(ll.sum())
    return val if np.isfinite(val) else 1e10


def _certified(fun, u: FloatArray, f0: float, step: float = 1e-4) -> bool:  # noqa: ANN001
    """Local-minimum certificate (as Spec 04 Rev 3): no coordinate step of ``±step`` improves ``f``."""
    tol = 1e-9 * max(abs(f0), 1.0)
    eye = np.eye(u.shape[0]) * step
    vals = np.array([[fun(u + e), fun(u - e)] for e in eye])  # loop over ≤ 6 parameters (non-temporal)
    return bool(np.all(vals >= f0 - tol))


def fit_gjr_garch(log_returns: npt.ArrayLike, *, dist: str = "t", asset: str = "",
                  warm_start: GarchParams | None = None, warm_only: bool = False) -> GarchParams:
    """QMLE of GJR-GARCH(1,1) on daily log returns (§7.1).

    Starts: three fixed starts plus ``warm_start`` if given (deterministic); the best
    likelihood is kept. ``warm_only`` (monthly backtest refits, §8.2) runs the warm start
    alone and falls back to the fixed starts only if it does not reach a certified minimum. L-BFGS-B on the unconstrained parametrization; an abnormal
    termination is accepted only with the local-minimum certificate.

    Raises
    ------
    InsufficientDataError
        Fewer than ``GARCH_MIN_OBS`` finite observations, or a NaN inside the series (E8, E12).
    NumericalError
        No start reaches a certified minimum, or the series is constant.
    """
    x = np.asarray(log_returns, dtype=np.float64)
    if x.ndim != 1 or x.shape[0] < GARCH_MIN_OBS:
        raise InsufficientDataError(f"GARCH needs >= {GARCH_MIN_OBS} observations, got {x.shape[0]}")
    if not np.isfinite(x).all():
        raise InsufficientDataError("GARCH input has NaN (interior NaN after listing, E12)")
    var = float(x.var())
    if not var > 0.0:
        raise NumericalError("constant series: GARCH undefined")
    scale = math.sqrt(var)
    s2_1 = float(x[:GARCH_INIT_WINDOW].var())
    s2_1 = s2_1 if s2_1 > 0.0 else var
    m0 = float(x.mean())
    starts = [_pack(m0, 0.05, 0.10, 0.88, 1.0, 8.0, scale), _pack(m0, 0.10, 0.05, 0.80, 1.0, 6.0, scale),
              _pack(m0, 0.03, 0.03, 0.80, 1.0, 12.0, scale)]
    if warm_start is not None and warm_start.kind == "gjr":
        nu = warm_start.nu if warm_start.nu is not None else 30.0
        vr = max(warm_start.long_run_variance / var, 1e-6)
        starts.insert(0, _pack(warm_start.mu, max(warm_start.alpha, 1e-6), max(warm_start.gamma, 1e-6),
                               max(warm_start.beta, 1e-6), vr, min(max(nu, _NU_LO + 1e-3), _NU_HI - 1e-3), scale))

    def fun(u: FloatArray) -> float:
        return _nll(u, x, scale, var, s2_1, dist)

    best: tuple[float, FloatArray, bool] | None = None
    groups = [starts[:1], starts[1:]] if (warm_only and warm_start is not None) else [starts]
    for group in groups:  # warm start alone, then the fixed starts if needed (non-temporal)
        for u0 in group:  # ≤ 4 deterministic starts (non-temporal)
            res = optimize.minimize(fun, u0, method="L-BFGS-B", options={"maxiter": 500})
            ok = bool(res.success) or _certified(fun, res.x, float(res.fun))
            if ok and (best is None or res.fun < best[0]):
                best = (float(res.fun), res.x, bool(res.success))
        if best is not None:
            break
    if best is None:
        raise NumericalError(f"GJR-GARCH fit of {asset or 'series'} did not reach a certified minimum")
    mu, om, a, g, b, nu = _unpack(best[1], scale, var)
    return GarchParams(asset=asset, mu=mu, omega=om, alpha=a, gamma=g, beta=b, nu=nu if dist == "t" else None,
                       loglik=-best[0], n_obs=int(x.shape[0]), converged=best[2], sigma2_init=s2_1)


def ewma_params(log_returns: npt.ArrayLike, asset: str = "", half_life: float = DEFAULT_EWMA_HALF_LIFE
                ) -> GarchParams:
    """EWMA fallback (E8) as an IGARCH: ``ω = 0, α = 1 − λ, γ = 0, β = λ``, zero mean."""
    x = np.asarray(log_returns, dtype=np.float64)
    lam = 0.5 ** (1.0 / half_life)
    s2 = float(x[:GARCH_INIT_WINDOW].var()) if x.shape[0] > 1 else 0.0
    return GarchParams(asset=asset, mu=0.0, omega=0.0, alpha=1.0 - lam, gamma=0.0, beta=lam, nu=None,
                       n_obs=int(x.shape[0]), kind="ewma", sigma2_init=s2 if s2 > 0 else 1e-8)


def garch_filter(log_returns: npt.ArrayLike, params: GarchParams) -> tuple[FloatArray, FloatArray, float]:
    """``(σ²_1…σ²_T, z_1…z_T, σ²_{T+1|T})`` of ``log_returns`` under fixed ``params`` (PIT)."""
    x = np.asarray(log_returns, dtype=np.float64)
    if not np.isfinite(x).all():
        raise InsufficientDataError("GARCH filter input has NaN")
    s2_1 = params.sigma2_init if np.isfinite(params.sigma2_init) else float(x[:GARCH_INIT_WINDOW].var())
    eps = x - params.mu
    s2 = variance_path(eps, params.omega, params.alpha, params.gamma, params.beta, s2_1)
    nxt = forecast_variance(params, float(s2[-1]), float(eps[-1]))
    return s2, eps / np.sqrt(s2), nxt


def forecast_variance(params: GarchParams, sigma2_last: float, eps_last: float) -> float:
    """``σ²_{T+1|T} = ω + (α + γ·1{ε_T<0}) ε_T² + β σ²_T``."""
    return float(params.omega + (params.alpha + params.gamma * (eps_last < 0.0)) * eps_last ** 2
                 + params.beta * sigma2_last)


def simulate_variance(alpha: npt.ArrayLike, gamma: npt.ArrayLike, beta: npt.ArrayLike, omega: npt.ArrayLike,
                      z: npt.ArrayLike, sigma2_next: npt.ArrayLike) -> FloatArray:
    """Simulated variances ``σ²_1 … σ²_h`` along paths (§7.3), shape of ``z`` ``(M, h, N)``.

    ``σ²_1 = σ²_{t+1|t}``; ``σ²_{s+1} = ω + c_s σ²_s``, ``c_s = (α + γ1{z_s<0}) z_s² + β``.
    Closed form ``σ²_s = σ²_1 e^{L_s} + ω e^{L_s + A_s}``, ``L_s = Σ_{u<s} ln c_u``,
    ``A_s = ln Σ_{2≤u≤s} e^{−L_u}`` (``np.logaddexp.accumulate``: stable, no loop over time).
    Parameters are per asset ``(N,)``.
    """
    zz = np.asarray(z, dtype=np.float64)
    a, g, b, om = (np.asarray(v, dtype=np.float64) for v in (alpha, gamma, beta, omega))
    s1 = np.asarray(sigma2_next, dtype=np.float64)
    c = (a + g * (zz < 0.0)) * zz * zz + b
    lc = np.log(np.maximum(c, 1e-300))
    m, h, n = zz.shape
    lsum = np.concatenate([np.zeros((m, 1, n)), np.cumsum(lc[:, :-1, :], axis=1)], axis=1)  # L_1 = 0
    neg = -lsum
    neg[:, 0, :] = -np.inf  # the sum over u starts at u = 2
    acc = np.logaddexp.accumulate(neg, axis=1)
    with np.errstate(over="ignore", invalid="ignore"):
        part = np.where(np.isfinite(acc), np.exp(lsum + acc), 0.0)
    return s1 * np.exp(lsum) + om * part
