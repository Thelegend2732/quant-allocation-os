"""Hypothetical shocks by Gaussian conditioning and Mahalanobis reverse stress (Spec 09 §5). Pure.

Log returns over ``h`` sessions with ``Σ^{(h)} = h·Σ`` (daily ``Σ``) and mean ``m^{(h)} = h·m``:

``E[ℓ_U | ℓ_F] = m_U + Σ_UF Σ_FF⁻¹ (ℓ_F − m_F)``, ``Cov[ℓ_U | ℓ_F] = Σ_UU − Σ_UF Σ_FF⁻¹ Σ_FU``.

Reverse stress (Breuer et al. 2009): ``min (ℓ − m)ᵀΣ⁻¹(ℓ − m)`` s.t. ``wᵀℓ = −L*`` gives
``ℓ* = m − (L* + wᵀm) Σw / (wᵀΣw)`` and distance ``d* = (L* + wᵀm)/√(wᵀΣw)``.
"""

from __future__ import annotations

import warnings
from collections.abc import Sequence

import numpy as np
import numpy.typing as npt
from pydantic import BaseModel, ConfigDict, model_validator
from scipy import stats

from quant_os.core.constants import CONDITION_NUMBER_WARN, SHOCK_HORIZON
from quant_os.core.errors import NumericalError, NumericalWarning

FloatArray = npt.NDArray[np.float64]
Z90 = float(stats.norm.ppf(0.95))  # 5–95 % band


class Shock(BaseModel):
    """Cumulative simple returns imposed on a subset of assets over ``horizon`` sessions."""

    model_config = ConfigDict(frozen=True)
    key: str
    assets: tuple[str, ...]
    returns: tuple[float, ...]
    horizon: int = SHOCK_HORIZON
    story: str = ""

    @model_validator(mode="after")
    def _check(self) -> Shock:
        if len(self.assets) != len(self.returns) or not self.assets:
            raise ValueError(f"{self.key}: assets and returns must be non-empty and of equal length")
        if len(set(self.assets)) != len(self.assets):
            raise ValueError(f"{self.key}: duplicate shocked asset")
        if any(not np.isfinite(x) or x <= -1.0 for x in self.returns):
            raise ValueError(f"{self.key}: shocked returns must be finite and > -1 (E5)")
        if self.horizon < 1:
            raise ValueError("horizon must be >= 1")
        return self


SHOCKS: tuple[Shock, ...] = (
    Shock(key="equity_crash", assets=("SPY",), returns=(-0.20,), story="Equity bear month"),
    Shock(key="flight_to_quality", assets=("SPY", "TLT"), returns=(-0.20, 0.10),
          story="2008/2020-type sell-off with a working bond hedge"),
    Shock(key="stagflation", assets=("SPY", "TLT"), returns=(-0.15, -0.12),
          story="2022-type, bonds fail as a hedge"),
    Shock(key="rates_up", assets=("IEF", "TLT"), returns=(-0.06, -0.15), story="≈ +100 bp parallel"),
    Shock(key="credit_spread", assets=("HYG", "LQD"), returns=(-0.10, -0.06), story="Credit spread widening"),
    Shock(key="em_crisis", assets=("EEM", "EMB"), returns=(-0.25, -0.10), story="EM sell-off"),
    Shock(key="commodity_crash", assets=("DBC",), returns=(-0.25,), story="Commodity collapse"),
    Shock(key="gold_spike", assets=("GLD",), returns=(0.15,), story="Safe-haven bid"),
)


class ShockResult(BaseModel):
    """Propagated shock for one portfolio and one covariance source."""

    model_config = ConfigDict(frozen=True, arbitrary_types_allowed=True)
    shock: str
    label: str
    cov_source: str
    asset_returns: np.ndarray  # (N,) simple, shocked assets exactly x_F
    pnl: float
    pnl_band: np.ndarray  # (2,) 5 % / 95 %
    contributions: np.ndarray  # (N,)
    cond_ff: float


class ReverseStress(BaseModel):
    """Most plausible joint move producing a given loss."""

    model_config = ConfigDict(frozen=True, arbitrary_types_allowed=True)
    label: str
    cov_source: str
    loss: float
    horizon: int
    distance: float
    p_chi2_1: float
    p_chi2_n: float
    log_moves: np.ndarray  # (N,) ℓ*
    asset_returns: np.ndarray  # (N,) exp(ℓ*) − 1
    contributions: np.ndarray  # (N,)
    realized_loss: float  # −wᵀ(exp(ℓ*) − 1)


def _check_cov(w: FloatArray, cov: FloatArray) -> None:
    n = w.shape[0]
    if cov.shape != (n, n) or not np.isfinite(cov).all():
        raise ValueError("cov must be a finite (N, N) matrix matching w")


def conditional_moments(cov: npt.ArrayLike, f_idx: Sequence[int], x_f: npt.ArrayLike, mean: npt.ArrayLike | None
                        = None) -> tuple[FloatArray, FloatArray, float]:
    """``(E[x_U | x_F], Cov[x_U | x_F], cond(Σ_FF))`` of a Gaussian vector; ``U`` = complement of ``F``.

    ``Σ_FF`` is solved directly unless ``cond > CONDITION_NUMBER_WARN`` (then pseudo-inverse and
    a ``NumericalWarning``, E4).
    """
    c = np.asarray(cov, dtype=np.float64)
    n = c.shape[0]
    f = np.asarray(f_idx, dtype=np.int64)
    u = np.setdiff1d(np.arange(n), f)
    m = np.zeros(n) if mean is None else np.asarray(mean, dtype=np.float64)
    sff = c[np.ix_(f, f)]
    suf = c[np.ix_(u, f)]
    cond = float(np.linalg.cond(sff)) if np.all(np.diag(sff) > 0) else float("inf")
    if not np.isfinite(cond) or cond > CONDITION_NUMBER_WARN:
        warnings.warn(f"Σ_FF ill-conditioned (cond={cond:.3g}); pseudo-inverse used", NumericalWarning,
                      stacklevel=2)
        beta = suf @ np.linalg.pinv(sff)
    else:
        beta = np.linalg.solve(sff, suf.T).T
    mu_u = m[u] + beta @ (np.asarray(x_f, dtype=np.float64) - m[f])
    cov_u = c[np.ix_(u, u)] - beta @ suf.T
    return mu_u, 0.5 * (cov_u + cov_u.T), cond


def apply_shock(w: npt.ArrayLike, assets: Sequence[str], shock: Shock, cov: npt.ArrayLike, *,
                mean: npt.ArrayLike | None = None, cov_source: str = "", label: str = "") -> ShockResult:
    """Propagate ``shock`` to the other assets and value portfolio ``w`` (§5.2).

    ``cov`` and ``mean`` are **daily**; both are scaled by ``shock.horizon``. The P&L band is
    the 5–95 % interval of the delta-method Gaussian approximation of ``wᵀ(exp(ℓ) − 1)``.

    Raises
    ------
    ValueError
        A shocked asset not in ``assets`` (E3), or shapes disagree.
    """
    ww = np.asarray(w, dtype=np.float64)
    c = np.asarray(cov, dtype=np.float64)
    _check_cov(ww, c)
    names = list(assets)
    missing = [a for a in shock.assets if a not in names]
    if missing:
        raise ValueError(f"{shock.key}: shocked assets not in the universe: {missing}")
    f = np.array([names.index(a) for a in shock.assets])
    u = np.setdiff1d(np.arange(len(names)), f)
    h = float(shock.horizon)
    m = None if mean is None else h * np.asarray(mean, dtype=np.float64)
    lf = np.log1p(np.asarray(shock.returns, dtype=np.float64))
    mu_u, cov_u, cond = conditional_moments(h * c, f, lf, m)
    r = np.empty(len(names))
    r[f] = np.asarray(shock.returns)
    r[u] = np.expm1(mu_u)
    pnl = float(ww @ r)
    g = ww[u] * np.exp(mu_u)
    sd = float(np.sqrt(max(g @ cov_u @ g, 0.0)))
    return ShockResult(shock=shock.key, label=label, cov_source=cov_source, asset_returns=r, pnl=pnl,
                       pnl_band=np.array([pnl - Z90 * sd, pnl + Z90 * sd]), contributions=ww * r, cond_ff=cond)


def reverse_stress(w: npt.ArrayLike, cov: npt.ArrayLike, loss: float, *, mean: npt.ArrayLike | None = None,
                   horizon: int = SHOCK_HORIZON, cov_source: str = "", label: str = "") -> ReverseStress:
    """Smallest-Mahalanobis joint log move with ``wᵀℓ = −L*`` (§5.3); ``cov`` / ``mean`` daily.

    Raises
    ------
    NumericalError
        ``wᵀΣw ≤ 0`` (E6).
    """
    ww = np.asarray(w, dtype=np.float64)
    c = horizon * np.asarray(cov, dtype=np.float64)
    _check_cov(ww, c)
    if loss <= 0.0:
        raise ValueError("loss threshold must be > 0")
    m = np.zeros(ww.shape[0]) if mean is None else horizon * np.asarray(mean, dtype=np.float64)
    sw = c @ ww
    s2 = float(ww @ sw)
    if not s2 > 0.0:
        raise NumericalError("reverse stress needs wᵀΣw > 0 (E6)")
    k = loss + float(ww @ m)
    lstar = m - (k / s2) * sw
    d = k / np.sqrt(s2)
    ar = np.expm1(lstar)
    return ReverseStress(label=label, cov_source=cov_source, loss=float(loss), horizon=horizon, distance=float(d),
                         p_chi2_1=float(stats.chi2.sf(d * d, 1)), p_chi2_n=float(stats.chi2.sf(d * d, ww.shape[0])),
                         log_moves=lstar, asset_returns=ar, contributions=ww * ar, realized_loss=float(-(ww @ ar)))
