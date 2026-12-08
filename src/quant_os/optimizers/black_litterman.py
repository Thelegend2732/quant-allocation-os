"""Black-Litterman return model (Spec 07 §4–§7).

Prior ``Π = δΣw_eq`` (reverse optimization), views ``(P, Q, Ω)`` from
``quant_os.optimizers.views`` and the posterior in update ("Kalman") form::

    A    = PτΣPᵀ + Ω
    λ    = A⁻¹(Q − PΠ)
    μ_BL = Π + τΣPᵀλ
    M    = τΣ − (PτΣ)ᵀA⁻¹(PτΣ)
    Σ_BL = Σ + M

All quantities are daily and in excess of the risk-free rate. The posterior is jointly
homogeneous of degree 1 in ``(Σ, Π, Q, Ω)`` (Spec 07 §6.4). Pure functions only.
"""

from __future__ import annotations

import datetime as dt
import math
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Annotated, Any, Literal

import numpy as np
import numpy.typing as npt
import scipy.linalg as sla
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator
from scipy import stats

from quant_os.core.constants import (
    DEFAULT_BL_TAU,
    DEFAULT_RISK_AVERSION,
    DEFAULT_SCENARIO_WINDOW,
    DEFAULT_TARGET_SHARPE,
    PSD_REL_TOL,
    TRADING_DAYS,
)
from quant_os.core.errors import ConfigurationError, InsufficientDataError, OptimizationError
from quant_os.data.registry import REFERENCE_WEIGHTS
from quant_os.optimizers.baselines import inverse_vol
from quant_os.optimizers.risk_budgeting import risk_budgeting_newton
from quant_os.optimizers.return_model import BLPosterior, ReturnModel, _as_float
from quant_os.optimizers.views import (
    Inactive,
    PickSet,
    SignalViewSpec,
    ViewCandidate,
    ViewSpec,
    build_pick_matrix,
)
from quant_os.risk.covariance import Covariance

FloatArray = npt.NDArray[np.float64]
EquilibriumSource = Literal["reference", "equal", "inverse_vol", "erc"]


# --------------------------------------------------------------------------------- specs


class PriorSpec(BaseModel):
    """Equilibrium weights and risk aversion (Spec 07 §4.1, §5)."""

    model_config = ConfigDict(frozen=True)
    weights: EquilibriumSource = "reference"
    reference_weights: dict[str, float] | None = None
    delta: float | Literal["target_sharpe"] = DEFAULT_RISK_AVERSION
    target_sharpe: float = DEFAULT_TARGET_SHARPE

    @field_validator("delta")
    @classmethod
    def _d(cls, v: float | str) -> float | str:
        if isinstance(v, str):
            return v
        if not (v > 0.0 and math.isfinite(v)):
            raise ValueError("delta must be finite and > 0")
        return v

    @field_validator("target_sharpe")
    @classmethod
    def _s(cls, v: float) -> float:
        if not (v > 0.0 and math.isfinite(v)):
            raise ValueError("target_sharpe must be finite and > 0")
        return v

    @field_validator("reference_weights")
    @classmethod
    def _w(cls, v: dict[str, float] | None) -> dict[str, float] | None:
        if v is None:
            return v
        if any(not (x >= 0.0 and math.isfinite(x)) for x in v.values()) or sum(v.values()) <= 0:
            raise ValueError("reference weights must be finite, >= 0 and not all zero")
        return v

    def label(self) -> str:
        d = "target_sharpe" if self.delta == "target_sharpe" else f"delta={self.delta:g}"
        return f"{self.weights},{d}"


class HistoricalMeanSpec(BaseModel):
    model_config = ConfigDict(frozen=True)
    kind: Literal["historical"] = "historical"
    window: int = DEFAULT_SCENARIO_WINDOW

    def label(self) -> str:
        return f"historical[{self.window}]"


class EquilibriumSpec(BaseModel):
    model_config = ConfigDict(frozen=True)
    kind: Literal["equilibrium"] = "equilibrium"
    prior: PriorSpec = PriorSpec()
    tau: float | Literal["1/T"] = DEFAULT_BL_TAU

    def label(self) -> str:
        return f"equilibrium[{self.prior.label()}]"


class BlackLittermanSpec(BaseModel):
    model_config = ConfigDict(frozen=True)
    kind: Literal["black_litterman"] = "black_litterman"
    prior: PriorSpec = PriorSpec()
    tau: float | Literal["1/T"] = DEFAULT_BL_TAU
    views: tuple[ViewSpec | SignalViewSpec, ...] = ()
    views_file: Path | None = None
    default_uncertainty: Literal["he_litterman", "idzorek"] = "he_litterman"
    on_ineligible: Literal["renormalize", "drop"] = "renormalize"

    @field_validator("tau")
    @classmethod
    def _t(cls, v: float | str) -> float | str:
        if isinstance(v, str):
            return v
        if not (v > 0.0 and math.isfinite(v)):
            raise ValueError("tau must be finite and > 0")
        return v

    def label(self) -> str:
        t = self.tau if isinstance(self.tau, str) else f"{self.tau:g}"
        return f"bl[{self.prior.label()},tau={t},{self.default_uncertainty}]"


ReturnModelSpec = Annotated[HistoricalMeanSpec | EquilibriumSpec | BlackLittermanSpec,
                            Field(discriminator="kind")]


# ------------------------------------------------------------------------------- prior


def _check_cov(cov: Covariance) -> FloatArray:
    if cov.is_singular:
        raise OptimizationError("singular covariance (detoned) is for clustering only (Spec 07 E9)")
    s = np.asarray(cov.matrix, dtype=np.float64)
    if not np.isfinite(s).all():
        raise ValueError("covariance contains non-finite values")
    return s


def equilibrium_weights(prior: PriorSpec, cov: Covariance) -> FloatArray:
    """``w_eq`` on ``cov.assets`` (Spec 07 §5.2), renormalized over the eligible set."""
    s = _check_cov(cov)
    assets = cov.assets
    n = len(assets)
    if prior.weights == "equal":
        return np.full(n, 1.0 / n)
    if prior.weights == "inverse_vol":
        return inverse_vol(s)
    if prior.weights == "erc":
        if n == 1:
            return np.ones(1)
        return risk_budgeting_newton(s, np.full(n, 1.0 / n)).weights
    ref = REFERENCE_WEIGHTS if prior.reference_weights is None else prior.reference_weights
    ref = {k.upper(): v for k, v in ref.items()}
    w = np.array([ref.get(a, 0.0) for a in assets], dtype=np.float64)
    if w.sum() <= 0.0:
        raise InsufficientDataError("equilibrium weights have no eligible support (Spec 07 E5)")
    return w / w.sum()


def implied_returns(cov: npt.ArrayLike, w_eq: npt.ArrayLike, delta: float) -> FloatArray:
    """``Π = δΣw_eq`` (daily excess)."""
    return float(delta) * (np.asarray(cov, dtype=np.float64) @ np.asarray(w_eq, dtype=np.float64))


def risk_aversion(prior: PriorSpec, cov: npt.ArrayLike, w_eq: npt.ArrayLike) -> float:
    """``δ`` fixed, or ``SR*/σ_eq,ann`` (Spec 07 §5.3)."""
    if prior.delta != "target_sharpe":
        return float(prior.delta)
    w = np.asarray(w_eq, dtype=np.float64)
    var = float(w @ np.asarray(cov, dtype=np.float64) @ w)
    if not var > 0.0:
        raise OptimizationError("equilibrium portfolio has zero variance; δ undefined")
    return prior.target_sharpe / math.sqrt(TRADING_DAYS * var)


def resolve_tau(tau: float | str, cov: Covariance) -> float:
    if tau == "1/T":
        return 1.0 / float(cov.n_obs)
    return float(tau)


def idzorek_omega(p: npt.ArrayLike, cov: npt.ArrayLike, tau: float, confidence: float) -> float:
    """``ω = (1/C − 1)·pτΣpᵀ`` (Idzorek 2005; closed form, Walters 2014). ``C ∈ (0, 1]``."""
    if not 0.0 < confidence <= 1.0:
        raise ValueError("confidence must be in (0, 1]; C = 0 removes the view")
    pv = np.asarray(p, dtype=np.float64)
    return (1.0 / confidence - 1.0) * tau * float(pv @ np.asarray(cov, dtype=np.float64) @ pv)


# --------------------------------------------------------------------------- posterior


def _rank(a: FloatArray) -> int:
    if a.size == 0:
        return 0
    _, r, _ = sla.qr(a.T, pivoting=True, mode="economic")
    d = np.abs(np.diag(r))
    return int((d > 1e-10 * max(float(np.max(np.abs(a))), 1e-300)).sum())


def _sym_psd(x: FloatArray, what: str) -> FloatArray:
    x = (x + x.T) / 2.0
    lam = np.linalg.eigvalsh(x)
    top = max(float(lam.max()), 0.0)
    if lam.min() < -PSD_REL_TOL * max(top, 1e-300) - 1e-300:
        raise OptimizationError(f"{what} is not PSD (min eigenvalue {lam.min():.3e})")
    return x


def black_litterman(
    cov: npt.ArrayLike,
    w_eq: npt.ArrayLike,
    delta: float,
    tau: float,
    pick: PickSet,
    *,
    assets: Sequence[str] | None = None,
    as_of: dt.date | None = None,
    w_eq_source: str = "custom",
    pi: npt.ArrayLike | None = None,
) -> BLPosterior:
    """Posterior of Spec 07 §7.1 (update form). ``pi`` overrides ``δΣw_eq`` (tests only).

    Raises
    ------
    ConfigurationError
        Certain views (``ω = 0``) with linearly dependent pick rows (§7.2).
    OptimizationError
        ``A`` not positive definite (degenerate views) or a non-PSD posterior.
    """
    s = _as_float(cov, "cov")
    n = s.shape[0]
    el = tuple(assets) if assets is not None else pick.assets
    if len(el) != n or s.shape != (n, n):
        raise ValueError("cov must be (N, N) and aligned with assets")
    if not (tau > 0.0 and math.isfinite(tau)):
        raise ValueError("tau must be finite and > 0")
    if not (delta > 0.0 and math.isfinite(delta)):
        raise ValueError("delta must be finite and > 0")
    weq = _as_float(w_eq, "w_eq")
    pi_v = implied_returns(s, weq, delta) if pi is None else _as_float(pi, "pi")
    p, q, om = pick.p, pick.q, pick.omega
    k = p.shape[0]
    if p.shape != (k, n) or q.shape != (k,) or om.shape != (k,):
        raise ValueError("P must be (K, N), Q and Ω (K,)")
    for name, arr in (("P", p), ("Q", q), ("Ω", om)):
        if not np.isfinite(arr).all():
            raise ValueError(f"{name} contains non-finite values")
    if (om < 0).any():
        raise ValueError("Ω must be >= 0")
    ts = tau * s
    if k == 0:
        m = ts.copy()
        lam = np.zeros(0)
        contrib = np.zeros((0, n))
        mu = pi_v.copy()
        chi2, pval = 0.0, 1.0
    else:
        certain = om <= 0.0
        if certain.sum() > 0 and _rank(p[certain]) < int(certain.sum()):
            raise ConfigurationError("certain views are linearly dependent (Spec 07 §7.2)")
        v = p @ ts  # (K, N)
        a = v @ p.T + np.diag(om)
        a = (a + a.T) / 2.0
        resid = q - p @ pi_v
        try:
            lam = sla.solve(a, resid, assume_a="pos")
            ainv_v = sla.solve(a, v, assume_a="pos")
        except (np.linalg.LinAlgError, sla.LinAlgError) as exc:
            raise OptimizationError(f"view matrix PτΣPᵀ + Ω is not positive definite ({exc})") from exc
        contrib = (ts @ p.T * lam).T  # row k = τΣ p_kᵀ λ_k
        mu = pi_v + contrib.sum(axis=0)
        m = ts - v.T @ ainv_v
        # Spec 07 §5.7 + Rev 1 R9: χ² is homogeneous of degree 1 in the horizon, so it is
        # evaluated on annualized inputs (Q, Π, Σ, Ω × 252) ⇒ 252 × the daily quadratic form.
        chi2 = TRADING_DAYS * float(resid @ lam)
        pval = float(stats.chi2.sf(chi2, df=k))
    m = _sym_psd(m, "posterior covariance of the mean M")
    s_bl = _sym_psd(s + m, "posterior covariance Σ_BL")
    tilt = (tau / delta) * (p.T @ lam) if k else np.zeros(n)
    return BLPosterior(
        as_of=as_of, assets=el, w_eq=weq, w_eq_source=w_eq_source, delta=float(delta),
        tau=float(tau), pi=pi_v, mu_bl=mu, sigma=s, m=m, sigma_bl=s_bl, p=p.copy(), q=q.copy(),
        omega=om.copy(), views=pick.records, dropped=dict(pick.dropped), contributions=contrib,
        lambda_=np.asarray(lam, dtype=np.float64), chi2=chi2, chi2_pvalue=pval,
        tilt_weights_unconstrained=tilt)


# ------------------------------------------------------------------------- return model


def build_return_model(
    spec: HistoricalMeanSpec | EquilibriumSpec | BlackLittermanSpec,
    cov: Covariance,
    rf_daily: float,
    *,
    candidates: Sequence[ViewCandidate | Inactive] = (),
    historical_mu_excess: npt.ArrayLike | None = None,
    asset_classes: Mapping[str, str] | None = None,  # noqa: ARG001 - reserved for signals
    as_of: dt.date | None = None,
) -> ReturnModel:
    """Pure assembly of a ``ReturnModel`` from PIT inputs gathered by the API (Spec 07 §3)."""
    s = _check_cov(cov)
    if isinstance(spec, HistoricalMeanSpec):
        if historical_mu_excess is None:
            raise ValueError("historical return model needs historical_mu_excess")
        mu = _as_float(historical_mu_excess, "historical_mu_excess")
        return ReturnModel(as_of=as_of, kind="historical", assets=cov.assets, mu_excess=mu,
                           rf_daily=rf_daily, cov_prior=s, label=spec.label())
    w_eq = equilibrium_weights(spec.prior, cov)
    delta = risk_aversion(spec.prior, s, w_eq)
    tau = resolve_tau(spec.tau, cov)
    if isinstance(spec, EquilibriumSpec):
        cands: Sequence[ViewCandidate | Inactive] = ()
        default_unc: Literal["he_litterman", "idzorek"] = "he_litterman"
        on_inel: Literal["renormalize", "drop"] = "renormalize"
    else:
        cands, default_unc, on_inel = candidates, spec.default_uncertainty, spec.on_ineligible
    pick = build_pick_matrix(cands, cov.assets, w_eq, s, tau, default_uncertainty=default_unc,
                             on_ineligible=on_inel)
    bl = black_litterman(s, w_eq, delta, tau, pick, assets=cov.assets, as_of=as_of,
                         w_eq_source=spec.prior.weights)
    kind: Literal["equilibrium", "black_litterman"] = (
        "equilibrium" if isinstance(spec, EquilibriumSpec) else "black_litterman")
    label = spec.label() if kind == "equilibrium" else f"{spec.label()[:-1]},K={bl.k}]"
    return ReturnModel(as_of=as_of, kind=kind, assets=cov.assets, mu_excess=bl.mu_bl,
                       rf_daily=rf_daily, cov_prior=s, cov_posterior=bl.sigma_bl, delta=delta,
                       bl=bl, label=label)


def summary(bl: BLPosterior) -> dict[str, Any]:
    """Compact, JSON-friendly summary (annualized) for reports."""
    return {
        "assets": list(bl.assets), "pi_ann": bl.pi_ann.tolist(), "mu_bl_ann": bl.mu_bl_ann.tolist(),
        "se_ann": bl.se_ann.tolist(), "w_eq": bl.w_eq.tolist(), "delta": bl.delta, "tau": bl.tau,
        "views": [r.name for r in bl.views], "dropped": dict(bl.dropped), "chi2": bl.chi2,
        "chi2_pvalue": bl.chi2_pvalue,
    }
