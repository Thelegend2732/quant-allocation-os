"""Value-at-Risk, Expected Shortfall and Euler contributions (Spec 05 §8).

Loss convention: ``ℓ = −R_p`` with ``R_p = R w`` on **simple** returns (Spec 00 §3),
1-session horizon (Spec 05 Q10), VaR and ES reported as positive daily decimals.
Copula scenarios are simulated in log returns and converted per asset with
``exp(r) − 1`` before weighting (Spec 05 §3).
"""

from __future__ import annotations

import math
import warnings
from collections.abc import Mapping
from typing import Literal

import numpy as np
import numpy.typing as npt
from pydantic import BaseModel, ConfigDict, model_validator
from scipy import special, stats

from quant_os.core.constants import (
    COPULA_SIM_PATHS,
    DEFAULT_SEED,
    ES_LEVELS,
    WEIGHT_SUM_TOL,
)
from quant_os.core.errors import NumericalWarning
from quant_os.core.returns import log_to_simple
from quant_os.risk.copulas import CopulaFit, CopulaSpec, fit_copula
from quant_os.risk.covariance import EstimationWindow
from quant_os.risk.dependence import pseudo_observations, require_log_window
from quant_os.risk.margins import MarginModel, MarginSpec, fit_margins, simulate_returns

FloatArray = npt.NDArray[np.float64]
MC_BATCHES = 20  # batch means for the Monte Carlo standard error (Spec 05 §8.4)
Method = Literal["historical", "gaussian", "copula"]


class VaREs(BaseModel):
    """One VaR / ES estimate (Spec 05 §9.3)."""

    model_config = ConfigDict(frozen=True)

    alpha: float
    var: float
    es: float
    method: str
    n_scenarios: int
    mc_se: float | None = None


def _check_alpha(alpha: float) -> None:
    if not 0.0 < alpha < 1.0:
        raise ValueError(f"alpha must be in (0, 1), got {alpha}")


def _tail_weights(losses: FloatArray, alpha: float) -> tuple[np.ndarray, np.ndarray, float]:
    """Rows of the ES tail and their weights (Acerbi & Tasche 2002), sorted by loss desc.

    ``m = (1−α)T``; the ``⌊m⌋`` largest losses get weight ``1/m`` and the next one
    ``(m − ⌊m⌋)/m``. Uses ``np.argpartition`` (no full sort, no loop).
    """
    t = losses.shape[0]
    m = round((1.0 - alpha) * t, 9)  # rounding absorbs float noise, e.g. 0.01·100
    fm = int(math.floor(m))
    if fm >= t:  # pragma: no cover - needs α ≤ 0
        raise ValueError("alpha too small for the sample")
    take = fm + 1
    idx = np.argpartition(-losses, take - 1)[:take]
    idx = idx[np.argsort(-losses[idx], kind="stable")]
    w = np.full(take, 1.0 / m)
    w[-1] = (m - fm) / m
    return idx, w, m


def historical_var_es(x: npt.ArrayLike, alpha: float, *,
                      kind: Literal["returns", "losses"] = "returns",
                      method: str = "historical") -> VaREs:
    """Historical VaR / ES with the fractional boundary term (Spec 05 §8.2).

    ``VaR = ℓ_(⌊m⌋+1)``; ``ES = (1/m)[Σ_{i≤⌊m⌋} ℓ_(i) + (m − ⌊m⌋) ℓ_(⌊m⌋+1)]``,
    ``m = (1−α)T``, losses sorted descending. Coherent for every ``T``.
    """
    _check_alpha(alpha)
    a = np.asarray(x, dtype=np.float64)
    if a.ndim != 1 or a.size == 0 or not np.isfinite(a).all():
        raise ValueError("x must be a non-empty finite 1-D array")
    losses = -a if kind == "returns" else a
    idx, w, _ = _tail_weights(losses, alpha)
    tail = losses[idx]
    return VaREs(alpha=alpha, var=float(tail[-1]), es=float(w @ tail), method=method,
                 n_scenarios=int(a.size))


def gaussian_var_es(mu: float, sigma: float, alpha: float) -> VaREs:
    """``VaR = −μ + σΦ⁻¹(α)``, ``ES = −μ + σφ(Φ⁻¹(α))/(1−α)`` (Spec 05 §8.3)."""
    _check_alpha(alpha)
    if sigma < 0.0 or not np.isfinite(sigma):
        raise ValueError(f"sigma must be finite and >= 0, got {sigma}")
    z = special.ndtri(alpha)
    return VaREs(alpha=alpha, var=float(-mu + sigma * z),
                 es=float(-mu + sigma * stats.norm.pdf(z) / (1.0 - alpha)),
                 method="gaussian", n_scenarios=0)


def component_es(scenarios_simple: npt.ArrayLike, w: npt.ArrayLike, alpha: float) -> FloatArray:
    """Euler contributions ``CES_i = w_i E[−R_i | ℓ ≥ VaR]`` summing exactly to ES (Tasche 1999)."""
    _check_alpha(alpha)
    s = np.asarray(scenarios_simple, dtype=np.float64)
    ww = np.asarray(w, dtype=np.float64)
    if s.ndim != 2 or s.shape[1] != ww.shape[0]:
        raise ValueError("scenarios must be (M, N) with N = len(w)")
    losses = -(s @ ww)
    idx, tw, _ = _tail_weights(losses, alpha)
    return -(tw @ s[idx]) * ww


def _simulated_simple(fit: CopulaFit, margins: MarginModel, n_paths: int,
                      seed: int | np.random.Generator) -> FloatArray:
    return log_to_simple(simulate_returns(fit, margins, n_paths, seed=seed))


def _mc_se(losses: FloatArray, alpha: float) -> float:
    """Standard error of ES from ``MC_BATCHES`` batch means (loop over 20 batches)."""
    batches = np.array_split(losses, MC_BATCHES)
    es = np.array([historical_var_es(b, alpha, kind="losses").es for b in batches])
    return float(es.std(ddof=1) / np.sqrt(MC_BATCHES))


def simulated_var_es(fit: CopulaFit, margins: MarginModel, w: npt.ArrayLike, alpha: float, *,
                     n_paths: int = COPULA_SIM_PATHS,
                     seed: int | np.random.Generator = DEFAULT_SEED) -> VaREs:
    """Copula-simulated VaR / ES with Monte Carlo standard error (Spec 05 §8.4)."""
    ww = np.asarray(w, dtype=np.float64)
    losses = -(_simulated_simple(fit, margins, n_paths, seed) @ ww)
    res = historical_var_es(losses, alpha, kind="losses", method=f"copula_{fit.family}")
    return res.model_copy(update={"mc_se": _mc_se(losses, alpha)})


class TailRiskSpec(BaseModel):
    """Tail-risk configuration (Spec 05 §9.1)."""

    model_config = ConfigDict(frozen=True)

    alphas: tuple[float, ...] = ES_LEVELS
    methods: tuple[Method, ...] = ("historical", "gaussian", "copula")
    copula: CopulaSpec = CopulaSpec()
    margins: MarginSpec = MarginSpec()
    n_paths: int = COPULA_SIM_PATHS
    seed: int = DEFAULT_SEED

    @model_validator(mode="after")
    def _check(self) -> TailRiskSpec:
        for a in self.alphas:
            _check_alpha(a)
        if not self.methods:
            raise ValueError("at least one method is required")
        if self.n_paths < 2 * MC_BATCHES:
            raise ValueError(f"n_paths must be >= {2 * MC_BATCHES}")
        return self


class TailRiskReport(BaseModel):
    """VaR / ES of one portfolio on one window (Spec 05 §9.3)."""

    model_config = ConfigDict(frozen=True, arbitrary_types_allowed=True)

    weights: np.ndarray
    assets: tuple[str, ...]
    results: tuple[VaREs, ...]
    component_es: dict[tuple[str, float], np.ndarray]
    copula_fit: object | None = None
    margins: MarginModel | None = None
    end: object | None = None

    @model_validator(mode="after")
    def _check(self) -> TailRiskReport:
        self.weights.flags.writeable = False
        for v in self.component_es.values():
            v.flags.writeable = False
        return self

    def get(self, method: str, alpha: float) -> VaREs:
        for r in self.results:
            if r.method == method and abs(r.alpha - alpha) < 1e-12:
                return r
        raise KeyError((method, alpha))


def tail_risk_many(window_log: EstimationWindow, weights: Mapping[str, npt.ArrayLike],
                   spec: TailRiskSpec | None = None) -> dict[str, TailRiskReport]:
    """``tail_risk`` for several portfolios on one window, sharing one simulation.

    The copula and margins are fitted once and the same ``(M, N)`` scenarios are
    weighted by every portfolio (identical numbers to calling ``tail_risk`` per
    portfolio with the same seed). Loop over a handful of portfolios and α levels.
    """
    require_log_window(window_log)
    spec = TailRiskSpec() if spec is None else spec
    n = len(window_log.assets)
    ws: dict[str, FloatArray] = {}
    for name, w in weights.items():  # a handful of portfolios
        ww = np.asarray(w, dtype=np.float64)
        if ww.shape != (n,) or not np.isfinite(ww).all():
            raise ValueError(f"{name}: w must be finite with one weight per window asset")
        if abs(ww.sum() - 1.0) > WEIGHT_SUM_TOL:
            warnings.warn(f"{name}: weights sum to {ww.sum():.6f}, not 1", NumericalWarning,
                          stacklevel=2)
        ws[name] = ww
    simple = log_to_simple(window_log.values)
    fit = margins = scen = None
    cname = ""
    if "copula" in spec.methods:
        pobs = pseudo_observations(window_log)
        margins = fit_margins(window_log, spec.margins)
        if len(pobs.assets) >= 2:
            fit = fit_copula(pobs, spec.copula)
            scen = _simulated_simple(fit, margins, spec.n_paths, spec.seed)
            cname = f"copula_{fit.family}"
        else:  # single asset: the copula is trivial, simulate the margin alone
            u = np.random.default_rng(spec.seed).uniform(size=(spec.n_paths, 1))
            scen = log_to_simple(margins.ppf(np.clip(u, 1e-15, 1 - 1e-15)))
            cname = "copula_margin_only"
    cov = np.cov(simple, rowvar=False, ddof=1).reshape(n, n)
    mean = simple.mean(axis=0)
    out: dict[str, TailRiskReport] = {}
    for name, ww in ws.items():  # a handful of portfolios
        results: list[VaREs] = []
        comps: dict[tuple[str, float], np.ndarray] = {}
        if "historical" in spec.methods:
            rp = simple @ ww
            for a in spec.alphas:  # a handful of confidence levels
                results.append(historical_var_es(rp, a))
                comps[("historical", a)] = component_es(simple, ww, a)
        if "gaussian" in spec.methods:
            sigma = float(np.sqrt(max(float(ww @ cov @ ww), 0.0)))
            results.extend(gaussian_var_es(float(mean @ ww), sigma, a) for a in spec.alphas)
        if scen is not None:
            losses = -(scen @ ww)
            for a in spec.alphas:
                r = historical_var_es(losses, a, kind="losses", method=cname)
                results.append(r.model_copy(update={"mc_se": _mc_se(losses, a)}))
                comps[(cname, a)] = component_es(scen, ww, a)
        out[name] = TailRiskReport(weights=ww.copy(), assets=window_log.assets,
                                   results=tuple(results), component_es=comps, copula_fit=fit,
                                   margins=margins, end=window_log.end)
    return out


def tail_risk(window_log: EstimationWindow, w: npt.ArrayLike,
              spec: TailRiskSpec | None = None) -> TailRiskReport:
    """VaR / ES of the portfolio ``w`` by every requested method (Spec 05 §8, §9.2).

    Parameters
    ----------
    window_log : EstimationWindow
        Complete-case **log**-return window; ``w`` is indexed like ``window_log.assets``.
    w : array_like (N,)
        Portfolio weights (any finite vector; ``|Σw − 1| > 1e-8`` warns, Spec 05 E14).
    spec : TailRiskSpec

    Returns
    -------
    TailRiskReport
        One ``VaREs`` per method × α (copula method named ``copula_<family>``) and the
        Euler contributions of the historical and copula methods.
    """
    return tail_risk_many(window_log, {"portfolio": w}, spec)["portfolio"]
