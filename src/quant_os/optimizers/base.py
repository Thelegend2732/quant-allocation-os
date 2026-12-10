"""Common optimizer contract (Spec 06 §4): inputs, optimizer specs and results.

Every allocator is a pure function of ``OptimizationInputs`` and returns an
``AllocationResult`` whose shared fields match ``HRPResult`` (Spec 02 §5.2).
"""

from __future__ import annotations

import datetime as dt
from collections.abc import Mapping
from typing import Annotated, Any, Literal

import numpy as np
import numpy.typing as npt
import polars as pl
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from quant_os.core.constants import DEFAULT_CVAR_ALPHA, WEIGHT_SUM_TOL
from quant_os.optimizers.return_model import ReturnModel
from quant_os.risk.covariance import Covariance, LinkageInput

FloatArray = npt.NDArray[np.float64]
LinkageMethod = Literal["single", "complete", "average", "ward"]
RiskMeasure = Literal["variance", "es"]


def _freeze(*arrays: np.ndarray | None) -> None:
    for a in arrays:
        if a is not None:
            a.flags.writeable = False


def _as_float(a: Any, name: str) -> np.ndarray:
    arr = np.array(a, dtype=np.float64)
    if not np.isfinite(arr).all():
        raise ValueError(f"{name} contains non-finite values")
    return arr


# --------------------------------------------------------------------------- inputs


class ScenarioSet(BaseModel):
    """``M × N_s`` scenarios of **simple** daily returns (Spec 06 §4.2)."""

    model_config = ConfigDict(frozen=True, arbitrary_types_allowed=True)

    values: np.ndarray
    assets: tuple[str, ...]
    kind: Literal["historical", "copula", "regime_mc"] = "historical"  # regime_mc: Spec 06 Rev 4
    n_obs: int = 0
    seed: int | None = None
    end: dt.date | None = None

    @model_validator(mode="after")
    def _check(self) -> ScenarioSet:
        v = _as_float(self.values, "scenarios")
        if v.ndim != 2 or v.shape[1] != len(self.assets) or v.shape[0] < 2:
            raise ValueError("scenario values must be (M >= 2, len(assets))")
        if len(set(self.assets)) != len(self.assets):
            raise ValueError("duplicate scenario assets")
        if (v <= -1.0).any():
            raise ValueError("simple returns must be > -1")
        object.__setattr__(self, "values", v)
        if not self.n_obs:
            object.__setattr__(self, "n_obs", v.shape[0])
        _freeze(v)
        return self


class OptimizationInputs(BaseModel):
    """Everything an allocator may consume at decision date ``as_of`` (Spec 06 §4.1)."""

    model_config = ConfigDict(frozen=True, arbitrary_types_allowed=True)

    as_of: dt.date | None = None
    universe: tuple[str, ...]
    cov: Covariance
    clustering_corr: np.ndarray | None = None
    scenarios: ScenarioSet | None = None
    mu: np.ndarray | None = None
    asset_classes: dict[str, str] = {}
    w_prev: np.ndarray | None = None
    excluded: dict[str, str] = {}
    returns: ReturnModel | None = None  # Spec 06 Rev 2 R1 (Spec 07)
    regime: Any | None = None  # Spec 06 Rev 3 R1: quant_os.regimes.RegimeContext

    @model_validator(mode="after")
    def _check(self) -> OptimizationInputs:
        uni = self.universe
        if len(set(uni)) != len(uni):
            raise ValueError("duplicate assets in universe")
        if not set(self.cov.assets) <= set(uni):
            raise ValueError("universe must contain every covariance asset")
        n_c = len(self.cov.assets)
        if self.clustering_corr is not None:
            cc = _as_float(self.clustering_corr, "clustering_corr")
            if cc.shape != (n_c, n_c):
                raise ValueError(f"clustering_corr must be ({n_c}, {n_c})")
            object.__setattr__(self, "clustering_corr", cc)
        if self.mu is not None:
            mu = _as_float(self.mu, "mu")
            if mu.shape != (n_c,):
                raise ValueError(f"mu must have shape ({n_c},), indexed like cov.assets")
            object.__setattr__(self, "mu", mu)
        if self.scenarios is not None and not set(self.scenarios.assets) <= set(uni):
            raise ValueError("universe must contain every scenario asset")
        if self.w_prev is not None:
            wp = _as_float(self.w_prev, "w_prev")
            if wp.shape != (len(uni),):
                raise ValueError("w_prev must have one entry per universe asset")
            if (wp < -WEIGHT_SUM_TOL).any() or abs(wp.sum() - 1.0) > 1e-6:
                raise ValueError("w_prev must be long-only and sum to 1")
            object.__setattr__(self, "w_prev", wp)
        if not np.isfinite(self.cov.matrix).all():
            raise ValueError("covariance contains non-finite values")
        if self.returns is not None:  # Spec 06 Rev 2 R1
            rm = self.returns
            if rm.assets != self.cov.assets:
                raise ValueError("returns.assets must equal cov.assets")
            if not np.array_equal(rm.cov_prior, self.cov.matrix):
                raise ValueError("returns.cov_prior must equal cov.matrix")
            if self.mu is None or not np.array_equal(self.mu, rm.mu_excess + rm.rf_daily):
                raise ValueError("inputs.mu must equal returns.mu_excess + returns.rf_daily")
        if self.regime is not None:  # Spec 06 Rev 3 R1
            from quant_os.regimes.models import RegimeContext

            if not isinstance(self.regime, RegimeContext):
                raise ValueError("regime must be a RegimeContext")
            if self.regime.cov_mode == "mixture":
                if self.regime.moments.assets != self.cov.assets:
                    raise ValueError("regime.moments.assets must equal cov.assets")
                if not np.array_equal(self.regime.moments.cov_mix, self.cov.matrix):
                    raise ValueError("cov.matrix must equal the regime mixture covariance")
        _freeze(self.clustering_corr, self.mu, self.w_prev)
        return self


# ---------------------------------------------------------------------------- specs


class _Spec(BaseModel):
    model_config = ConfigDict(frozen=True)

    def label(self) -> str:  # pragma: no cover - overridden
        raise NotImplementedError

    @property
    def needs_scenarios(self) -> bool:
        return False

    @property
    def needs_returns(self) -> bool:
        return False


class EqualWeightSpec(_Spec):
    kind: Literal["equal_weight"] = "equal_weight"

    def label(self) -> str:
        return "equal_weight"


class InverseVolSpec(_Spec):
    kind: Literal["inverse_vol"] = "inverse_vol"

    def label(self) -> str:
        return "inverse_vol"


class GMVSpec(_Spec):
    kind: Literal["gmv"] = "gmv"

    def label(self) -> str:
        return "gmv"


class HRPSpec(_Spec):
    kind: Literal["hrp"] = "hrp"
    linkage_method: LinkageMethod = "single"
    linkage_input: LinkageInput = "distance_of_distances"

    def label(self) -> str:
        return f"hrp[{self.linkage_method},{self.linkage_input}]"


class HERCSpec(_Spec):
    kind: Literal["herc"] = "herc"
    risk_measure: RiskMeasure = "variance"
    alpha: float = DEFAULT_CVAR_ALPHA
    linkage_method: LinkageMethod = "ward"
    linkage_input: LinkageInput = "distance_of_distances"
    n_clusters: int | None = None

    @field_validator("n_clusters")
    @classmethod
    def _k(cls, v: int | None) -> int | None:
        if v is not None and v < 1:
            raise ValueError("n_clusters must be >= 1")
        return v

    @property
    def needs_scenarios(self) -> bool:
        return self.risk_measure == "es"

    def label(self) -> str:
        return f"herc[{self.risk_measure},{self.linkage_method}]"


class RiskBudgetSpec(_Spec):
    kind: Literal["risk_budgeting"] = "risk_budgeting"
    risk_measure: RiskMeasure = "variance"
    alpha: float = DEFAULT_CVAR_ALPHA
    budgets: dict[str, float] | None = None

    @field_validator("budgets")
    @classmethod
    def _b(cls, v: dict[str, float] | None) -> dict[str, float] | None:
        if v is not None and any(not (x > 0.0 and np.isfinite(x)) for x in v.values()):
            raise ValueError("risk budgets must be finite and > 0")
        return v

    @property
    def needs_scenarios(self) -> bool:
        return self.risk_measure == "es"

    def label(self) -> str:
        return f"risk_budgeting[{self.risk_measure},{'erc' if self.budgets is None else 'custom'}]"


class NCOSpec(_Spec):
    kind: Literal["nco"] = "nco"
    inner: Literal["gmv", "erc"] = "gmv"
    outer: Literal["gmv", "erc"] = "gmv"
    linkage_method: LinkageMethod = "ward"
    linkage_input: LinkageInput = "distance_of_distances"
    n_clusters: int | None = None

    @field_validator("n_clusters")
    @classmethod
    def _k(cls, v: int | None) -> int | None:
        if v is not None and v < 1:
            raise ValueError("n_clusters must be >= 1")
        return v

    def label(self) -> str:
        return f"nco[{self.inner},{self.outer}]"


class CVaRSpec(_Spec):
    kind: Literal["cvar"] = "cvar"
    alpha: float = DEFAULT_CVAR_ALPHA
    min_return: float | None = None  # annualized arithmetic; requires inputs.mu
    turnover_penalty: float = 0.0

    @field_validator("alpha")
    @classmethod
    def _a(cls, v: float) -> float:
        if not 0.0 < v < 1.0:
            raise ValueError("alpha must be in (0, 1)")
        return v

    @field_validator("turnover_penalty")
    @classmethod
    def _k(cls, v: float) -> float:
        if v < 0.0 or not np.isfinite(v):
            raise ValueError("turnover_penalty must be finite and >= 0")
        return v

    @property
    def needs_scenarios(self) -> bool:
        return True

    def label(self) -> str:
        tag = "min" if self.min_return is None else f"mean,{self.min_return:g}"
        return f"cvar[{tag},{self.alpha:g}]"


class MeanVarianceSpec(_Spec):
    """Mean-variance (Spec 07 §4.4): utility, target-return min-variance, max-Sharpe."""

    kind: Literal["mean_variance"] = "mean_variance"
    objective: Literal["utility", "min_variance", "max_sharpe"] = "utility"
    risk_aversion: float | None = None  # γ; None ⇒ δ of the return model
    target_return: float | None = None  # annualized arithmetic; min_variance only
    target_basis: Literal["excess", "total"] = "excess"
    cov_source: Literal["prior", "posterior"] = "posterior"
    turnover_penalty: float = 0.0

    @field_validator("risk_aversion")
    @classmethod
    def _g(cls, v: float | None) -> float | None:
        if v is not None and not (v > 0.0 and np.isfinite(v)):
            raise ValueError("risk_aversion must be finite and > 0")
        return v

    @field_validator("turnover_penalty")
    @classmethod
    def _k(cls, v: float) -> float:
        if v < 0.0 or not np.isfinite(v):
            raise ValueError("turnover_penalty must be finite and >= 0")
        return v

    @model_validator(mode="after")
    def _check(self) -> MeanVarianceSpec:
        if (self.objective == "min_variance") != (self.target_return is not None):
            raise ValueError("target_return is required iff objective == 'min_variance'")
        if self.target_return is not None and not np.isfinite(self.target_return):
            raise ValueError("target_return must be finite")
        if self.objective == "max_sharpe" and self.turnover_penalty > 0.0:
            raise ValueError("turnover_penalty is not supported for max_sharpe (Spec 07 §8.3)")
        return self

    @property
    def needs_returns(self) -> bool:
        return True

    def label(self) -> str:
        cov = "Sigma_BL" if self.cov_source == "posterior" else "Sigma"
        if self.objective == "utility":
            g = "delta" if self.risk_aversion is None else f"{self.risk_aversion:g}"
            return f"mean_variance[utility,gamma={g},{cov}]"
        if self.objective == "min_variance":
            tag = "ex" if self.target_basis == "excess" else "tot"
            return f"mean_variance[min_variance,target={self.target_return:.4g}{tag},{cov}]"
        return f"mean_variance[max_sharpe,{cov}]"


OptimizerSpec = Annotated[
    EqualWeightSpec | InverseVolSpec | GMVSpec | HRPSpec | HERCSpec | RiskBudgetSpec
    | NCOSpec | CVaRSpec | MeanVarianceSpec,
    Field(discriminator="kind"),
]


# --------------------------------------------------------------------------- results


class ExAnteRisk(BaseModel):
    """Ex-ante diagnostics of a weight vector (Spec 06 §4.4)."""

    model_config = ConfigDict(frozen=True)

    vol_daily: float
    vol_ann: float
    es_95: float | None
    es_99: float | None
    effective_n: float
    effective_bets: float
    max_weight: float


class ExpectedReturnReport(BaseModel):
    """Ex-ante return view of a weight vector (Spec 06 Rev 2 R2, Spec 07)."""

    model_config = ConfigDict(frozen=True, arbitrary_types_allowed=True)

    return_model: str
    mu_excess_ann: np.ndarray  # (N,) full universe, NaN for ineligible
    portfolio_excess_ann: float
    portfolio_total_ann: float
    vol_ann: float
    sharpe_ex_ante: float | None

    @model_validator(mode="after")
    def _check(self) -> ExpectedReturnReport:
        _freeze(self.mu_excess_ann)
        return self


class ConstraintStatus(BaseModel):
    model_config = ConfigDict(frozen=True)

    name: str
    value: float
    lower: float
    upper: float
    slack: float
    binding: bool


class ConstraintReport(BaseModel):
    model_config = ConfigDict(frozen=True)

    preset: str
    items: tuple[ConstraintStatus, ...] = ()
    dropped: tuple[str, ...] = ()
    projection_distance: float = 0.0
    turnover_cap_relaxed: bool = False
    turnover_cap: float | None = None  # effective one-way cap τ (after relaxation)

    def binding_names(self) -> tuple[str, ...]:
        return tuple(c.name for c in self.items if c.binding)


class SolverReport(BaseModel):
    model_config = ConfigDict(frozen=True)

    solver: str
    status: str
    objective: float | None = None
    iterations: int | None = None
    solve_time_s: float | None = None
    tolerances: dict[str, float] = {}


class AllocationResult(BaseModel):
    """Output of ``allocate`` (Spec 06 §4.4); shared fields named as in ``HRPResult``."""

    model_config = ConfigDict(frozen=True, arbitrary_types_allowed=True)

    as_of: dt.date | None
    method: str
    assets: tuple[str, ...]
    weights: np.ndarray
    eligible: tuple[str, ...]
    excluded: dict[str, str]
    covariance: np.ndarray
    risk_contributions: np.ndarray
    es_contributions: np.ndarray | None
    ex_ante: ExAnteRisk
    es99_contributions: np.ndarray | None = None
    turnover: float | None
    constraints: ConstraintReport
    solver: SolverReport | None
    params: dict[str, Any]
    extras: dict[str, Any] = {}
    expected: ExpectedReturnReport | None = None  # Spec 06 Rev 2 R2

    @model_validator(mode="after")
    def _check(self) -> AllocationResult:
        w = self.weights
        if w.shape != (len(self.assets),) or w.dtype != np.float64:
            raise ValueError("weights must be float64 with one entry per asset")
        if not np.isfinite(w).all() or (w < -WEIGHT_SUM_TOL).any() or abs(w.sum() - 1.0) > WEIGHT_SUM_TOL:
            raise ValueError("weights must be finite, >= 0 and sum to 1")
        _freeze(self.weights, self.covariance, self.risk_contributions, self.es_contributions,
                self.es99_contributions)
        for v in self.extras.values():
            if isinstance(v, np.ndarray):
                v.flags.writeable = False
        return self

    def weight_map(self) -> dict[str, float]:
        return dict(zip(self.assets, self.weights.tolist(), strict=True))


class AllocationHistory(BaseModel):
    """Decisions on rebalance dates (Spec 06 §4.4); names match ``HRPHistory``."""

    model_config = ConfigDict(frozen=True, arbitrary_types_allowed=True)

    dates: np.ndarray
    assets: tuple[str, ...]
    weights: np.ndarray
    results: tuple[AllocationResult, ...]
    turnover: np.ndarray
    method: str = ""
    preset: str = ""

    @model_validator(mode="after")
    def _check(self) -> AllocationHistory:
        k = self.dates.shape[0]
        if self.weights.shape != (k, len(self.assets)) or self.turnover.shape != (k,):
            raise ValueError("weights must be (K, N) and turnover (K,)")
        if len(self.results) != k:
            raise ValueError("one result per date")
        _freeze(self.dates, self.weights, self.turnover)
        return self

    def to_frame(self) -> pl.DataFrame:
        """Wide frame ``date | asset...`` of decision weights (as ``HRPHistory``)."""
        data: dict[str, Any] = {"date": self.dates.astype("datetime64[D]")}
        data.update({a: self.weights[:, j] for j, a in enumerate(self.assets)})
        return pl.DataFrame(data).with_columns(pl.col("date").cast(pl.Date))

    def frame(self) -> pl.DataFrame:
        """Long frame ``date | method | preset | asset | weight | rc_var | ces_share | turnover``."""
        rows: list[dict[str, Any]] = []
        for d, r, to in zip(self.dates.astype("datetime64[D]").tolist(), self.results,
                            self.turnover.tolist(), strict=True):
            ces = r.es_contributions
            ces99 = r.es99_contributions
            binding = ";".join(r.constraints.binding_names())
            for j, a in enumerate(self.assets):
                rows.append({
                    "date": d, "method": self.method or r.method, "preset": self.preset,
                    "asset": a, "weight": float(r.weights[j]),
                    "rc_var": float(r.risk_contributions[j]),
                    "ces_share": None if ces is None else float(ces[j]),
                    "ces99_share": None if ces99 is None else float(ces99[j]),
                    "turnover": None if np.isnan(to) else float(to), "binding": binding,
                })
        return pl.DataFrame(rows, infer_schema_length=None)

    def summary_frame(self) -> pl.DataFrame:
        """One row per date: ex-ante risk, concentration, turnover, flags."""
        rows: list[dict[str, Any]] = []
        for d, r, to in zip(self.dates.astype("datetime64[D]").tolist(), self.results,
                            self.turnover.tolist(), strict=True):
            e = r.ex_ante
            rows.append({
                "date": d, "method": self.method or r.method, "preset": self.preset,
                "n_eligible": len(r.eligible), "vol_ann": e.vol_ann, "es_95": e.es_95,
                "es_99": e.es_99, "effective_n": e.effective_n, "effective_bets": e.effective_bets,
                "max_weight": e.max_weight, "turnover": None if np.isnan(to) else to,
                "turnover_cap_relaxed": r.constraints.turnover_cap_relaxed,
                "projection_distance": r.constraints.projection_distance,
                "rb_deviation": r.extras.get("rb_deviation"),
                "binding": ";".join(r.constraints.binding_names()),
            })
            if r.expected is not None:  # Spec 06 Rev 2 R2 (Spec 07)
                rows[-1].update(exp_excess_ann=r.expected.portfolio_excess_ann,
                                exp_vol_ann=r.expected.vol_ann,
                                sharpe_ex_ante=r.expected.sharpe_ex_ante)
        return pl.DataFrame(rows, infer_schema_length=None)


def budgets_vector(budgets: Mapping[str, float] | None, eligible: tuple[str, ...]) -> FloatArray:
    """Risk budgets over ``eligible`` (canonical order), renormalized (Spec 06 §7.2)."""
    n = len(eligible)
    if budgets is None:
        return np.full(n, 1.0 / n)
    missing = [a for a in eligible if a not in budgets]
    if missing:
        raise ValueError(f"risk budgets missing for eligible assets: {missing}")
    b = np.array([budgets[a] for a in eligible], dtype=np.float64)
    return b / b.sum()
