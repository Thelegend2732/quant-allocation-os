"""Configuration and immutable containers of the regime layer (Spec 08 §6.7, §7.5, §11)."""

from __future__ import annotations

import datetime as dt
from typing import Any, Literal

import numpy as np
import polars as pl
from pydantic import BaseModel, ConfigDict, Field, model_validator

from quant_os.core.constants import (
    DEFAULT_SEED,
    HMM_MAX_ITER,
    HMM_MIN_TRAIN,
    HMM_N_INIT,
    HMM_N_STATES,
    HMM_TOL,
    HMM_TRANS_PSEUDOCOUNT,
    HMM_VAR_FLOOR,
    REGIME_MIN_OBS,
    REGIME_PRIOR_OBS,
)

_FROZEN = ConfigDict(frozen=True)
_FROZEN_ARR = ConfigDict(frozen=True, arbitrary_types_allowed=True)
MacroModeL = Literal["realtime", "vintage"]


def _freeze(*arrays: np.ndarray | None) -> None:
    for a in arrays:
        if a is not None:
            a.flags.writeable = False


# ------------------------------------------------------------------------- configuration


class FeatureSetSpec(BaseModel):
    """Which PIT features feed the HMM (Spec 08 §5, Q4–Q5)."""

    model_config = _FROZEN
    name: Literal["macro_market_v1", "macro_market_v1+spy"] = "macro_market_v1"
    mode: MacroModeL = "realtime"

    def label(self) -> str:
        return f"{self.name},{self.mode}"


class HMMSpec(BaseModel):
    """Gaussian HMM estimation settings (Spec 08 §6, Q6–Q7)."""

    model_config = _FROZEN
    n_states: int = Field(default=HMM_N_STATES, ge=1, le=6)
    covariance_type: Literal["diag", "full"] = "diag"
    window: Literal["expanding"] | int = "expanding"
    min_train: int = Field(default=HMM_MIN_TRAIN, ge=2)
    refit: Literal["monthly", "annual"] = "monthly"
    n_init: int = Field(default=HMM_N_INIT, ge=1)
    max_iter: int = Field(default=HMM_MAX_ITER, ge=1)
    tol: float = Field(default=HMM_TOL, gt=0.0)
    var_floor: float = Field(default=HMM_VAR_FLOOR, gt=0.0)
    trans_pseudocount: float = Field(default=HMM_TRANS_PSEUDOCOUNT, ge=0.0)
    seed: int = DEFAULT_SEED

    @model_validator(mode="after")
    def _w(self) -> HMMSpec:
        if isinstance(self.window, int) and self.window < self.min_train:
            raise ValueError("a rolling HMM window must be >= min_train")
        return self

    def label(self) -> str:
        return f"hmm{self.n_states},{self.covariance_type}"


class RegimeMomentsSpec(BaseModel):
    """Regime-conditional moments (Spec 08 §7, Q10)."""

    model_config = _FROZEN
    window: Literal["expanding"] | int = "expanding"
    prior_obs: float = Field(default=REGIME_PRIOR_OBS, ge=0.0)
    min_obs: int = Field(default=REGIME_MIN_OBS, ge=2)


class RegimeSpec(BaseModel):
    """Everything that defines the regime layer (Spec 08 §11)."""

    model_config = _FROZEN
    features: FeatureSetSpec = FeatureSetSpec()
    hmm: HMMSpec = HMMSpec()
    moments: RegimeMomentsSpec = RegimeMomentsSpec()
    horizon: int = Field(default=1, ge=1)

    def label(self) -> str:
        nu = f"{self.moments.prior_obs:g}"
        return f"regime[{self.hmm.label()},{self.features.mode},nu0={nu}]"


# ---------------------------------------------------------------------------- containers


class FeatureMatrix(BaseModel):
    """Monthly PIT feature matrix (Spec 08 §5.6); NaN = unknown / stale / undefined."""

    model_config = _FROZEN_ARR
    dates: np.ndarray  # (n,) datetime64[D] regime dates τ_j
    columns: tuple[str, ...]
    values: np.ndarray  # (n, d)
    is_lag_assumed: np.ndarray  # (n, d) bool
    age_sessions: np.ndarray  # (n, d) int64, -1 unknown
    mode: MacroModeL
    as_of: dt.date
    partial_last: bool = False
    spec_label: str = ""

    @model_validator(mode="after")
    def _check(self) -> FeatureMatrix:
        n, d = self.dates.shape[0], len(self.columns)
        if self.dates.dtype != np.dtype("datetime64[D]") or self.dates.ndim != 1:
            raise ValueError("dates must be 1-D datetime64[D]")
        if np.any(np.diff(self.dates.astype(np.int64)) <= 0):
            raise ValueError("dates must be strictly increasing")
        for name, arr, dt_ in (("values", self.values, np.float64), ("is_lag_assumed", self.is_lag_assumed, bool),
                               ("age_sessions", self.age_sessions, np.int64)):  # three attributes
            if arr.shape != (n, d) or arr.dtype != np.dtype(dt_):
                raise ValueError(f"{name} must be {(n, d)} {np.dtype(dt_)}")
        if np.isinf(self.values).any():
            raise ValueError("features must not contain inf")
        _freeze(self.dates, self.values, self.is_lag_assumed, self.age_sessions)
        return self

    @property
    def n(self) -> int:
        return int(self.dates.shape[0])

    def prefix(self, n: int, *, as_of: dt.date | None = None) -> FeatureMatrix:
        """First ``n`` rows (used for PIT histories in realtime mode, Spec 08 F6)."""
        return FeatureMatrix(
            dates=self.dates[:n].copy(), columns=self.columns, values=self.values[:n].copy(),
            is_lag_assumed=self.is_lag_assumed[:n].copy(), age_sessions=self.age_sessions[:n].copy(),
            mode=self.mode, as_of=as_of or self.dates[n - 1].astype(dt.date),
            partial_last=False if n < self.n else self.partial_last, spec_label=self.spec_label)

    def missing_share(self) -> dict[str, float]:
        return dict(zip(self.columns, np.isnan(self.values).mean(axis=0).tolist(), strict=True))

    def lag_assumed_share(self, start: dt.date | None = None) -> dict[str, float]:
        sel = np.ones(self.n, bool) if start is None else self.dates >= np.datetime64(start, "D")
        flag = self.is_lag_assumed[sel] & np.isfinite(self.values[sel])
        obs = np.isfinite(self.values[sel]).sum(axis=0)
        share = np.where(obs > 0, flag.sum(axis=0) / np.maximum(obs, 1), np.nan)
        return dict(zip(self.columns, share.tolist(), strict=True))

    def frame(self) -> pl.DataFrame:
        n, d = self.values.shape
        return pl.DataFrame({
            "date": np.repeat(self.dates, d), "feature": np.tile(np.array(self.columns), n),
            "value": self.values.ravel(), "is_lag_assumed": self.is_lag_assumed.ravel(),
            "age_sessions": self.age_sessions.ravel(),
        }).with_columns(pl.col("value").fill_nan(None))


class HMMParams(BaseModel):
    """Fitted Gaussian HMM on standardized features (Spec 08 §6.7)."""

    model_config = _FROZEN_ARR
    features: tuple[str, ...]  # features actually used (constant ones dropped, E3)
    means: np.ndarray  # (K, d) standardized
    covars: np.ndarray  # (K, d) diag or (K, d, d) full, standardized
    transmat: np.ndarray  # (K, K)
    startprob: np.ndarray  # (K,)
    center: np.ndarray  # (d,)
    scale: np.ndarray  # (d,)
    covariance_type: Literal["diag", "full"]
    loglik: float
    n_iter: int
    converged: bool
    n_obs: int
    bic: float
    aic: float
    stress_scores: np.ndarray  # (K,) ascending after canonicalization
    seed: int
    start_index: int  # -1 = warm start won

    @model_validator(mode="after")
    def _check(self) -> HMMParams:
        k, d = self.means.shape
        if self.transmat.shape != (k, k) or self.startprob.shape != (k,):
            raise ValueError("transmat must be (K, K) and startprob (K,)")
        if not np.allclose(self.transmat.sum(axis=1), 1.0, atol=1e-10):
            raise ValueError("transmat rows must sum to 1")
        exp = (k, d) if self.covariance_type == "diag" else (k, d, d)
        if self.covars.shape != exp or self.center.shape != (d,) or self.scale.shape != (d,):
            raise ValueError("inconsistent parameter shapes")
        _freeze(self.means, self.covars, self.transmat, self.startprob, self.center, self.scale,
                self.stress_scores)
        return self

    @property
    def n_states(self) -> int:
        return int(self.means.shape[0])

    def means_original(self) -> np.ndarray:
        return self.means * self.scale + self.center

    def stationary(self) -> np.ndarray:
        k = self.n_states
        a = np.vstack([self.transmat.T - np.eye(k), np.ones((1, k))])
        b = np.zeros(k + 1)
        b[-1] = 1.0
        pi = np.linalg.lstsq(a, b, rcond=None)[0]
        pi = np.clip(pi, 0.0, None)
        return pi / pi.sum()

    def expected_durations(self) -> np.ndarray:
        stay = np.diag(self.transmat)
        return np.where(stay < 1.0, 1.0 / np.maximum(1.0 - stay, 1e-300), np.inf)


class RegimeState(BaseModel):
    """The regime layer's output at decision date ``as_of`` (Spec 08 §6.6–6.7).

    ``filtered`` / ``predicted`` are the only regime signals that may feed a decision;
    ``filtered_path`` (in-sample filtered under ``params``) is used only as moment
    weights at ``as_of``. Smoothed probabilities are never stored here (Q13).
    """

    model_config = _FROZEN_ARR
    as_of: dt.date
    params: HMMParams
    features: FeatureMatrix
    filtered: np.ndarray  # (K,) p_{t|t}
    predicted: np.ndarray  # (K,) q_{t+h|t}
    horizon: int
    filtered_path: np.ndarray  # (n, K), rows aligned with features.dates
    loglik_path: np.ndarray  # (n,)
    observed_mask_t: np.ndarray  # (d_all,) bool, over features.columns
    label_flip: bool = False
    refit: bool = True
    label: str = ""

    @model_validator(mode="after")
    def _check(self) -> RegimeState:
        k = self.params.n_states
        if self.filtered.shape != (k,) or self.predicted.shape != (k,):
            raise ValueError("filtered / predicted must have K entries")
        if self.filtered_path.shape != (self.features.n, k):
            raise ValueError("filtered_path must be (n, K)")
        _freeze(self.filtered, self.predicted, self.filtered_path, self.loglik_path, self.observed_mask_t)
        return self

    @property
    def n_states(self) -> int:
        return self.params.n_states


class RegimeHistory(BaseModel):
    """PIT regime path: row ``j`` uses only data known at ``dates[j]`` (Spec 08 §6.6)."""

    model_config = _FROZEN_ARR
    dates: np.ndarray  # (J,)
    filtered: np.ndarray  # (J, K)
    predicted: np.ndarray  # (J, K)
    loglik: np.ndarray  # (J,)
    label_flips: np.ndarray  # (J,) bool
    n_iter: np.ndarray  # (J,) int
    converged: np.ndarray  # (J,) bool
    refit: np.ndarray  # (J,) bool
    states: tuple[BaseModel, ...] = ()  # RegimeState per date (kept for moments / reports)

    @model_validator(mode="after")
    def _check(self) -> RegimeHistory:
        j = self.dates.shape[0]
        if self.filtered.shape[0] != j or self.predicted.shape != self.filtered.shape:
            raise ValueError("inconsistent history shapes")
        _freeze(self.dates, self.filtered, self.predicted, self.loglik, self.label_flips, self.n_iter,
                self.converged, self.refit)
        return self

    def frame(self) -> pl.DataFrame:
        j, k = self.filtered.shape
        return pl.DataFrame({
            "date": np.repeat(self.dates, k), "state": np.tile(np.arange(k), j),
            "filtered": self.filtered.ravel(), "predicted": self.predicted.ravel(),
            "loglik": np.repeat(self.loglik, k), "label_flip": np.repeat(self.label_flips, k),
            "n_iter": np.repeat(self.n_iter, k), "converged": np.repeat(self.converged, k),
            "refit": np.repeat(self.refit, k),
        })


class RegimeMoments(BaseModel):
    """Regime-conditional daily moments and their predictive mixture (Spec 08 §7.5)."""

    model_config = _FROZEN_ARR
    as_of: dt.date
    assets: tuple[str, ...]
    window_start: dt.date
    window_end: dt.date
    n_obs: int
    n_k: np.ndarray  # (K,)
    n_eff: np.ndarray  # (K,)
    mu: np.ndarray  # (K, N) simple
    mu_excess: np.ndarray  # (K, N)
    cov: np.ndarray  # (K, N, N)
    mu_uncond: np.ndarray  # (N,)
    mu_excess_uncond: np.ndarray  # (N,)
    cov_uncond: np.ndarray  # (N, N)
    q: np.ndarray  # (K,) mixture weights
    mu_mix: np.ndarray
    mu_excess_mix: np.ndarray
    cov_mix: np.ndarray
    prior_obs: float
    label: str = ""

    @model_validator(mode="after")
    def _check(self) -> RegimeMoments:
        k, n = self.mu.shape
        if self.cov.shape != (k, n, n) or self.cov_mix.shape != (n, n) or self.q.shape != (k,):
            raise ValueError("inconsistent moment shapes")
        if len(self.assets) != n:
            raise ValueError("assets must match the moment dimension")
        _freeze(self.n_k, self.n_eff, self.mu, self.mu_excess, self.cov, self.mu_uncond,
                self.mu_excess_uncond, self.cov_uncond, self.q, self.mu_mix, self.mu_excess_mix, self.cov_mix)
        return self

    def corr(self, k: int | None = None) -> np.ndarray:
        c = self.cov_mix if k is None else self.cov[k]
        s = np.sqrt(np.diag(c))
        return c / np.outer(s, s)


class RegimeContext(BaseModel):
    """Regime information attached to ``OptimizationInputs`` (Spec 06 Rev 3 R1)."""

    model_config = _FROZEN_ARR
    state: RegimeState
    moments: RegimeMoments
    cov_mode: Literal["mixture", "none"] = "mixture"
    label: str = ""

    def summary(self) -> dict[str, Any]:
        return {"filtered": self.state.filtered.tolist(), "predicted": self.state.predicted.tolist(),
                "n_eff": self.moments.n_eff.tolist()}
