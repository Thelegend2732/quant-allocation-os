"""Typed containers of the Spec 07 return model: ``BLPosterior`` and ``ReturnModel``.

A leaf module (no optimizer imports) so ``optimizers.base`` can reference
``ReturnModel`` in ``OptimizationInputs`` (Spec 06 Rev 2 R1) without a cycle.
"""

from __future__ import annotations

import datetime as dt
import math
from typing import Any, Literal

import numpy as np
import numpy.typing as npt
from pydantic import BaseModel, ConfigDict, model_validator

from quant_os.core.constants import TRADING_DAYS
from quant_os.optimizers.views import ViewRecord

FloatArray = npt.NDArray[np.float64]


def _freeze(*arrays: np.ndarray | None) -> None:
    for a in arrays:
        if a is not None:
            a.flags.writeable = False


def _as_float(a: Any, name: str) -> np.ndarray:
    arr = np.array(a, dtype=np.float64)
    if not np.isfinite(arr).all():
        raise ValueError(f"{name} contains non-finite values")
    return arr


class BLPosterior(BaseModel):
    """Full Black-Litterman state at ``as_of`` (Spec 07 §7.4); daily, excess units."""

    model_config = ConfigDict(frozen=True, arbitrary_types_allowed=True)
    as_of: dt.date | None
    assets: tuple[str, ...]
    w_eq: np.ndarray
    w_eq_source: str
    delta: float
    tau: float
    pi: np.ndarray
    mu_bl: np.ndarray
    sigma: np.ndarray
    m: np.ndarray
    sigma_bl: np.ndarray
    p: np.ndarray
    q: np.ndarray
    omega: np.ndarray
    views: tuple[ViewRecord, ...]
    dropped: dict[str, str]
    contributions: np.ndarray  # (K, N'): μ_BL − Π = Σ_k contributions[k]
    lambda_: np.ndarray  # (K,)
    chi2: float  # annualized-units χ² (Rev 1 R9), ~ χ²_K under the prior
    chi2_pvalue: float
    tilt_weights_unconstrained: np.ndarray

    @model_validator(mode="after")
    def _freeze_all(self) -> BLPosterior:
        _freeze(self.w_eq, self.pi, self.mu_bl, self.sigma, self.m, self.sigma_bl, self.p,
                self.q, self.omega, self.contributions, self.lambda_,
                self.tilt_weights_unconstrained)
        return self

    @property
    def k(self) -> int:
        return int(self.q.shape[0])

    @property
    def pi_ann(self) -> FloatArray:
        return self.pi * TRADING_DAYS

    @property
    def mu_bl_ann(self) -> FloatArray:
        return self.mu_bl * TRADING_DAYS

    @property
    def se_ann(self) -> FloatArray:
        """Annualized standard error of ``μ_BL``: ``√diag(M)·252``."""
        return np.sqrt(np.clip(np.diag(self.m), 0.0, None)) * TRADING_DAYS


class ReturnModel(BaseModel):
    """Expected returns handed to optimizers (Spec 07 §4.2)."""

    model_config = ConfigDict(frozen=True, arbitrary_types_allowed=True)
    as_of: dt.date | None
    kind: Literal["historical", "equilibrium", "black_litterman"]
    assets: tuple[str, ...]
    mu_excess: np.ndarray
    rf_daily: float
    cov_prior: np.ndarray
    cov_posterior: np.ndarray | None = None
    delta: float | None = None
    bl: BLPosterior | None = None
    label: str = ""

    @model_validator(mode="after")
    def _check(self) -> ReturnModel:
        n = len(self.assets)
        mu = _as_float(self.mu_excess, "mu_excess")
        cp_ = _as_float(self.cov_prior, "cov_prior")
        if mu.shape != (n,) or cp_.shape != (n, n):
            raise ValueError("mu_excess must be (N,) and cov_prior (N, N)")
        if not math.isfinite(self.rf_daily):
            raise ValueError("rf_daily must be finite")
        object.__setattr__(self, "mu_excess", mu)
        object.__setattr__(self, "cov_prior", cp_)
        if self.cov_posterior is not None:
            cq = _as_float(self.cov_posterior, "cov_posterior")
            if cq.shape != (n, n):
                raise ValueError("cov_posterior must be (N, N)")
            object.__setattr__(self, "cov_posterior", cq)
        _freeze(self.mu_excess, self.cov_prior, self.cov_posterior)
        return self

    @property
    def mu_total(self) -> FloatArray:
        return self.mu_excess + self.rf_daily

    def cov_for(self, source: Literal["prior", "posterior"]) -> FloatArray:
        if source == "posterior" and self.cov_posterior is not None:
            return self.cov_posterior
        return self.cov_prior


