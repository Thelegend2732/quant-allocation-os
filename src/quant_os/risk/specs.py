"""Covariance estimator configuration and diagnostics (Spec 04 §9.1, §9.3).

Kept free of any estimator code so that ``quant_os.risk.covariance.Covariance`` can
carry a ``CovarianceSpec`` without circular imports.
"""

from __future__ import annotations

from typing import Annotated, Literal

import numpy as np
from pydantic import BaseModel, ConfigDict, Field, model_validator

from quant_os.core.constants import DEFAULT_EWMA_HALF_LIFE

LWTarget = Literal["identity", "diagonal", "constant_correlation"]
OASTarget = Literal["identity", "diagonal"]
DenoiseMethod = Literal["constant_residual", "targeted_shrinkage"]
MPFit = Literal["kde", "laloux"]

_FROZEN = ConfigDict(frozen=True, extra="forbid")


class SampleSpec(BaseModel):
    """Unbiased sample covariance (Spec 02 §3.2)."""

    model_config = _FROZEN
    kind: Literal["sample"] = "sample"

    def label(self) -> str:
        return "sample"


class LedoitWolfSpec(BaseModel):
    """Ledoit-Wolf shrinkage (Spec 04 §5.1); default target constant correlation (Q3)."""

    model_config = _FROZEN
    kind: Literal["ledoit_wolf"] = "ledoit_wolf"
    target: LWTarget = "constant_correlation"

    def label(self) -> str:
        return f"ledoit_wolf[{self.target}]"


class OASSpec(BaseModel):
    """Oracle Approximating Shrinkage, scikit-learn formula (Spec 04 §5.2, Q5)."""

    model_config = _FROZEN
    kind: Literal["oas"] = "oas"
    target: OASTarget = "diagonal"

    def label(self) -> str:
        return f"oas[{self.target}]"


class EWMASpec(BaseModel):
    """Exponentially weighted covariance, assume-centered (Spec 04 §5.3, Q2)."""

    model_config = _FROZEN
    kind: Literal["ewma"] = "ewma"
    half_life: float = Field(default=DEFAULT_EWMA_HALF_LIFE, gt=0.0)

    def label(self) -> str:
        return f"ewma[h={self.half_life:g}]"


class DenoiseSpec(BaseModel):
    """Marčenko-Pastur denoising of the base correlation (Spec 04 §6.2–6.3)."""

    model_config = _FROZEN
    method: DenoiseMethod = "constant_residual"
    mp_fit: MPFit = "kde"
    alpha: float = Field(default=0.0, ge=0.0, le=1.0)

    def label(self) -> str:
        extra = f",alpha={self.alpha:g}" if self.method == "targeted_shrinkage" else ""
        return f"denoise[{self.method},{self.mp_fit}{extra}]"


class DetoneSpec(BaseModel):
    """Removal of the top ``n_markets`` eigen-modes (Spec 04 §6.4)."""

    model_config = _FROZEN
    n_markets: int = Field(default=1, ge=1)

    def label(self) -> str:
        return f"detone[{self.n_markets}]"


BaseSpec = Annotated[
    SampleSpec | LedoitWolfSpec | OASSpec | EWMASpec, Field(discriminator="kind")
]


class CovarianceSpec(BaseModel):
    """Full estimator: base → optional denoise → optional detone (Spec 04 §3)."""

    model_config = _FROZEN
    base: BaseSpec = SampleSpec()
    denoise: DenoiseSpec | None = None
    detone: DetoneSpec | None = None

    def label(self) -> str:
        """Stable, human-readable identifier, e.g. ``ledoit_wolf[constant_correlation]+denoise[...]``."""
        parts = [self.base.label()]
        if self.denoise is not None:
            parts.append(self.denoise.label())
        if self.detone is not None:
            parts.append(self.detone.label())
        return "+".join(parts)


class EstimatorDiagnostics(BaseModel):
    """What an estimator did on one window (Spec 04 §9.3).

    Eigenvalues are those of the **correlation** matrix, in descending order.
    """

    model_config = ConfigDict(frozen=True, arbitrary_types_allowed=True)

    n_obs: int
    n_eff: float
    q: float
    shrinkage: float | None = None
    target: str | None = None
    mp_sigma2: float | None = None
    lambda_minus: float | None = None
    lambda_plus: float | None = None
    n_factors: int | None = None
    rmt_skipped: str | None = None
    detone_skipped: str | None = None  # Spec 04 Rev 2
    eigenvalues_base: np.ndarray
    eigenvalues_final: np.ndarray
    condition_base: float
    condition_final: float
    effective_rank: float
    solver_status: str | None = None
    mp_certified: bool | None = None  # Spec 04 Rev 3: KDE fit accepted at a certified ABNORMAL stop

    @model_validator(mode="after")
    def _freeze(self) -> EstimatorDiagnostics:
        self.eigenvalues_base.flags.writeable = False
        self.eigenvalues_final.flags.writeable = False
        return self
