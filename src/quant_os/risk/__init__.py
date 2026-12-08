"""Risk estimation: windows, covariance estimators, correlation, distances (Specs 02, 04)."""

from quant_os.risk.covariance import (
    Covariance,
    EstimationWindow,
    LinkageInput,
    corr_distance,
    cov_to_corr,
    degenerate_mask,
    distance_of_distances,
    estimation_window,
    sample_covariance,
)
from quant_os.risk.estimators import effective_rank, estimate_covariance
from quant_os.risk.ewma import EWMAResult, ewma_covariance, ewma_weights
from quant_os.risk.rmt import (
    DenoiseResult,
    MPFitResult,
    detone,
    fit_mp_sigma2,
    marchenko_pastur_bounds,
    marchenko_pastur_pdf,
    rmt_denoise,
)
from quant_os.risk.shrinkage import ShrinkageResult, ledoit_wolf, oas
from quant_os.risk.specs import (
    CovarianceSpec,
    DenoiseSpec,
    DetoneSpec,
    EstimatorDiagnostics,
    EWMASpec,
    LedoitWolfSpec,
    OASSpec,
    SampleSpec,
)

__all__ = [
    "Covariance",
    "CovarianceSpec",
    "DenoiseResult",
    "DenoiseSpec",
    "DetoneSpec",
    "EWMAResult",
    "EWMASpec",
    "EstimationWindow",
    "EstimatorDiagnostics",
    "LedoitWolfSpec",
    "LinkageInput",
    "MPFitResult",
    "OASSpec",
    "SampleSpec",
    "ShrinkageResult",
    "corr_distance",
    "cov_to_corr",
    "degenerate_mask",
    "detone",
    "distance_of_distances",
    "effective_rank",
    "estimate_covariance",
    "estimation_window",
    "ewma_covariance",
    "ewma_weights",
    "fit_mp_sigma2",
    "ledoit_wolf",
    "marchenko_pastur_bounds",
    "marchenko_pastur_pdf",
    "oas",
    "rmt_denoise",
    "sample_covariance",
]
