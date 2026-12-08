"""Spec 04 §11.5: cross-checks against scikit-learn and skfolio (dev-only dependencies)."""

from __future__ import annotations

import warnings

import numpy as np
import pytest
from sklearn.covariance import OAS, LedoitWolf
from skfolio.moments import DenoiseCovariance, DetoneCovariance, EmpiricalCovariance, EWCovariance
from skfolio.moments import LedoitWolf as SkfLedoitWolf

from quant_os.core.errors import NumericalWarning
from quant_os.risk import (
    CovarianceSpec,
    DenoiseSpec,
    DetoneSpec,
    EWMASpec,
    LedoitWolfSpec,
    OASSpec,
    estimate_covariance,
)
from tests.math_properties.test_shrinkage import _lw_cc_loops
from tests.risk_helpers import factor_returns, make_window

SEEDS = [0, 1, 2, 3, 4]


def _est(x: np.ndarray, spec: CovarianceSpec):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", NumericalWarning)
        return estimate_covariance(make_window(x), spec)


def _rel(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.abs(a - b).max() / np.abs(b).max())


def _data(seed: int, t: int = 252, n: int = 14) -> np.ndarray:
    return factor_returns(t, n, seed, k=3, heavy=True)


@pytest.mark.parametrize("seed", SEEDS)
def test_lw_identity_vs_sklearn(seed) -> None:
    x = _data(seed)
    t = x.shape[0]
    ref = LedoitWolf().fit(x)
    cov = _est(x, CovarianceSpec(base=LedoitWolfSpec(target="identity")))
    assert cov.diagnostics.shrinkage == pytest.approx(ref.shrinkage_, rel=1e-12)
    assert _rel(cov.matrix, ref.covariance_ * t / (t - 1)) <= 1e-12


@pytest.mark.parametrize("seed", SEEDS)
def test_lw_diagonal_vs_sklearn_on_standardized_returns(seed) -> None:
    x = _data(seed)
    t = x.shape[0]
    y = x - x.mean(axis=0)
    sd = y.std(axis=0)  # ddof = 0, the scale of S
    ref = LedoitWolf().fit(y / sd)
    cov = _est(x, CovarianceSpec(base=LedoitWolfSpec(target="diagonal")))
    assert cov.diagnostics.shrinkage == pytest.approx(ref.shrinkage_, rel=1e-10)
    assert _rel(cov.matrix, ref.covariance_ * np.outer(sd, sd) * t / (t - 1)) <= 1e-12


@pytest.mark.parametrize("seed", SEEDS)
@pytest.mark.parametrize("target", ["identity", "diagonal"])
def test_oas_vs_sklearn(seed, target) -> None:
    x = _data(seed)
    t = x.shape[0]
    y = x - x.mean(axis=0)
    sd = y.std(axis=0) if target == "diagonal" else np.ones(x.shape[1])
    ref = OAS().fit(y / sd)
    cov = _est(x, CovarianceSpec(base=OASSpec(target=target)))
    assert cov.diagnostics.shrinkage == pytest.approx(ref.shrinkage_, rel=1e-10)
    assert _rel(cov.matrix, ref.covariance_ * np.outer(sd, sd) * t / (t - 1)) <= 1e-12


@pytest.mark.parametrize("seed", SEEDS)
def test_lw_constant_correlation_vs_published_code_transcription(seed) -> None:
    x = _data(seed, t=60, n=6)  # the loop reference is O(T·N²) in Python
    t = x.shape[0]
    d_ref, m_ref = _lw_cc_loops(x)
    cov = _est(x, CovarianceSpec(base=LedoitWolfSpec(target="constant_correlation")))
    assert cov.diagnostics.shrinkage == pytest.approx(d_ref, rel=1e-10)
    assert _rel(cov.matrix, m_ref * t / (t - 1)) <= 1e-12


@pytest.mark.parametrize("seed", SEEDS)
def test_ewma_vs_skfolio(seed) -> None:
    x = _data(seed)
    t = x.shape[0]
    ref = EWCovariance(half_life=63, assume_centered=True, window_size=t, min_observations=1).fit(x)
    cov = _est(x, CovarianceSpec(base=EWMASpec(half_life=63)))
    assert _rel(cov.matrix, ref.covariance_) <= 1e-12


@pytest.mark.parametrize("seed", SEEDS)
def test_denoise_vs_skfolio(seed) -> None:
    x = _data(seed)
    ref = DenoiseCovariance(covariance_estimator=EmpiricalCovariance()).fit(x)
    cov = _est(x, CovarianceSpec(denoise=DenoiseSpec(method="constant_residual", mp_fit="kde")))
    assert _rel(cov.matrix, ref.covariance_) <= 1e-8


@pytest.mark.parametrize("seed", SEEDS)
def test_denoise_on_ledoit_wolf_vs_skfolio(seed) -> None:
    """RMT on a shrunk base: correlation is scale-free, so our T/(T−1) factor only
    rescales variances; compare after removing it."""
    x = _data(seed)
    t = x.shape[0]
    ref = DenoiseCovariance(covariance_estimator=SkfLedoitWolf()).fit(x)
    cov = _est(x, CovarianceSpec(base=LedoitWolfSpec(target="identity"), denoise=DenoiseSpec()))
    assert _rel(cov.matrix * (t - 1) / t, ref.covariance_) <= 1e-8


@pytest.mark.parametrize("seed", SEEDS)
@pytest.mark.parametrize("m", [1, 2])
def test_detone_vs_skfolio(seed, m) -> None:
    x = _data(seed)
    ref = DetoneCovariance(covariance_estimator=EmpiricalCovariance(), n_markets=m).fit(x)
    cov = _est(x, CovarianceSpec(detone=DetoneSpec(n_markets=m)))
    assert _rel(cov.matrix, ref.covariance_) <= 1e-8


@pytest.mark.parametrize("seed", SEEDS)
def test_denoise_then_detone_vs_skfolio(seed) -> None:
    x = _data(seed)
    ref = DetoneCovariance(
        covariance_estimator=DenoiseCovariance(covariance_estimator=EmpiricalCovariance())
    ).fit(x)
    cov = _est(x, CovarianceSpec(denoise=DenoiseSpec(), detone=DetoneSpec()))
    assert _rel(cov.matrix, ref.covariance_) <= 1e-8
