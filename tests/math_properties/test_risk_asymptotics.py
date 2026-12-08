"""Spec 04 §11.3 A1–A5: asymptotic and statistical behaviour on simulated data (fixed seeds)."""

from __future__ import annotations

import numpy as np
import pytest

from quant_os.risk import (
    CovarianceSpec,
    DenoiseSpec,
    LedoitWolfSpec,
    cov_to_corr,
    estimate_covariance,
    fit_mp_sigma2,
    ledoit_wolf,
    marchenko_pastur_bounds,
    marchenko_pastur_pdf,
    oas,
)
from quant_os.risk.rmt import sorted_eigh
from tests.risk_helpers import make_window

pytestmark = pytest.mark.slow


def _true_cov(n: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    a = rng.standard_normal((n, n))
    vols = 0.005 * 10 ** rng.uniform(0, 1, n)
    c = cov_to_corr(a @ a.T + n * np.eye(n))[0]
    return c * np.outer(vols, vols)


def _spiked_corr(n: int, spikes: tuple[float, ...], seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    q, _ = np.linalg.qr(rng.standard_normal((n, n)))
    lam = np.ones(n)
    lam[: len(spikes)] = spikes
    lam *= n / lam.sum()
    return cov_to_corr((q * lam) @ q.T)[0]


def _sample(sigma: np.ndarray, t: int, rng: np.random.Generator) -> np.ndarray:
    return rng.multivariate_normal(np.zeros(sigma.shape[0]), sigma, size=t, method="cholesky")


def _rel_err(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.linalg.norm(a - b) / np.linalg.norm(b))


@pytest.mark.parametrize("which", ["lw_identity", "lw_cc", "oas_identity"])
def test_a1_shrinkage_vanishes_and_error_falls_with_t(which) -> None:
    sigma = _true_cov(10, seed=1)
    fn, target = {"lw_identity": (ledoit_wolf, "identity"), "lw_cc": (ledoit_wolf, "constant_correlation"),
                  "oas_identity": (oas, "identity")}[which]
    rng = np.random.default_rng(42)
    big = fn(_sample(sigma, 100_000, rng), target=target)
    assert big.shrinkage < 0.01
    errs = []
    for t in (50, 500, 5000):
        e = [_rel_err(np.asarray(fn(_sample(sigma, t, rng), target=target).matrix), sigma)
             for _ in range(5)]
        errs.append(np.mean(e))
    assert errs[0] > errs[1] > errs[2]


def test_a2_spherical_truth_gives_heavy_shrinkage() -> None:
    rng = np.random.default_rng(7)
    x = rng.standard_normal((20, 20)) * 0.01
    assert ledoit_wolf(x, target="identity").shrinkage > 0.8
    assert oas(x, target="identity").shrinkage > 0.8


def test_a3_pure_noise_fits_mp_law() -> None:
    n, t = 200, 1000
    x = np.random.default_rng(42).standard_normal((t, n))
    c = cov_to_corr(np.cov(x, rowvar=False))[0]
    ev, _ = sorted_eigh(c)
    fit = fit_mp_sigma2(ev, t / n, method="kde")
    assert 0.9 <= fit.sigma2 <= 1.0
    assert int((ev > fit.lambda_plus).sum()) == 0
    lo, hi = marchenko_pastur_bounds(t / n, 1.0)
    grid = np.linspace(lo, hi, 20_001)
    pdf = marchenko_pastur_pdf(grid, t / n, 1.0)
    cdf = np.concatenate([[0.0], np.cumsum((pdf[1:] + pdf[:-1]) / 2 * np.diff(grid))])
    emp = np.searchsorted(np.sort(ev), grid, side="right") / n
    assert np.abs(emp - cdf).max() < 0.05  # Kolmogorov distance


@pytest.mark.parametrize("seed", [11, 12, 13, 14, 15])
def test_a4_spiked_model_detects_three_factors(seed) -> None:
    """Spec 04 Rev 1 R2: every planted spike is detected by both fits; ``laloux`` finds
    exactly 3. ``kde`` places λ+ at the asymptotic bulk edge, so finite-N (Tracy-Widom)
    fluctuations can push 1–2 noise eigenvalues above it (seed 11: k = 5)."""
    n, t = 100, 1000
    corr = _spiked_corr(n, (10.0, 5.0, 3.0), seed=3)
    x = _sample(corr, t, np.random.default_rng(seed))
    w = make_window(x)
    kde = estimate_covariance(w, CovarianceSpec(denoise=DenoiseSpec(mp_fit="kde"))).diagnostics
    lal = estimate_covariance(w, CovarianceSpec(denoise=DenoiseSpec(mp_fit="laloux"))).diagnostics
    assert lal.n_factors == 3
    assert 3 <= kde.n_factors <= 5
    assert (kde.eigenvalues_base[:3] > 2.0).all() and kde.eigenvalues_base[3] < 2.0


def test_a5_robust_estimators_beat_sample_on_average() -> None:
    """Mean relative Frobenius error over 50 seeds (N = 50, T = 252). An effect-size
    check on a fixed design, not a hypothesis test."""
    n, t = 50, 252
    corr = _spiked_corr(n, (8.0, 4.0, 2.5), seed=5)
    vols = 0.005 * 10 ** np.random.default_rng(5).uniform(0, 1, n)
    sigma = corr * np.outer(vols, vols)
    specs = {
        "sample": CovarianceSpec(),
        "lw_cc": CovarianceSpec(base=LedoitWolfSpec()),
        "denoise": CovarianceSpec(denoise=DenoiseSpec()),
    }
    errs: dict[str, list[float]] = {k: [] for k in specs}
    for seed in range(50):
        w = make_window(_sample(sigma, t, np.random.default_rng(1000 + seed)))
        for k, s in specs.items():
            errs[k].append(_rel_err(estimate_covariance(w, s).matrix, sigma))
    mean = {k: float(np.mean(v)) for k, v in errs.items()}
    assert mean["lw_cc"] < mean["sample"]
    assert mean["denoise"] < mean["sample"]
