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


# ───────────── Spec 05 §11.2 L3–L5: empirical tail-dependence consistency (slow) ─────────────

from scipy import stats as _stats  # noqa: E402

from quant_os.risk import (  # noqa: E402
    empirical_tail_dependence,
    fit_t_copula,
    gaussian_tail_concentration,
    pseudo_observations,
    tail_concentration_se,
)
from quant_os.risk.copulas import ArchimedeanFit, simulate_copula  # noqa: E402
from tests.tail_helpers import (  # noqa: E402
    clayton_uniforms,
    equicorr,
    gaussian_sample,
    log_window,
    t_sample,
)


def _emp(u_or_x: np.ndarray, p: float):
    return empirical_tail_dependence(pseudo_observations(log_window(u_or_x)), p)


def test_l3_empirical_lambda_converges_for_tail_dependent_copulas() -> None:
    c = _emp(clayton_uniforms(100_000, 2.0, 42), 0.01)
    assert abs(c.lower[0, 1] - 2 ** -0.5) < 0.03 and c.upper[0, 1] < 0.05
    for fam, side in (("survival_gumbel", "lower"), ("gumbel", "upper")):
        f = ArchimedeanFit(family=fam, theta=2.0, tau=0.5, applicable=True, reason=None,
                           lambda_lower=0, lambda_upper=0, loglik=0, aic=0)
        e = _emp(simulate_copula(f, 100_000, seed=42), 0.01)
        lam = 2 - 2 ** 0.5
        # Only the dependent side: Gumbel's other tail has intermediate dependence (tail
        # order 2^{1/θ}) and converges to 0 very slowly (≈ 0.14 at p = 0.01).
        assert abs(getattr(e, side)[0, 1] - lam) < 0.03
    # t copula: compare to the exact finite-p concentration L(0.01) = 0.2877 (bivariate t
    # cdf), not to the limit λ_L = 0.2532 — Spec 05 Rev 1 R4.
    t = _emp(t_sample(100_000, equicorr(2, 0.5), 4.0, 42), 0.01)
    q = _stats.t.ppf(0.01, 4.0)
    exact = _stats.multivariate_t(shape=equicorr(2, 0.5), df=4.0).cdf(
        [q, q], maxpts=10**7, random_state=0) / 0.01
    assert abs(t.lower[0, 1] - exact) < 3 * float(tail_concentration_se(exact, t.k))
    assert 0.0 < t.lower[0, 1] - 0.2532 < 0.06


def test_l4_gaussian_convergence_is_slow_but_matches_benchmark() -> None:
    x = gaussian_sample(100_000, equicorr(2, 0.7), 42)
    tau = _stats.kendalltau(x[:, 0], x[:, 1]).statistic
    rho = np.sin(np.pi * tau / 2)
    prev = 1.0
    for p in (0.20, 0.10, 0.05, 0.025, 0.01):
        e = _emp(x, p)
        lam = e.lower[0, 1]
        bench = float(gaussian_tail_concentration(rho, p))
        assert abs(lam - bench) <= 3 * float(tail_concentration_se(bench, e.k)) + 1e-3
        assert lam < prev
        prev = lam
    assert _emp(x, 0.05).lower[0, 1] > 0.3  # raw λ̂ is far from the asymptotic 0


def test_l5_independence() -> None:
    x = np.random.default_rng(42).standard_normal((100_000, 2))
    po = pseudo_observations(log_window(x))
    assert abs(_stats.kendalltau(x[:, 0], x[:, 1]).statistic) < 0.01
    for p in (0.05, 0.01):
        e = empirical_tail_dependence(po, p)
        assert abs(e.lower[0, 1] - p) < 3 * float(tail_concentration_se(p, e.k))
    small = pseudo_observations(log_window(x[:5000]))
    fit = fit_t_copula(small)
    assert fit.nu_at_bound == "upper" or fit.nu > 30
