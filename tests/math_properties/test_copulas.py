"""Spec 05 §11.3 C1–C7: copula fitting, densities, repair and simulation."""

from __future__ import annotations

import numpy as np
import pytest
from scipy import stats

from quant_os.core.errors import NumericalError, NumericalWarning
from quant_os.risk import (
    CopulaSpec,
    fit_archimedean,
    fit_copula,
    fit_gaussian_copula,
    fit_t_copula,
    nearest_correlation,
    pseudo_observations,
    select_bivariate,
    simulate_copula,
)
from quant_os.risk.copulas import (
    ArchimedeanFit,
    gaussian_copula_logpdf,
    t_copula_logpdf,
)
from tests.tail_helpers import (
    clayton_uniforms,
    equicorr,
    gaussian_sample,
    log_window,
    random_corr,
    t_sample,
    to_margins,
)


def _pobs(x: np.ndarray):
    return pseudo_observations(log_window(x))


def test_c1_round_trip_t_and_gaussian() -> None:
    p = random_corr(5, 3)
    po = _pobs(t_sample(5000, p, 5.0, seed=42))
    fit = fit_t_copula(po)
    assert np.abs(fit.corr - p).max() < 0.05
    assert 4.0 <= fit.nu <= 6.5 and fit.nu_at_bound is None
    assert fit.aic == pytest.approx(2 * (10 + 1) - 2 * fit.loglik)
    pg = _pobs(gaussian_sample(5000, p, seed=42))
    for method in ("normal_scores", "kendall"):
        g = fit_gaussian_copula(pg, method)
        assert np.abs(g.corr - p).max() < 0.05
    t_on_gauss = fit_t_copula(pg)
    assert t_on_gauss.nu > 20  # Gaussian data push ν toward its upper bound


def test_c1_spec_validation() -> None:
    with pytest.raises(ValueError):
        CopulaSpec(family="student_t", corr_method="normal_scores")
    with pytest.raises(ValueError):
        CopulaSpec(nu_bounds=(5.0, 2.0))
    assert CopulaSpec().label() == "student_t"


def test_c2_t_density_converges_to_gaussian() -> None:
    """Spec 05 Rev 1 R1: the gap is O(1/ν) (≈ 3e-6 at ν = 1e8 on extreme rows), so the
    1e-6 check runs at ν = 1e10 and the rate is asserted explicitly."""
    p = random_corr(4, 1)
    u = np.random.default_rng(0).uniform(0.02, 0.98, size=(200, 4))
    g = gaussian_copula_logpdf(u, p)
    np.testing.assert_allclose(t_copula_logpdf(u, p, 1e10), g, rtol=0, atol=1e-6)
    gaps = [np.abs(t_copula_logpdf(u, p, nu) - g).max() for nu in (1e4, 1e5, 1e6)]
    np.testing.assert_allclose(gaps[0] / gaps[1], 10.0, rtol=0.05)
    np.testing.assert_allclose(gaps[1] / gaps[2], 10.0, rtol=0.05)


def test_c3_t_loglik_matches_row_loop() -> None:
    p = random_corr(4, 2)
    u = np.random.default_rng(1).uniform(0.01, 0.99, size=(50, 4))
    nu = 6.3
    fast = t_copula_logpdf(u, p, nu)
    slow = []
    for row in u:  # test-local per-row reference
        y = stats.t.ppf(row, nu)
        slow.append(stats.multivariate_t(shape=p, df=nu).logpdf(y) - stats.t.logpdf(y, nu).sum())
    np.testing.assert_allclose(fast, slow, rtol=0, atol=1e-10)
    g = gaussian_copula_logpdf(u, p)
    z = stats.norm.ppf(u)
    ref = stats.multivariate_normal(cov=p).logpdf(z) - stats.norm.logpdf(z).sum(axis=1)
    np.testing.assert_allclose(g, ref, rtol=0, atol=1e-10)


@pytest.mark.parametrize("family", ["gaussian", "student_t"])
def test_c4_simulation_uniform_and_reproducible(family: str) -> None:
    p = equicorr(3, 0.6)
    po = _pobs(t_sample(3000, p, 4.0, seed=7))
    fit = fit_copula(po, CopulaSpec(family=family, corr_method="kendall"))
    u = simulate_copula(fit, 100_000, seed=42)
    assert u.shape == (100_000, 3) and ((u > 0) & (u < 1)).all()
    for j in range(3):
        assert stats.kstest(u[:, j], "uniform").statistic < 0.006
    tau = stats.kendalltau(u[:, 0], u[:, 1]).statistic
    assert abs(tau - 2 / np.pi * np.arcsin(fit.corr[0, 1])) < 0.01
    np.testing.assert_array_equal(u, simulate_copula(fit, 100_000, seed=42))
    assert not np.array_equal(u, simulate_copula(fit, 100_000, seed=43))
    rng = np.random.default_rng(5)
    assert simulate_copula(fit, 10, seed=rng).shape == (10, 3)
    with pytest.raises(ValueError):
        simulate_copula(fit, 0)


def test_c5_nearest_correlation() -> None:
    # Higham (2002) §5 example, published to 4 decimals.
    a = np.array([[1.0, 1.0, 0.0], [1.0, 1.0, 1.0], [0.0, 1.0, 1.0]])
    x = nearest_correlation(a)
    np.testing.assert_allclose(x, [[1, 0.7607, 0.1573], [0.7607, 1, 0.7607], [0.1573, 0.7607, 1]],
                               atol=1e-4)
    np.testing.assert_array_equal(x, x.T)
    np.testing.assert_array_equal(np.diag(x), 1.0)
    assert np.linalg.eigvalsh(x)[0] >= 0.5e-8
    np.testing.assert_allclose(nearest_correlation(x), x, rtol=0, atol=1e-12)  # idempotent
    valid = (random_corr(5, 4) + random_corr(5, 4).T) / 2
    np.fill_diagonal(valid, 1.0)
    np.testing.assert_array_equal(nearest_correlation(valid), valid)
    with pytest.raises(NumericalError):
        nearest_correlation(a, max_iter=2)
    with pytest.raises(ValueError):
        nearest_correlation(np.array([[1.0, np.nan], [np.nan, 1.0]]))


def test_c5_kendall_matrix_repair_recorded() -> None:
    """D8: τ = (0.9, 0.9, −0.9) has no valid correlation; the fit repairs and records it."""
    from quant_os.risk import tau_to_rho
    tau = np.array([[1, 0.9, 0.9], [0.9, 1, -0.9], [0.9, -0.9, 1]])
    raw = tau_to_rho(tau)
    assert np.linalg.eigvalsh(raw)[0] < 0
    po = _pobs(gaussian_sample(500, equicorr(3, 0.3), seed=1))
    fit = fit_t_copula(po, tau=tau)
    assert fit.repair_distance > 0.1 and np.linalg.eigvalsh(fit.corr)[0] > 0
    plain = fit_t_copula(po)
    assert plain.repair_distance == 0.0


def test_c6_archimedean_inversion_and_recovery() -> None:
    u = clayton_uniforms(10_000, 2.0, seed=42)
    c = fit_archimedean(u, "clayton")
    assert abs(c.theta - 2.0) / 2.0 < 0.05
    assert c.lambda_lower == pytest.approx(2 ** (-1 / c.theta)) and c.lambda_upper == 0.0
    assert fit_archimedean(u, "clayton", tau=0.5).theta == pytest.approx(2.0)
    assert fit_archimedean(u, "gumbel", tau=0.5).theta == pytest.approx(2.0)
    neg = fit_archimedean(u, "clayton", tau=-0.2)
    assert not neg.applicable and neg.reason == "negative_dependence"
    for fam, theta in (("gumbel", 2.0), ("survival_gumbel", 2.0), ("clayton", 3.0)):
        f = ArchimedeanFit(family=fam, theta=theta, tau=0.0, applicable=True, reason=None,
                           lambda_lower=0, lambda_upper=0, loglik=0, aic=0)
        sim = simulate_copula(f, 10_000, seed=1)
        assert stats.kstest(sim[:, 0], "uniform").statistic < 0.015
        back = fit_archimedean(sim, fam)
        assert abs(back.theta - theta) / theta < 0.05
    with pytest.raises(ValueError):
        simulate_copula(neg, 10)
    with pytest.raises(ValueError):
        fit_archimedean(np.column_stack([u[:, 0], u[:, 1] * 2]), "clayton")


@pytest.mark.parametrize("family", ["clayton", "gumbel", "student_t", "gaussian"])
def test_c7_selection_finds_generating_family(family: str) -> None:
    hits = 0
    for seed in range(42, 47):  # five fixed seeds
        if family == "clayton":
            u = clayton_uniforms(5000, 2.0, seed)
        elif family == "gumbel":
            f = ArchimedeanFit(family="gumbel", theta=2.0, tau=0.5, applicable=True, reason=None,
                               lambda_lower=0, lambda_upper=0, loglik=0, aic=0)
            u = simulate_copula(f, 5000, seed=seed)
        elif family == "student_t":
            u = stats.t.cdf(t_sample(5000, equicorr(2, 0.5), 4.0, seed), 4.0)
        else:
            u = stats.norm.cdf(gaussian_sample(5000, equicorr(2, 0.5), seed))
        x = to_margins(u)
        po = _pobs(x)
        sel = select_bivariate(po.u)
        assert all(np.isfinite(v) for v in sel.aic.values())
        hits += sel.family == family
    assert hits >= 4


def test_e7_nu_bounds_flags_and_warning() -> None:
    po = _pobs(gaussian_sample(3000, equicorr(3, 0.4), seed=3))
    fit = fit_t_copula(po, (2.0, 8.0))
    assert fit.nu_at_bound == "upper"  # Gaussian data, narrow bounds
    heavy = _pobs(t_sample(3000, equicorr(3, 0.4), 1.0, seed=3))  # Cauchy-like dependence
    with pytest.warns(NumericalWarning, match="lower bound"):
        f2 = fit_t_copula(heavy, (3.0, 50.0))
    assert f2.nu_at_bound == "lower"
