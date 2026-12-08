"""Spec 05 §11.8: cross-checks against skfolio's bivariate copulas, skfolio.measures and scipy."""

from __future__ import annotations

import numpy as np
import pytest
from scipy import stats

pytest.importorskip("skfolio")
from skfolio.distribution import (  # noqa: E402
    ClaytonCopula,
    CopulaRotation,
    GaussianCopula,
    GumbelCopula,
    StudentTCopula,
)
from skfolio.measures import cvar  # noqa: E402

from quant_os.risk import (  # noqa: E402
    CopulaSpec,
    fit_archimedean,
    fit_copula,
    historical_var_es,
    kendall_tau_matrix,
    nearest_correlation,
    pseudo_observations,
    t_tail_dependence,
)
from quant_os.risk.copulas import (  # noqa: E402
    clayton_logpdf,
    gaussian_copula_logpdf,
    gumbel_logpdf,
    t_copula_logpdf,
)
from tests.tail_helpers import equicorr, log_window, t_sample  # noqa: E402

SEEDS = (0, 1, 2)


def _pair(seed: int, rho: float = 0.55, nu: float = 4.0):
    x = t_sample(2000, equicorr(2, rho), nu, seed)
    po = pseudo_observations(log_window(x))
    return po, po.u


@pytest.mark.parametrize("seed", SEEDS)
def test_t_copula_vs_skfolio(seed: int) -> None:
    po, u = _pair(seed)
    sk = StudentTCopula(tolerance=1e-8).fit(u)
    ours = fit_copula(po, CopulaSpec())
    assert abs(ours.corr[0, 1] - sk.rho_) < 1e-10
    assert abs(ours.nu - sk.dof_) < 1e-3
    assert abs(float(t_tail_dependence(sk.rho_, sk.dof_)) - sk.lower_tail_dependence) < 1e-12
    corr = np.array([[1, sk.rho_], [sk.rho_, 1]])
    np.testing.assert_allclose(t_copula_logpdf(u, corr, sk.dof_), sk.score_samples(u),
                               rtol=0, atol=1e-8)


@pytest.mark.parametrize("seed", SEEDS)
def test_gaussian_copula_vs_skfolio(seed: int) -> None:
    po, u = _pair(seed)
    sk = GaussianCopula().fit(u)
    ours = fit_copula(po, CopulaSpec(family="gaussian", corr_method="kendall"))
    assert abs(ours.corr[0, 1] - sk.rho_) < 1e-10
    np.testing.assert_allclose(gaussian_copula_logpdf(u, ours.corr), sk.score_samples(u),
                               rtol=0, atol=1e-8)


@pytest.mark.parametrize("seed", SEEDS)
@pytest.mark.parametrize("family", ["clayton", "gumbel", "survival_gumbel"])
def test_archimedean_vs_skfolio(seed: int, family: str) -> None:
    _, u = _pair(seed)
    cls = ClaytonCopula if family == "clayton" else GumbelCopula
    sk = cls().fit(u)  # itau=True: θ from Kendall's tau, rotation picked by skfolio
    sk.rotation_ = CopulaRotation.R180 if family == "survival_gumbel" else CopulaRotation.R0
    ours = fit_archimedean(u, family)
    assert abs(ours.theta - sk.theta_) < 1e-10
    assert abs(ours.lambda_lower - sk.lower_tail_dependence) < 1e-10
    assert abs(ours.lambda_upper - sk.upper_tail_dependence) < 1e-10
    dens = (clayton_logpdf(u, ours.theta) if family == "clayton"
            else gumbel_logpdf(u if family == "gumbel" else 1.0 - u, ours.theta))
    np.testing.assert_allclose(dens, sk.score_samples(u), rtol=0, atol=1e-8)


@pytest.mark.parametrize("alpha", [0.9, 0.95, 0.975, 0.99])
def test_historical_es_vs_skfolio_cvar(alpha: float) -> None:
    r = 0.01 * np.random.default_rng(3).standard_t(3, 1000)
    assert abs(historical_var_es(r, alpha).es - cvar(r, beta=alpha)) < 1e-12
    r2 = r[:777]  # non-integer m
    assert abs(historical_var_es(r2, alpha).es - cvar(r2, beta=alpha)) < 1e-12


def test_kendall_tau_vs_scipy() -> None:
    x = np.round(t_sample(500, equicorr(4, 0.3), 5.0, 1), 2)  # with ties
    tau = kendall_tau_matrix(x)
    for i in range(4):
        for j in range(i + 1, 4):
            assert abs(tau[i, j] - stats.kendalltau(x[:, i], x[:, j], variant="b").statistic) < 1e-12


def test_nearest_correlation_higham_example() -> None:
    a = np.array([[1.0, 1.0, 0.0], [1.0, 1.0, 1.0], [0.0, 1.0, 1.0]])
    expected = np.array([[1, 0.7607, 0.1573], [0.7607, 1, 0.7607], [0.1573, 0.7607, 1]])
    np.testing.assert_allclose(nearest_correlation(a), expected, atol=1e-4)
