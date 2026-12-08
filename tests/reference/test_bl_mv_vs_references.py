"""Spec 07 §13.6: Black-Litterman posterior and mean-variance vs skfolio (dev-only)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from quant_os.optimizers import (
    HeLitterman,
    Idzorek,
    Leg,
    ViewCandidate,
    black_litterman,
    build_pick_matrix,
    check_feasibility,
    constraint_preset,
    max_sharpe_weights,
    min_variance_target,
    sharpe_ratio,
    utility_weights,
)
from tests.opt_helpers import CLASSES, TICKERS, ticker_cov

skfolio = pytest.importorskip("skfolio")
from skfolio import RiskMeasure  # noqa: E402
from skfolio.moments import BaseCovariance, BaseMu, EquilibriumMu  # noqa: E402
from skfolio.optimization import MeanRisk, ObjectiveFunction  # noqa: E402
from skfolio.prior import BlackLitterman, EmpiricalPrior  # noqa: E402

A = tuple(sorted(TICKERS))
TIGHT = {"tol_gap_abs": 1e-10, "tol_gap_rel": 1e-10, "tol_feas": 1e-10}
SK_TOL = 5e-5  # skfolio's variance QPs sit 1e-6..2e-5 from ours (Spec 06 Rev 1 R11)


class FixedCovariance(BaseCovariance):
    """Test-local estimator returning a given matrix (our Σ, unbiased scale)."""

    def __init__(self, matrix=None):
        super().__init__()
        self.matrix = matrix

    def fit(self, X, y=None, **kw):  # noqa: ARG002
        self.covariance_ = np.asarray(self.matrix, dtype=float)
        return self


class FixedMu(BaseMu):
    def __init__(self, mu=None):
        super().__init__()
        self.mu = mu

    def fit(self, X, y=None, **kw):  # noqa: ARG002
        self.mu_ = np.asarray(self.mu, dtype=float)
        return self


def _x(n_obs: int = 50) -> pd.DataFrame:
    rng = np.random.default_rng(0)
    return pd.DataFrame(rng.normal(0, 0.01, (n_obs, len(A))), columns=list(A))


S = ticker_cov(A)
W_EQ = np.random.default_rng(5).dirichlet(np.ones(len(A)))
DELTA, TAU = 2.5, 0.05
VIEWS_SK = ["SPY - EFA == 0.0004", "GLD == 0.0002", "TLT - IEF == -0.0001"]


def _ours(confidences=None):
    def c(name, long, short, q, i):
        unc = HeLitterman() if confidences is None else Idzorek(confidence=confidences[i])
        return ViewCandidate(name, "relative" if short else "absolute", Leg(assets=long),
                             None if short is None else Leg(assets=short), "static", unc,
                             q_ann=q * 252)
    cands = [c("a", ("SPY",), ("EFA",), 0.0004, 0), c("b", ("GLD",), None, 0.0002, 1),
             c("c", ("TLT",), ("IEF",), -0.0001, 2)]
    ps = build_pick_matrix(cands, A, W_EQ, S, TAU)
    return black_litterman(S, W_EQ, DELTA, TAU, ps)


def _skfolio(confidences=None):
    prior = EmpiricalPrior(
        mu_estimator=EquilibriumMu(risk_aversion=DELTA, weights=W_EQ,
                                   covariance_estimator=FixedCovariance(S)),
        covariance_estimator=FixedCovariance(S))
    bl = BlackLitterman(views=VIEWS_SK, prior_estimator=prior, tau=TAU,
                        view_confidences=confidences, risk_free_rate=0.0)
    bl.fit(_x())
    rd = bl.return_distribution_
    return np.asarray(rd.mu), np.asarray(rd.covariance)


def test_bl_he_litterman_matches_skfolio() -> None:
    ours = _ours()
    mu, cov = _skfolio()
    np.testing.assert_allclose(ours.pi, DELTA * S @ W_EQ, rtol=1e-14)
    np.testing.assert_allclose(ours.mu_bl, mu, rtol=1e-10, atol=1e-16)
    np.testing.assert_allclose(ours.sigma_bl, cov, rtol=1e-10, atol=1e-18)


@pytest.mark.parametrize("conf", [(0.01, 0.5, 0.99), (0.25, 0.25, 0.25), (0.9, 0.1, 0.6)])
def test_bl_idzorek_matches_skfolio(conf) -> None:
    ours = _ours(conf)
    mu, cov = _skfolio(list(conf))
    np.testing.assert_allclose(ours.mu_bl, mu, rtol=1e-10, atol=1e-16)
    np.testing.assert_allclose(ours.sigma_bl, cov, rtol=1e-8, atol=1e-18)


def _sk_model(mu, cov, **kw) -> np.ndarray:
    prior = EmpiricalPrior(mu_estimator=FixedMu(mu), covariance_estimator=FixedCovariance(cov))
    m = MeanRisk(prior_estimator=prior, solver="CLARABEL", solver_params=TIGHT, **kw)
    m.fit(_x())
    return np.asarray(m.weights_)


MU = 0.0004 * np.linspace(0.1, 1.0, len(A))


def test_utility_matches_skfolio_long_only() -> None:
    rc = check_feasibility(constraint_preset("long_only"), A, CLASSES)
    g = 4.0
    ours, _ = utility_weights(MU, S, rc, g)
    sk = _sk_model(MU, S, objective_function=ObjectiveFunction.MAXIMIZE_UTILITY,
                   risk_measure=RiskMeasure.VARIANCE, risk_aversion=g / 2)
    np.testing.assert_allclose(ours, sk, atol=SK_TOL)
    u = lambda w: MU @ w - g / 2 * w @ S @ w  # noqa: E731
    assert u(ours) >= u(sk) - 1e-14


def test_utility_matches_skfolio_policy_groups() -> None:
    """``policy`` box + class/group limits via skfolio ``groups`` + ``linear_constraints``."""
    from quant_os.data.registry import ASSET_GROUPS

    rc = check_feasibility(constraint_preset("policy"), A, CLASSES)
    g = 4.0
    ours, _ = utility_weights(MU, S, rc, g)
    groups = {a: [CLASSES[a], ASSET_GROUPS[CLASSES[a]]] for a in A}
    lin = ["rates_short <= 0.10", "equity <= 0.60", "govt <= 0.60", "credit <= 0.35",
           "real_assets <= 0.25"]
    sk = _sk_model(MU, S, objective_function=ObjectiveFunction.MAXIMIZE_UTILITY,
                   risk_measure=RiskMeasure.VARIANCE, risk_aversion=g / 2, max_weights=0.25,
                   groups=groups, linear_constraints=lin)
    u = lambda w: MU @ w - g / 2 * w @ S @ w  # noqa: E731
    assert u(ours) >= u(sk) - 1e-14
    assert u(ours) - u(sk) <= 1e-6 * abs(u(ours))
    np.testing.assert_allclose(ours, sk, atol=SK_TOL)


def test_utility_with_box_matches_skfolio() -> None:
    from quant_os.optimizers import ConstraintSet

    rc = check_feasibility(ConstraintSet(name="box", default_bounds=(0.0, 0.2)), A, CLASSES)
    g = 4.0
    ours, _ = utility_weights(MU, S, rc, g)
    sk = _sk_model(MU, S, objective_function=ObjectiveFunction.MAXIMIZE_UTILITY,
                   risk_measure=RiskMeasure.VARIANCE, risk_aversion=g / 2, max_weights=0.2)
    np.testing.assert_allclose(ours, sk, atol=SK_TOL)
    u = lambda w: MU @ w - g / 2 * w @ S @ w  # noqa: E731
    assert u(ours) >= u(sk) - 1e-14


def test_max_sharpe_matches_skfolio() -> None:
    rc = check_feasibility(constraint_preset("long_only"), A, CLASSES)
    ours = max_sharpe_weights(MU, S, rc).weights
    sk = _sk_model(MU, S, objective_function=ObjectiveFunction.MAXIMIZE_RATIO,
                   risk_measure=RiskMeasure.STANDARD_DEVIATION, risk_free_rate=0.0)
    np.testing.assert_allclose(ours, sk, atol=SK_TOL)
    assert sharpe_ratio(ours, MU, S) >= sharpe_ratio(sk, MU, S) - 1e-10


def test_min_variance_target_matches_skfolio() -> None:
    rc = check_feasibility(constraint_preset("long_only"), A, CLASSES)
    r = float(np.median(MU))
    ours = min_variance_target(MU, S, rc, r).weights
    sk = _sk_model(MU, S, objective_function=ObjectiveFunction.MINIMIZE_RISK,
                   risk_measure=RiskMeasure.VARIANCE, min_return=r)
    np.testing.assert_allclose(ours, sk, atol=SK_TOL)
    assert ours @ S @ ours <= sk @ S @ sk * (1 + 1e-9)
