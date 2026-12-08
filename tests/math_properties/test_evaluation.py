"""Spec 04 §10.2: ex-post evaluation functions (pure) and their isolation from estimates."""

from __future__ import annotations

import numpy as np
import pytest

from quant_os.core.constants import TRADING_DAYS
from quant_os.core.errors import NumericalError
from quant_os.data.models import ReturnPanel
from quant_os.risk import CovarianceSpec, DenoiseSpec, LedoitWolfSpec, estimate_covariance, estimation_window
from quant_os.risk.evaluation import (
    frobenius_loss,
    gmv_weights,
    realized_covariance,
    realized_volatility,
    turnover,
    variance_forecast_ratio,
)
from tests.risk_helpers import assets, factor_returns, make_panel


def test_realized_covariance_is_unbiased_sample() -> None:
    x = factor_returns(21, 5, seed=1)
    np.testing.assert_allclose(realized_covariance(x), np.cov(x, rowvar=False), rtol=1e-12)
    with pytest.raises(ValueError):
        realized_covariance(x[:1])


def test_frobenius_loss() -> None:
    a = realized_covariance(factor_returns(21, 4))
    assert frobenius_loss(a, a) == 0.0
    assert frobenius_loss(2 * a, a) == pytest.approx(1.0)
    with pytest.raises(ValueError):
        frobenius_loss(a, a[:3, :3])


def test_variance_forecast_ratio_is_one_on_realized_covariance() -> None:
    x = factor_returns(21, 4, seed=2)
    w = np.array([0.1, 0.2, 0.3, 0.4])
    assert variance_forecast_ratio(w, realized_covariance(x), x) == pytest.approx(1.0, rel=1e-12)
    assert variance_forecast_ratio(w, 2 * realized_covariance(x), x) == pytest.approx(0.5, rel=1e-12)


def test_gmv_weights_closed_form_and_guards() -> None:
    s = realized_covariance(factor_returns(200, 5, seed=3))
    w = gmv_weights(s)
    inv = np.linalg.inv(s) @ np.ones(5)
    np.testing.assert_allclose(w, inv / inv.sum(), rtol=1e-10)
    assert w.sum() == pytest.approx(1.0)
    # GMV is the minimum: any perturbation in the budget hyperplane increases variance.
    d = np.array([1.0, -1.0, 0.0, 0.0, 0.0]) * 1e-3
    assert (w + d) @ s @ (w + d) > w @ s @ w
    with pytest.raises(NumericalError, match="positive definite"):
        gmv_weights(np.ones((3, 3)))


def test_realized_volatility_and_turnover() -> None:
    x = factor_returns(21, 3, seed=4)
    w = np.array([0.5, 0.3, 0.2])
    assert realized_volatility(w, x) == pytest.approx(np.sqrt(TRADING_DAYS) * np.std(x @ w, ddof=1))
    assert turnover(np.array([0.5, 0.5, 0.0]), np.array([0.0, 0.5, 0.5])) == pytest.approx(0.5)
    assert turnover(w, w) == 0.0
    with pytest.raises(ValueError):
        turnover(w, w[:2])


@pytest.mark.parametrize("spec", [CovarianceSpec(), CovarianceSpec(base=LedoitWolfSpec()),
                                  CovarianceSpec(base=LedoitWolfSpec(), denoise=DenoiseSpec())])
def test_estimate_at_t_ignores_the_evaluation_block(spec) -> None:
    """Spec 04 §11.4 I1 (pure form): rewriting the H sessions after t — the block the
    ex-post evaluation uses — leaves the estimate at t unchanged, while the scores move."""
    x = factor_returns(300, 6, seed=6)
    names = assets(6)
    end_idx = 278
    panel = make_panel(x, names)
    end = panel.dates[end_idx].astype(object)
    x2 = x.copy()
    x2[end_idx + 1:] = factor_returns(300, 6, seed=99)[end_idx + 1:]
    panel2 = make_panel(x2, names)
    a = estimate_covariance(estimation_window(panel, end, 252), spec)
    b = estimate_covariance(estimation_window(panel2, end, 252), spec)
    assert np.array_equal(a.matrix, b.matrix)
    fut1, fut2 = x[end_idx + 1:end_idx + 22], x2[end_idx + 1:end_idx + 22]
    assert frobenius_loss(a, realized_covariance(fut1)) != frobenius_loss(b, realized_covariance(fut2))
    assert isinstance(panel, ReturnPanel)
