"""Spec 05 §11.4 G1–G3: semiparametric (GPD-tailed) and empirical margins."""

from __future__ import annotations

import numpy as np
import pytest

from quant_os.core.errors import InsufficientDataError, NumericalError, NumericalWarning
from quant_os.risk import MarginSpec, fit_margins
from tests.tail_helpers import log_window


def _x(t: int = 2000, n: int = 3, seed: int = 0) -> np.ndarray:
    return 0.01 * np.random.default_rng(seed).standard_t(4, size=(t, n))


@pytest.mark.parametrize("kind", ["semiparametric", "empirical"])
def test_g1_round_trip_monotone_continuous(kind: str) -> None:
    x = _x()
    m = fit_margins(log_window(x), MarginSpec(kind=kind))
    np.testing.assert_allclose(m.ppf(m.cdf(x)), x, rtol=0, atol=1e-10)
    grid = np.linspace(-0.2, 0.2, 4001)[:, None].repeat(3, axis=1)
    c = m.cdf(grid)
    assert (np.diff(c, axis=0) >= 0).all() and ((c >= 0) & (c <= 1)).all()
    u = np.array([1e-9, 1e-4, 0.5, 1 - 1e-4, 1 - 1e-9])[:, None].repeat(3, axis=1)
    q = m.ppf(u)
    if kind == "semiparametric":
        assert (q[0] < x.min(axis=0)).all() and (q[-1] > x.max(axis=0)).all()  # extrapolates
        for i in range(3):  # continuity at the thresholds
            eps = 1e-12
            lo = m.cdf(np.full((2, 3), m.a[i]) + np.array([[-eps], [eps]]))[:, i]
            assert abs(lo[0] - 0.1) < 1e-8 and abs(lo[1] - 0.1) < 1e-8
    else:
        assert (q[0] >= x.min(axis=0)).all() and (q[-1] <= x.max(axis=0)).all()


def test_g1_ties_round_trip() -> None:
    x = np.round(_x(1500, 2, 3) / 1e-3) * 1e-3
    m = fit_margins(log_window(x))
    np.testing.assert_allclose(m.ppf(m.cdf(x)), x, rtol=0, atol=1e-10)


def test_g2_gpd_recovers_t3_tail_index() -> None:
    """Spec 05 Rev 1 R2: ξ is recovered at a 1% threshold (1,000 exceedances); at the
    default 10% threshold the GPD approximation is still biased low for t(3) (≈ 0.24–0.28)."""
    x = 0.01 * np.random.default_rng(42).standard_t(3, size=(100_000, 1))
    m = fit_margins(log_window(x), MarginSpec(tail_fraction=0.01))
    assert 0.29 <= m.xi_lower[0] <= 0.38 and 0.29 <= m.xi_upper[0] <= 0.38
    m10 = fit_margins(log_window(x))
    assert 0.20 <= m10.xi_lower[0] < m.xi_lower[0]


def test_g3_guards() -> None:
    with pytest.raises(InsufficientDataError):
        fit_margins(log_window(_x(250, 2)))  # 24 exceedances < 30
    assert fit_margins(log_window(_x(250, 2)), MarginSpec(kind="empirical")).kind == "empirical"
    rng = np.random.default_rng(1)
    pareto = np.column_stack([rng.pareto(0.8, 3000) * rng.choice([-1, 1], 3000)])
    with pytest.raises(NumericalError, match="ξ"):
        fit_margins(log_window(pareto))
    heavy = np.column_stack([rng.pareto(1.6, 3000) * rng.choice([-1, 1], 3000)])
    with pytest.warns(NumericalWarning, match="infinite-variance"):
        m = fit_margins(log_window(heavy))
    assert m.heavy_tail[0]
    with pytest.raises(ValueError):
        MarginSpec(tail_fraction=0.5)
    with pytest.raises(TypeError):
        fit_margins(log_window(_x(), kind="simple"))
    m = fit_margins(log_window(_x()))
    with pytest.raises(ValueError):
        m.ppf(np.zeros((2, 3)))
    with pytest.raises(ValueError):
        m.ppf(np.full((2, 2), 0.5))
