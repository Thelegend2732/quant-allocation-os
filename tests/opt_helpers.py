"""Shared builders for Spec 06 tests: synthetic Σ / scenarios / inputs on real tickers."""

from __future__ import annotations

import datetime as dt

import numpy as np

from quant_os.core.constants import DEFAULT_SEED
from quant_os.optimizers import (
    CVaRSpec,
    EqualWeightSpec,
    GMVSpec,
    HERCSpec,
    HRPSpec,
    InverseVolSpec,
    NCOSpec,
    OptimizationInputs,
    RiskBudgetSpec,
    ScenarioSet,
)
from quant_os.risk.covariance import Covariance

AS_OF = dt.date(2024, 6, 28)
# The 14-ETF registry (classes from data/registry); SHY is the cash-like asset.
TICKERS = ("SPY", "IWM", "EFA", "EEM", "VNQ", "SHY", "IEF", "TLT", "TIP", "LQD", "HYG",
           "EMB", "GLD", "DBC")
CLASSES = {
    "SPY": "equity_us", "IWM": "equity_us_small", "EFA": "equity_dm_ex_us", "EEM": "equity_em",
    "VNQ": "real_estate", "SHY": "rates_short", "IEF": "rates_intermediate", "TLT": "rates_long",
    "TIP": "inflation_linked", "LQD": "credit_ig", "HYG": "credit_hy", "EMB": "credit_em",
    "GLD": "commodity_gold", "DBC": "commodity_broad",
}
# Daily vols spanning 1.5 orders of magnitude, SHY ~ 1/10 of the bond block.
VOLS = {"SPY": 0.012, "IWM": 0.016, "EFA": 0.013, "EEM": 0.017, "VNQ": 0.018, "SHY": 0.0008,
        "IEF": 0.004, "TLT": 0.009, "TIP": 0.004, "LQD": 0.005, "HYG": 0.006, "EMB": 0.007,
        "GLD": 0.010, "DBC": 0.013}

SPECS = {
    "ew": EqualWeightSpec(),
    "iv": InverseVolSpec(),
    "gmv": GMVSpec(),
    "hrp": HRPSpec(),
    "herc": HERCSpec(),
    "erc": RiskBudgetSpec(),
    "rb_es": RiskBudgetSpec(risk_measure="es"),
    "nco": NCOSpec(),
    "min_cvar": CVaRSpec(),
}


def random_corr(n: int, seed: int, k: int = 3) -> np.ndarray:
    """Factor-structured correlation (k factors + idiosyncratic), well conditioned."""
    rng = np.random.default_rng(seed)
    b = rng.normal(size=(n, k)) * rng.uniform(0.2, 0.9, size=(n, 1))
    c = b @ b.T + np.diag(rng.uniform(0.2, 1.0, n))
    d = 1.0 / np.sqrt(np.diag(c))
    c = c * d[:, None] * d[None, :]
    np.fill_diagonal(c, 1.0)
    return (c + c.T) / 2.0


def random_cov(n: int, seed: int, *, vols: np.ndarray | None = None) -> np.ndarray:
    """``Σ = D C D`` with log-uniform daily vols over 3 orders of magnitude by default."""
    rng = np.random.default_rng(seed + 10_000)
    v = np.exp(rng.uniform(np.log(5e-4), np.log(2e-2), n)) if vols is None else np.asarray(vols)
    c = random_corr(n, seed)
    return c * v[:, None] * v[None, :]


def ticker_cov(assets: tuple[str, ...] = TICKERS, seed: int = DEFAULT_SEED) -> np.ndarray:
    return random_cov(len(assets), seed, vols=np.array([VOLS[a] for a in assets]))


def gaussian_scenarios(cov: np.ndarray, m: int, seed: int = DEFAULT_SEED, *,
                       nu: float | None = None) -> np.ndarray:
    """``M × N`` simple returns: Gaussian, or multivariate t(ν) scaled to the same Σ."""
    rng = np.random.default_rng(seed)
    z = rng.multivariate_normal(np.zeros(cov.shape[0]), cov, size=m, method="cholesky")
    if nu is not None:
        g = rng.chisquare(nu, size=(m, 1)) / nu
        z = z / np.sqrt(g) * np.sqrt((nu - 2.0) / nu)
    return np.clip(z, -0.5, None)


def covariance(matrix: np.ndarray, assets: tuple[str, ...], **kw) -> Covariance:
    return Covariance(matrix=np.asarray(matrix, dtype=np.float64), assets=assets, n_obs=252,
                      end=AS_OF, **kw)


def inputs(
    matrix: np.ndarray,
    assets: tuple[str, ...] = TICKERS,
    *,
    scenarios: np.ndarray | None = None,
    scenario_assets: tuple[str, ...] | None = None,
    universe: tuple[str, ...] | None = None,
    w_prev: np.ndarray | None = None,
    mu: np.ndarray | None = None,
    clustering_corr: np.ndarray | None = None,
    classes: dict[str, str] | None = None,
    is_singular: bool = False,
) -> OptimizationInputs:
    uni = assets if universe is None else universe
    sc = None
    if scenarios is not None:
        sc = ScenarioSet(values=scenarios, assets=scenario_assets or assets, end=AS_OF)
    cls = {a: CLASSES.get(a, "equity_us") for a in uni} if classes is None else classes
    return OptimizationInputs(
        as_of=AS_OF, universe=uni, cov=covariance(matrix, assets, is_singular=is_singular),
        clustering_corr=clustering_corr, scenarios=sc, mu=mu, asset_classes=cls, w_prev=w_prev,
    )


def ticker_inputs(seed: int = DEFAULT_SEED, m: int = 1000, **kw) -> OptimizationInputs:
    s = ticker_cov(seed=seed)
    return inputs(s, scenarios=gaussian_scenarios(s, m, seed, nu=5.0), **kw)
