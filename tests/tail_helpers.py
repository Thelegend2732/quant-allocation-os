"""Shared builders for Spec 05 tests: log windows and copula samples with known parameters."""

from __future__ import annotations

import datetime as dt

import numpy as np
from scipy import stats

from quant_os.risk import EstimationWindow

END = dt.date(2021, 12, 31)


def names(n: int) -> tuple[str, ...]:
    return tuple(f"A{i:02d}" for i in range(n))


def log_window(x: np.ndarray, assets: tuple[str, ...] | None = None, *,
               kind: str = "log") -> EstimationWindow:
    t, n = x.shape
    a = names(n) if assets is None else assets
    dates = (np.datetime64("2010-01-01") + np.arange(t).astype("timedelta64[D]")).astype(
        "datetime64[D]")
    return EstimationWindow(values=np.array(x, dtype=np.float64, order="C"), dates=dates,
                            assets=a, universe=a, excluded={}, end=END, length=t, kind=kind)


def equicorr(n: int, rho: float) -> np.ndarray:
    return (1.0 - rho) * np.eye(n) + rho * np.ones((n, n))


def random_corr(n: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    a = rng.standard_normal((n, n + 2))
    c = a @ a.T
    d = 1.0 / np.sqrt(np.diag(c))
    return c * np.outer(d, d)


def gaussian_sample(t: int, corr: np.ndarray, seed: int = 42) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return rng.standard_normal((t, corr.shape[0])) @ np.linalg.cholesky(corr).T


def t_sample(t: int, corr: np.ndarray, nu: float, seed: int = 42) -> np.ndarray:
    rng = np.random.default_rng(seed)
    z = rng.standard_normal((t, corr.shape[0])) @ np.linalg.cholesky(corr).T
    return z / np.sqrt(rng.chisquare(nu, size=(t, 1)) / nu)


def clayton_uniforms(t: int, theta: float, seed: int = 42) -> np.ndarray:
    rng = np.random.default_rng(seed)
    v = rng.gamma(1.0 / theta, 1.0, size=(t, 1))
    return (1.0 + rng.exponential(size=(t, 2)) / v) ** (-1.0 / theta)


def to_margins(u: np.ndarray, kind: str = "t3") -> np.ndarray:
    """Map uniforms to returns-like margins (all strictly increasing transforms)."""
    if kind == "t3":
        return 0.01 * stats.t.ppf(u, 3)
    if kind == "normal":
        return 0.01 * stats.norm.ppf(u)
    if kind == "lognormal":
        return np.exp(stats.norm.ppf(u)) - 1.0
    return u - 0.5
