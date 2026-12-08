"""Semiparametric marginal models for copula simulation (Spec 05 §5).

Empirical body between the ζ and 1−ζ thresholds, generalized-Pareto tails beyond
them (McNeil & Frey 2000, without the GARCH filter — Spec 05 Q9). Works on **log**
returns; ``ppf`` extrapolates past the sample extremes so a copula-simulated 99%
expected shortfall can exceed the worst historical day.
"""

from __future__ import annotations

import math
import warnings
from typing import Literal

import numpy as np
import numpy.typing as npt
from pydantic import BaseModel, ConfigDict, model_validator
from scipy import stats

from quant_os.core.constants import DEFAULT_SEED, GPD_MIN_EXCEEDANCES, GPD_TAIL_FRACTION
from quant_os.core.errors import InsufficientDataError, NumericalError, NumericalWarning
from quant_os.risk.covariance import EstimationWindow
from quant_os.risk.dependence import degenerate_guard, require_log_window

FloatArray = npt.NDArray[np.float64]
XI_WARN = 0.5  # ξ ≥ 0.5: infinite variance of the fitted tail (Spec 05 §5)


class MarginSpec(BaseModel):
    """Marginal model configuration (Spec 05 §9.1)."""

    model_config = ConfigDict(frozen=True)

    kind: Literal["semiparametric", "empirical"] = "semiparametric"
    tail_fraction: float = GPD_TAIL_FRACTION

    @model_validator(mode="after")
    def _check(self) -> MarginSpec:
        if not 0.0 < self.tail_fraction < 0.5:
            raise ValueError(f"tail_fraction must be in (0, 0.5), got {self.tail_fraction}")
        return self


class MarginModel(BaseModel):
    """Per-asset marginal cdf / quantile function (Spec 05 §5, §9.3).

    Body knots ``x_(jA..jB)`` carry probabilities spread linearly from ζ to 1−ζ, so
    the cdf is continuous at the thresholds ``a = x_(jA)`` and ``b = x_(jB)``; tails
    are GPD with ``F̂(a) = ζ`` and ``F̂(b) = 1 − ζ``. ``kind="empirical"``
    interpolates Hazen plotting positions ``(j − ½)/T`` and never extrapolates.
    """

    model_config = ConfigDict(frozen=True, arbitrary_types_allowed=True)

    assets: tuple[str, ...]
    kind: Literal["semiparametric", "empirical"]
    tail_fraction: float
    knots_x: tuple[np.ndarray, ...]
    knots_q: tuple[np.ndarray, ...]
    a: np.ndarray
    b: np.ndarray
    xi_lower: np.ndarray
    beta_lower: np.ndarray
    xi_upper: np.ndarray
    beta_upper: np.ndarray
    n_exc_lower: np.ndarray
    n_exc_upper: np.ndarray
    heavy_tail: np.ndarray  # ξ ≥ 0.5 in either tail

    @model_validator(mode="after")
    def _check(self) -> MarginModel:
        for arr in (self.a, self.b, self.xi_lower, self.beta_lower, self.xi_upper,
                    self.beta_upper, self.n_exc_lower, self.n_exc_upper, self.heavy_tail,
                    *self.knots_x, *self.knots_q):
            arr.flags.writeable = False
        return self

    def _cols(self, arr: npt.ArrayLike) -> FloatArray:
        a = np.asarray(arr, dtype=np.float64)
        if a.ndim != 2 or a.shape[1] != len(self.assets):
            raise ValueError(f"expected shape (M, {len(self.assets)}), got {a.shape}")
        return a

    def ppf(self, u: npt.ArrayLike) -> FloatArray:
        """Quantiles ``F̂_i⁻¹(u_i)`` column by column; ``u ∈ (0, 1)``, shape (M, N)."""
        uu = self._cols(u)
        if not ((uu > 0.0) & (uu < 1.0)).all():
            raise ValueError("u must lie in (0, 1)")
        out = np.empty_like(uu)
        z = self.tail_fraction
        for i in range(uu.shape[1]):  # loop over ≤ 14 assets (non-temporal)
            col = uu[:, i]
            x = np.interp(col, self.knots_q[i], self.knots_x[i])
            if self.kind == "semiparametric":
                lo, hi = col < z, col > 1.0 - z
                x[lo] = self.a[i] - _gpd_quantile_excess(col[lo] / z, self.xi_lower[i],
                                                         self.beta_lower[i])
                x[hi] = self.b[i] + _gpd_quantile_excess((1.0 - col[hi]) / z, self.xi_upper[i],
                                                         self.beta_upper[i])
            out[:, i] = x
        return out

    def cdf(self, x: npt.ArrayLike) -> FloatArray:
        """``F̂_i(x_i)`` column by column, shape (M, N), values in [0, 1]."""
        xx = self._cols(x)
        out = np.empty_like(xx)
        z = self.tail_fraction
        for i in range(xx.shape[1]):  # loop over ≤ 14 assets (non-temporal)
            col = xx[:, i]
            kx, kq = self.knots_x[i], self.knots_q[i]
            # right-continuous on ties: the largest probability of each tied knot
            ux = np.unique(kx)
            p = np.interp(col, ux, kq[np.searchsorted(kx, ux, side="right") - 1])
            if self.kind == "semiparametric":
                lo, hi = col < self.a[i], col > self.b[i]
                p[lo] = z * _gpd_survival(self.a[i] - col[lo], self.xi_lower[i], self.beta_lower[i])
                p[hi] = 1.0 - z * _gpd_survival(col[hi] - self.b[i], self.xi_upper[i],
                                                self.beta_upper[i])
            out[:, i] = p
        return out


def _gpd_quantile_excess(s: FloatArray, xi: float, beta: float) -> FloatArray:
    """Excess ``y`` with GPD survival ``(1 + ξy/β)^(−1/ξ) = s`` (ξ = 0: exponential)."""
    if abs(xi) < 1e-12:
        return -beta * np.log(s)
    return beta / xi * (s ** (-xi) - 1.0)


def _gpd_survival(y: FloatArray, xi: float, beta: float) -> FloatArray:
    if abs(xi) < 1e-12:
        return np.exp(-y / beta)
    base = np.clip(1.0 + xi * y / beta, 0.0, None)
    with np.errstate(divide="ignore"):
        return np.where(base > 0.0, base ** (-1.0 / xi), 0.0)


def _fit_gpd(excess: FloatArray, asset: str, side: str) -> tuple[float, float]:
    if excess.size < GPD_MIN_EXCEEDANCES:
        raise InsufficientDataError(
            f"{asset} {side} tail: {excess.size} exceedances < {GPD_MIN_EXCEEDANCES} "
            "(use MarginSpec(kind='empirical'))")
    xi, _, beta = stats.genpareto.fit(excess, floc=0.0)
    if not (np.isfinite(xi) and np.isfinite(beta) and beta > 0.0):
        raise NumericalError(f"{asset} {side} tail: GPD fit failed (ξ={xi}, β={beta})")
    if xi >= 1.0:
        raise NumericalError(f"{asset} {side} tail: ξ̂ = {xi:.3f} ≥ 1, expected shortfall "
                             "undefined (Spec 05 E11)")
    return float(xi), float(beta)


def fit_margins(window: EstimationWindow, spec: MarginSpec | None = None, *,
                on_degenerate: Literal["raise", "exclude"] = "raise") -> MarginModel:
    """Fit one marginal model per asset of a log-return window (Spec 05 §5).

    Thresholds ``a = x_(⌈ζT⌉)``, ``b = x_(⌊(1−ζ)T⌋+1)``; GPD (``loc = 0``) by MLE on
    the strict exceedances beyond each. Loop over ≤ 14 assets × 2 tails (non-temporal).

    Raises
    ------
    InsufficientDataError
        Fewer than ``GPD_MIN_EXCEEDANCES`` exceedances in a tail.
    NumericalError
        ``ξ̂ ≥ 1`` or a failed fit.

    Warns
    -----
    NumericalWarning
        ``ξ̂ ≥ 0.5`` (infinite-variance tail).
    """
    require_log_window(window)
    spec = MarginSpec() if spec is None else spec
    x, assets, _ = degenerate_guard(window, on_degenerate)
    t, n = x.shape
    z = spec.tail_fraction
    srt = np.sort(x, axis=0)
    ja = max(1, math.ceil(z * t - 1e-9))           # 1-based index of the lower threshold
    jb = min(t, math.floor((1.0 - z) * t + 1e-9) + 1)
    if jb <= ja:
        raise InsufficientDataError(f"window of {t} rows too short for tail_fraction {z}")
    params = np.full((6, n), np.nan)
    counts = np.zeros((2, n))
    kx: list[np.ndarray] = []
    kq: list[np.ndarray] = []
    heavy = np.zeros(n, dtype=bool)
    for i, asset in enumerate(assets):  # ≤ 14 assets, non-temporal
        col = srt[:, i]
        if spec.kind == "empirical":
            kx.append(col.copy())
            kq.append((np.arange(1, t + 1) - 0.5) / t)
            params[0, i], params[1, i] = col[0], col[-1]
            continue
        a, b = col[ja - 1], col[jb - 1]
        kx.append(col[ja - 1:jb].copy())
        kq.append(z + (1.0 - 2.0 * z) * np.arange(jb - ja + 1) / (jb - ja))
        low, high = a - col[col < a], col[col > b] - b
        xl, bl = _fit_gpd(low, asset, "lower")
        xu, bu = _fit_gpd(high, asset, "upper")
        params[:, i] = (a, b, xl, bl, xu, bu)
        counts[:, i] = (low.size, high.size)
        if max(xl, xu) >= XI_WARN:
            heavy[i] = True
            warnings.warn(f"{asset}: GPD ξ̂ ≥ {XI_WARN} (infinite-variance tail)",
                          NumericalWarning, stacklevel=2)
    return MarginModel(
        assets=assets, kind=spec.kind, tail_fraction=z, knots_x=tuple(kx), knots_q=tuple(kq),
        a=params[0].copy(), b=params[1].copy(), xi_lower=params[2].copy(),
        beta_lower=params[3].copy(), xi_upper=params[4].copy(), beta_upper=params[5].copy(),
        n_exc_lower=counts[0].copy(), n_exc_upper=counts[1].copy(), heavy_tail=heavy,
    )


def simulate_returns(fit: object, margins: MarginModel, n_paths: int, *,
                     seed: int | np.random.Generator = DEFAULT_SEED) -> FloatArray:
    """``(M, N)`` simulated **log** returns ``F̂⁻¹(U)``, ``U`` from the fitted copula."""
    from quant_os.risk.copulas import ArchimedeanFit, simulate_copula

    if isinstance(fit, ArchimedeanFit):
        raise TypeError("simulate_returns needs a multivariate copula fit")
    if tuple(fit.assets) != margins.assets:  # type: ignore[attr-defined]
        raise ValueError("copula and margins must cover the same assets in the same order")
    return margins.ppf(simulate_copula(fit, n_paths, seed=seed))  # type: ignore[arg-type]
