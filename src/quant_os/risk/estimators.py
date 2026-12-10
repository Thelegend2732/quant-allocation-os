"""Single entry point for every covariance estimator (Spec 04 §3, §9.2).

``estimate_covariance(window, spec)`` composes: degenerate guard (§4) → base
estimator (sample / Ledoit-Wolf / OAS / EWMA, §5) → optional RMT denoising (§6.3)
→ optional detoning (§6.4) → ``ensure_psd`` → ``Covariance`` with diagnostics.
"""

from __future__ import annotations

from typing import Literal

import numpy as np
import numpy.typing as npt

from quant_os.core.constants import VAR_FLOOR
from quant_os.core.errors import DegenerateAssetError, InsufficientDataError
from quant_os.core.numerics import condition_number, ensure_psd
from quant_os.risk.covariance import Covariance, EstimationWindow, cov_to_corr
from quant_os.risk.ewma import ewma_covariance
from quant_os.risk.rmt import detone, rmt_denoise, sorted_eigh
from quant_os.risk.shrinkage import ledoit_wolf, oas
from quant_os.risk.specs import (
    CovarianceSpec,
    EstimatorDiagnostics,
    EWMASpec,
    LedoitWolfSpec,
    OASSpec,
    SampleSpec,
)

FloatArray = npt.NDArray[np.float64]


def effective_rank(eigenvalues: npt.ArrayLike) -> float:
    """``exp(−Σ p_i ln p_i)`` with ``p = λ⁺/Σλ⁺`` (Roy & Vetterli 2007); in ``[1, N]``."""
    lam = np.clip(np.asarray(eigenvalues, dtype=np.float64), 0.0, None)
    total = lam.sum()
    if total <= 0.0:
        return 0.0
    p = lam[lam > 0.0] / total
    return float(np.exp(-(p * np.log(p)).sum()))


def _corr_eigenvalues(cov: FloatArray) -> FloatArray:
    corr, _ = cov_to_corr(cov)
    val, _ = sorted_eigh(corr)
    return val


def _degenerate_guard(
    window: EstimationWindow, on_degenerate: Literal["raise", "exclude"]
) -> tuple[FloatArray, tuple[str, ...], dict[str, str]]:
    """Spec 04 §4: handle constant series before any estimator runs."""
    if on_degenerate not in ("raise", "exclude"):
        raise ValueError(f"on_degenerate must be 'raise' or 'exclude', got {on_degenerate!r}")
    x = window.values
    excluded = dict(window.excluded)
    bad = x.var(axis=0, ddof=1) <= VAR_FLOOR
    if not bad.any():
        return x, window.assets, excluded
    names = tuple(a for a, b in zip(window.assets, bad, strict=True) if b)
    if on_degenerate == "raise":
        raise DegenerateAssetError(f"zero-variance assets: {list(names)}", names)
    excluded.update(dict.fromkeys(names, "zero_variance"))
    keep = ~bad
    if not keep.any():
        raise InsufficientDataError("no asset with positive variance in the window")
    assets = tuple(a for a, k in zip(window.assets, keep, strict=True) if k)
    return np.ascontiguousarray(x[:, keep]), assets, excluded


def _base(x: FloatArray, spec: CovarianceSpec) -> tuple[FloatArray, float, float | None, str | None]:
    """Base estimate in the unbiased scale (Spec 04 §5.5): ``(Σ, T_eff, δ, target)``."""
    t = x.shape[0]
    base = spec.base
    if isinstance(base, SampleSpec):
        centered = x - x.mean(axis=0, keepdims=True)
        return centered.T @ centered / (t - 1), float(t), None, None
    if isinstance(base, LedoitWolfSpec):
        res = ledoit_wolf(x, target=base.target)
        return res.matrix * (t / (t - 1)), float(t), res.shrinkage, res.target
    if isinstance(base, OASSpec):
        res = oas(x, target=base.target)
        return res.matrix * (t / (t - 1)), float(t), res.shrinkage, res.target
    if isinstance(base, EWMASpec):
        ew = ewma_covariance(x, half_life=base.half_life)
        return np.array(ew.matrix), ew.n_eff, None, None
    raise TypeError(f"unsupported base estimator {type(base).__name__}")


def estimate_covariance(
    window: EstimationWindow,
    spec: CovarianceSpec | None = None,
    *,
    on_degenerate: Literal["raise", "exclude"] = "raise",
) -> Covariance:
    """Estimate a covariance on a complete-case window (Spec 04 §3).

    Parameters
    ----------
    window : EstimationWindow
        Output of ``estimation_window`` (simple daily returns, eligible assets only).
    spec : CovarianceSpec, optional
        Estimator configuration. Default: sample covariance — the result is then
        bitwise identical to ``sample_covariance(window)`` (Spec 02 Rev 2).
    on_degenerate : {"raise", "exclude"}
        Policy for series with variance ``<= VAR_FLOOR``, applied **before**
        estimation (Spec 04 §4).

    Returns
    -------
    Covariance
        Daily units, unbiased scale; ``is_singular`` for detoned estimates;
        ``diagnostics`` filled.

    Raises
    ------
    DegenerateAssetError, InsufficientDataError, NumericalError, ValueError
    """
    spec = CovarianceSpec() if spec is None else spec
    if window.kind != "simple":
        raise TypeError("covariance for optimizers requires a simple-return window (Spec 00 §3)")
    x, assets, excluded = _degenerate_guard(window, on_degenerate)
    t, n = x.shape
    sigma_raw, t_eff, delta, target = _base(x, spec)
    plain = spec.denoise is None and spec.detone is None
    singular = False  # True once a detone is actually applied (Rev 2 guard may skip it)

    # The plain path mirrors sample_covariance exactly (ensure_psd with its warning).
    sigma_base = ensure_psd(sigma_raw, warn_condition=plain)
    q = t_eff / n
    eig_base = _corr_eigenvalues(sigma_base)
    fit_kw: dict[str, object] = {}
    sigma = sigma_base
    if not plain:
        corr, sd = cov_to_corr(sigma_base)
        if spec.denoise is not None:
            dn = rmt_denoise(corr, q, method=spec.denoise.method,
                             mp_fit=spec.denoise.mp_fit, alpha=spec.denoise.alpha)
            corr = np.array(dn.corr)
            fit_kw = {
                "n_factors": dn.n_factors,
                "rmt_skipped": dn.skipped,
                "mp_sigma2": None if dn.fit is None else dn.fit.sigma2,
                "lambda_minus": None if dn.fit is None else dn.fit.lambda_minus,
                "lambda_plus": None if dn.fit is None else dn.fit.lambda_plus,
                "solver_status": None if dn.fit is None else dn.fit.status,
                "mp_certified": None if dn.fit is None or dn.fit.method != "kde" else dn.fit.certified,
            }
        if spec.detone is not None:
            k = fit_kw.get("n_factors") if spec.denoise is not None else None
            dt_res = detone(corr, n_markets=spec.detone.n_markets,
                            n_factors=k if isinstance(k, int) else None)
            corr = np.array(dt_res.corr)
            singular = dt_res.skipped is None
            fit_kw["detone_skipped"] = dt_res.skipped
        sigma = ensure_psd(corr * np.outer(sd, sd), warn_condition=not singular)

    eig_final = _corr_eigenvalues(sigma)
    diagnostics = EstimatorDiagnostics(
        n_obs=t,
        n_eff=t_eff,
        q=q,
        shrinkage=delta,
        target=target,
        eigenvalues_base=eig_base,
        eigenvalues_final=eig_final,
        condition_base=condition_number(sigma_base),
        condition_final=condition_number(sigma),
        effective_rank=effective_rank(eig_final),
        **fit_kw,  # type: ignore[arg-type]
    )
    return Covariance(
        matrix=sigma,
        assets=assets,
        n_obs=t,
        estimator=spec.label(),
        universe=window.universe,
        excluded=excluded,
        end=window.end,
        spec=spec,
        is_singular=singular,
        diagnostics=diagnostics,
    )
