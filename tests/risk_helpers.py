"""Shared builders for Spec 04 tests: synthetic windows/panels and the estimator catalogue."""

from __future__ import annotations

import datetime as dt

import numpy as np

from quant_os.data.models import ReturnPanel
from quant_os.risk import (
    CovarianceSpec,
    DenoiseSpec,
    DetoneSpec,
    EstimationWindow,
    EWMASpec,
    LedoitWolfSpec,
    OASSpec,
)

END = dt.date(2021, 12, 31)

SHRINK_SPECS: dict[str, CovarianceSpec] = {
    "lw_identity": CovarianceSpec(base=LedoitWolfSpec(target="identity")),
    "lw_diagonal": CovarianceSpec(base=LedoitWolfSpec(target="diagonal")),
    "lw_cc": CovarianceSpec(base=LedoitWolfSpec(target="constant_correlation")),
    "oas_identity": CovarianceSpec(base=OASSpec(target="identity")),
    "oas_diagonal": CovarianceSpec(base=OASSpec(target="diagonal")),
}
BASE_SPECS: dict[str, CovarianceSpec] = {
    "sample": CovarianceSpec(),
    **SHRINK_SPECS,
    "ewma": CovarianceSpec(base=EWMASpec()),
}
RMT_SPECS: dict[str, CovarianceSpec] = {
    "lw_cc+denoise": CovarianceSpec(base=LedoitWolfSpec(), denoise=DenoiseSpec()),
    "sample+denoise_laloux": CovarianceSpec(denoise=DenoiseSpec(mp_fit="laloux")),
    "sample+targeted": CovarianceSpec(
        denoise=DenoiseSpec(method="targeted_shrinkage", mp_fit="laloux", alpha=0.5)
    ),
    "ewma+denoise": CovarianceSpec(base=EWMASpec(), denoise=DenoiseSpec(mp_fit="laloux")),
    "lw_cc+denoise+detone": CovarianceSpec(
        base=LedoitWolfSpec(), denoise=DenoiseSpec(), detone=DetoneSpec()
    ),
    "sample+detone": CovarianceSpec(detone=DetoneSpec()),
}
ALL_SPECS: dict[str, CovarianceSpec] = {**BASE_SPECS, **RMT_SPECS}
# Per-asset scale equivariant estimators (Spec 04 P6 as corrected by Rev 1 R1): the
# identity targets and LW constant-correlation (whose δ is computed in raw units) are not,
# and neither is any RMT stage built on top of them.
NOT_PER_ASSET_EQUIVARIANT = {"lw_identity", "oas_identity", "lw_cc"}
PER_ASSET_EQUIVARIANT = {
    k for k in ALL_SPECS if k not in NOT_PER_ASSET_EQUIVARIANT and not k.startswith("lw_cc")
}
VARIANCE_PRESERVING = {"sample", "lw_diagonal", "lw_cc", "oas_diagonal"} | {
    k for k in RMT_SPECS if k.startswith(("sample", "lw_cc"))
}


def assets(n: int) -> tuple[str, ...]:
    return tuple(f"A{i:02d}" for i in range(n))


def factor_returns(t: int, n: int, seed: int = 42, *, k: int = 2, heavy: bool = False) -> np.ndarray:
    """``T × N`` returns with ``k`` common factors and heterogeneous volatilities."""
    rng = np.random.default_rng(seed)
    shocks = rng.standard_t(4, size=(t, k + n)) if heavy else rng.standard_normal((t, k + n))
    load = rng.normal(0.0, 1.0, size=(k, n))
    x = shocks[:, :k] @ load + shocks[:, k:]
    vols = 0.002 * 10 ** rng.uniform(0.0, 1.0, n)  # 0.2%–2% daily
    return x / x.std(axis=0) * vols


def make_window(x: np.ndarray, names: tuple[str, ...] | None = None) -> EstimationWindow:
    t, n = x.shape
    names = assets(n) if names is None else names
    dates = (np.datetime64("2020-01-01") + np.arange(t).astype("timedelta64[D]")).astype(
        "datetime64[D]"
    )
    return EstimationWindow(
        values=np.ascontiguousarray(x, dtype=np.float64), dates=dates, assets=names,
        universe=names, excluded={}, end=END, length=t,
    )


def make_panel(values: np.ndarray, names: tuple[str, ...]) -> ReturnPanel:
    t = values.shape[0]
    dates = (np.datetime64("2020-01-01") + np.arange(t).astype("timedelta64[D]")).astype(
        "datetime64[D]"
    )
    return ReturnPanel(dates=dates, columns=names, values=np.array(values, dtype=np.float64),
                       kind="simple")


def min_eig(m: np.ndarray) -> float:
    return float(np.linalg.eigvalsh((m + m.T) / 2)[0])
