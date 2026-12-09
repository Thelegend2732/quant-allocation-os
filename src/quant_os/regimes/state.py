"""Regime state at a decision date and regime moment weights (Spec 08 §6.6, §7.2). Pure."""

from __future__ import annotations

import datetime as dt

import numpy as np
import numpy.typing as npt
import polars as pl

from quant_os.core.errors import InsufficientDataError
from quant_os.regimes.hmm import fit_hmm, hmm_filter, label_flip, used_columns
from quant_os.regimes.models import FeatureMatrix, HMMParams, RegimeMoments, RegimeSpec, RegimeState
from quant_os.regimes.moments import regime_moments

FloatArray = npt.NDArray[np.float64]


def regime_state(features: FeatureMatrix, spec: RegimeSpec, *, warm_start: HMMParams | None = None,
                 params: HMMParams | None = None) -> RegimeState:
    """Fit (or reuse ``params``) and filter; outward signal is filtered / predicted only.

    ``q_{t+h|t} = (Aᵀ)^h p_{t|t}``. ``filtered_path`` is the in-sample filtered path under
    the fit at ``features.as_of`` (moment weights, §7.2); smoothed output is never stored.
    """
    refit = params is None
    p = fit_hmm(features, spec.hmm, warm_start=warm_start) if params is None else params
    x = used_columns(features, p)
    fr = hmm_filter(x, p)
    filt = fr.filtered[-1]
    pred = filt @ np.linalg.matrix_power(p.transmat, spec.horizon)
    pred = pred / pred.sum()
    return RegimeState(
        as_of=features.as_of, params=p, features=features, filtered=filt, predicted=pred,
        horizon=spec.horizon, filtered_path=fr.filtered, loglik_path=fr.loglik,
        observed_mask_t=np.isfinite(features.values[-1]),
        label_flip=label_flip(warm_start, p) if refit else False, refit=refit, label=spec.label())


def session_weights(state: RegimeState, sessions: npt.ArrayLike) -> FloatArray:
    """``w_{d,k} = p_{j(d)|j(d)}``: filtered probability of each session's month (§7.2)."""
    d = np.asarray(sessions).astype("datetime64[D]")
    if (d > np.datetime64(state.as_of, "D")).any():
        raise ValueError("sessions after the regime state's as_of")
    months = pl.Series(d).dt.truncate("1mo").to_numpy().astype("datetime64[D]")
    fmonths = pl.Series(state.features.dates).dt.truncate("1mo").to_numpy().astype("datetime64[D]")
    idx = np.searchsorted(fmonths, months)
    ok = (idx < fmonths.shape[0]) & (fmonths[np.minimum(idx, fmonths.shape[0] - 1)] == months)
    if not ok.all():
        raise InsufficientDataError("regime path does not cover every session of the window")
    return np.asarray(state.filtered_path[idx], dtype=np.float64)


def moments_for_state(state: RegimeState, sessions: npt.ArrayLike, returns: npt.ArrayLike,
                      rf: npt.ArrayLike, assets: tuple[str, ...], spec: RegimeSpec) -> RegimeMoments:
    """Regime moments on a complete-case window with the state's filtered weights (§7)."""
    d = np.asarray(sessions).astype("datetime64[D]")
    r = np.asarray(returns, dtype=np.float64)
    if r.shape[0] < spec.moments.min_obs:
        raise InsufficientDataError(f"regime window has {r.shape[0]} sessions, needs >= "
                                    f"{spec.moments.min_obs}")
    if isinstance(spec.moments.window, int):
        d, r, rf = d[-spec.moments.window:], r[-spec.moments.window:], np.asarray(rf)[-spec.moments.window:]
    w = session_weights(state, d)
    return regime_moments(r, rf, w, state.predicted, assets=assets, prior_obs=spec.moments.prior_obs,
                          as_of=state.as_of, window_start=d[0].astype(dt.date), window_end=d[-1].astype(dt.date),
                          label=spec.label())
