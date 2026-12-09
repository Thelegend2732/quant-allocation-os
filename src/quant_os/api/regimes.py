"""Point-in-time regime entry points (Spec 08 §11). I/O at the edge; the math is pure.

Every regime output at ``t`` loads macro rows known at ``κ(t)`` (censored, Spec 03 Rev 3
R8) and returns known at the close of ``t``. In realtime mode the feature matrix at an
earlier date equals the prefix of the one built at a later ``as_of`` (Spec 08 §5.3,
test F6), so histories build features once and slice prefixes.
"""

from __future__ import annotations

import datetime as dt
import warnings
from collections.abc import Sequence
from typing import Any

import numpy as np
import polars as pl

from quant_os.core.constants import REGIME_FEATURE_START
from quant_os.core.errors import InsufficientDataError
from quant_os.data.calendar import nyse_sessions
from quant_os.data.loaders import load_macro_rows, load_returns, load_risk_free
from quant_os.data.settings import Settings
from quant_os.regimes.features import SOURCE_SERIES, build_features, regime_dates_from_calendar
from quant_os.regimes.models import (
    FeatureMatrix,
    HMMParams,
    RegimeContext,
    RegimeHistory,
    RegimeMoments,
    RegimeSpec,
    RegimeState,
)
from quant_os.regimes.state import moments_for_state, regime_state
from quant_os.risk.covariance import Covariance

MOMENTS_FIRST_DATE = dt.date(2005, 1, 3)  # first session of the return panel (Spec 01)


def _extended_calendar(calendar: pl.Series, as_of: dt.date) -> pl.Series:
    """DB sessions plus the exchange calendar past ``as_of`` (to recognize a partial month)."""
    last = calendar.max()
    first = min(as_of, last) + dt.timedelta(days=1) if last is not None else as_of  # type: ignore[operator]
    tail = nyse_sessions(first, as_of + dt.timedelta(days=40))
    return pl.concat([calendar.cast(pl.Date), tail.cast(pl.Date)]).unique().sort()


def regime_features(as_of: dt.date, spec: RegimeSpec = RegimeSpec(), *,
                    settings: Settings | None = None) -> FeatureMatrix:
    """PIT feature matrix at ``as_of`` (Spec 08 §5): rows at every month-end since 1991-01."""
    settings = settings or Settings()
    rows, staleness, calendar = load_macro_rows(SOURCE_SERIES, as_of=as_of, settings=settings)
    cal = _extended_calendar(calendar, as_of)
    taus, partial = regime_dates_from_calendar(cal, REGIME_FEATURE_START, as_of)
    if not taus:
        raise InsufficientDataError(f"no regime date between {REGIME_FEATURE_START} and {as_of}")
    spy = None
    if spec.features.name == "macro_market_v1+spy":
        panel = load_returns(["SPY"], MOMENTS_FIRST_DATE, as_of, kind="log", as_of=as_of, settings=settings)
        spy = (panel.dates, panel.values[:, 0])
    return build_features(rows, cal, staleness, taus, spec.features, as_of=as_of, partial_last=partial, spy=spy)


def regime(as_of: dt.date, spec: RegimeSpec = RegimeSpec(), *, settings: Settings | None = None,
           warm_start: HMMParams | None = None) -> RegimeState:
    """Regime state at ``as_of``: fit on every feature row known at ``as_of``, filtered output."""
    return regime_state(regime_features(as_of, spec, settings=settings), spec, warm_start=warm_start)


def regime_history(start: dt.date, end: dt.date, spec: RegimeSpec = RegimeSpec(), *,
                   settings: Settings | None = None, features: FeatureMatrix | None = None,
                   keep_states: bool = True, quiet: bool = True) -> RegimeHistory:
    """PIT regime path at every month-end in ``[start, end]`` (Spec 08 §6.6, I2).

    Row ``j`` refits on the features known at ``τ_j`` (monthly, or yearly for
    ``refit="annual"``), warm-started at the previous fit (itself PIT). Realtime mode
    slices one feature build (F6); vintage mode rebuilds features at every date.
    """
    settings = settings or Settings()
    fm_all = features if features is not None else (
        regime_features(end, spec, settings=settings) if spec.features.mode == "realtime" else None)
    if fm_all is not None:
        cand = fm_all.dates[(fm_all.dates >= np.datetime64(start, "D")) & (fm_all.dates <= np.datetime64(end, "D"))]
        dates = [d.astype(dt.date) for d in cand]
        if dates and fm_all.partial_last and dates[-1] == fm_all.dates[-1].astype(dt.date):
            dates = dates[:-1]  # month-end decision dates only
    else:
        from quant_os.api.hrp import month_end_sessions

        dates = month_end_sessions(start, end)
    if not dates:
        raise ValueError(f"no month-end between {start} and {end}")
    states: list[RegimeState] = []
    prev: HMMParams | None = None
    # Loop over monthly regime dates (≈ 12/year): each refit is an EM on data known then.
    for t in dates:
        if fm_all is not None:
            n = int(np.searchsorted(fm_all.dates, np.datetime64(t, "D"), side="right"))
            fm = fm_all.prefix(n, as_of=t)
        else:
            fm = regime_features(t, spec, settings=settings)
        reuse = prev if (spec.hmm.refit == "annual" and prev is not None and states
                         and states[-1].as_of.year == t.year and prev.features == _usable(fm, prev)) else None
        try:
            with warnings.catch_warnings():
                if quiet:
                    warnings.simplefilter("ignore")
                st = regime_state(fm, spec, warm_start=prev, params=reuse)
        except InsufficientDataError:
            if states:
                raise
            continue
        states.append(st)
        prev = st.params
    if not states:
        raise InsufficientDataError("regime model unavailable at every date")
    return RegimeHistory(
        dates=np.array([s.as_of for s in states], dtype="datetime64[D]"),
        filtered=np.vstack([s.filtered for s in states]), predicted=np.vstack([s.predicted for s in states]),
        loglik=np.array([s.params.loglik for s in states]),
        label_flips=np.array([s.label_flip for s in states]), n_iter=np.array([s.params.n_iter for s in states]),
        converged=np.array([s.params.converged for s in states]), refit=np.array([s.refit for s in states]),
        states=tuple(states) if keep_states else ())


def _usable(fm: FeatureMatrix, prev: HMMParams) -> tuple[str, ...]:
    return tuple(c for c in prev.features if c in fm.columns)


def regime_window(assets: Sequence[str], as_of: dt.date, settings: Settings
                  ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Complete-case regime window (§7.1): sessions, simple returns, daily ``r_f`` known then.

    Starts at the latest first-valid session of ``assets``; rows with any missing return
    after that are dropped (complete case).
    """
    panel = load_returns(list(assets), MOMENTS_FIRST_DATE, as_of, kind="simple", as_of=as_of, settings=settings)
    v = panel.values
    ok = np.isfinite(v)
    if not ok.any(axis=0).all():
        raise InsufficientDataError("an eligible asset has no return in the regime window")
    first = int(np.max(np.argmax(ok, axis=0)))
    keep = ok[first:].all(axis=1)
    d = panel.dates[first:][keep].astype("datetime64[D]")
    r = v[first:][keep]
    rf = load_risk_free(d[0].astype(dt.date), as_of, as_of=as_of, settings=settings)
    rfs = pl.DataFrame({"date": rf.dates.astype("datetime64[D]"), "rf": rf.values}).with_columns(
        pl.col("rf").fill_nan(None).forward_fill().backward_fill())
    rmap = pl.DataFrame({"date": d}).join(rfs, on="date", how="left").with_columns(
        pl.col("rf").forward_fill().backward_fill())
    rfv = rmap["rf"].fill_null(0.0).to_numpy()
    return d, r, rfv


def regime_context(cov: Covariance, as_of: dt.date, spec: RegimeSpec = RegimeSpec(), *,
                   settings: Settings | None = None, state: RegimeState | None = None,
                   cov_mode: str = "mixture") -> RegimeContext:
    """Regime state + moments on ``cov.assets`` at ``as_of`` (Spec 08 §7, §8.1)."""
    settings = settings or Settings()
    st = state if state is not None else regime(as_of, spec, settings=settings)
    if st.as_of != as_of:
        raise ValueError(f"regime state at {st.as_of} used for a decision at {as_of}")
    d, r, rf = regime_window(cov.assets, as_of, settings)
    mom = moments_for_state(st, d, r, rf, tuple(cov.assets), spec)
    return RegimeContext(state=st, moments=mom, cov_mode=cov_mode, label=spec.label())  # type: ignore[arg-type]


def mixture_covariance(cov: Covariance, moments: RegimeMoments, label: str) -> Covariance:
    """``Covariance`` carrying ``Σ_mix`` on the eligible assets (Spec 06 Rev 3 R1)."""
    return Covariance(matrix=np.array(moments.cov_mix), assets=moments.assets, n_obs=moments.n_obs,
                      estimator=label.replace("regime[", "regime_mixture["), universe=cov.universe,
                      excluded=dict(cov.excluded), end=cov.end)


def regime_summary(state: RegimeState) -> dict[str, Any]:
    p = state.params
    return {"as_of": state.as_of, "filtered": state.filtered.round(4).tolist(),
            "predicted": state.predicted.round(4).tolist(), "stress_scores": p.stress_scores.round(3).tolist(),
            "durations_m": p.expected_durations().round(1).tolist(), "loglik": p.loglik,
            "converged": p.converged, "features_missing_at_t": [
                c for c, o in zip(state.features.columns, state.observed_mask_t, strict=True) if not o]}
