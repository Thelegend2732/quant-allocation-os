"""Point-in-time allocation entry points (Spec 06 §10, Spec 07 §11). I/O happens here, not in the math.

Every decision at ``t`` loads data with ``as_of=t`` (strict PIT, Spec 02 Q8). The
covariance window is loaded exactly as ``hrp_allocation`` does, so HRP through this
API is bitwise identical to Phase 0–2 (Spec 06 I3). Turnover is measured against the
previous decision drifted by realized returns from its execution session (close of
``t_{k−1}+1``, Spec 00 §4.4) to the close of ``t_k`` (Spec 06 §5.5).
"""

from __future__ import annotations

import datetime as dt
import warnings
from collections.abc import Mapping, Sequence
from typing import Any, Literal

import numpy as np
import polars as pl

from quant_os.api.hrp import _db_sessions, month_end_sessions
from quant_os.api.regimes import mixture_covariance, regime_context, regime_history
from quant_os.api.risk import _future_block
from quant_os.core.constants import (
    DEFAULT_EWMA_HALF_LIFE,
    MACRO_Z_WINDOW,
    MOMENTUM_LOOKBACK,
    DEFAULT_COV_WINDOW,
    DEFAULT_SCENARIO_WINDOW,
    DEFAULT_SEED,
    EVAL_HORIZON,
    OPT_SCENARIO_PATHS,
)
from quant_os.core.errors import InsufficientDataError
from quant_os.core.returns import log_to_simple
from quant_os.data.calendar import shift_sessions
from quant_os.data.loaders import load_macro, load_returns, load_risk_free
from quant_os.data.registry import load_asset_registry
from quant_os.data.settings import Settings
from quant_os.optimizers.base import (
    AllocationHistory,
    AllocationResult,
    OptimizationInputs,
    OptimizerSpec,
    ScenarioSet,
)
from quant_os.optimizers.black_litterman import (
    BlackLittermanSpec,
    EquilibriumSpec,
    HistoricalMeanSpec,
    build_return_model,
)
from quant_os.optimizers.constraints import ConstraintSet, drift_weights
from quant_os.optimizers.return_model import ReturnModel
from quant_os.optimizers.views import (
    MACRO_SIGNALS,
    Inactive,
    SignalViewSpec,
    ViewCandidate,
    active_views,
    load_view_file,
    macro_carry_view,
    momentum_view,
    regime_tilt_views,
    static_candidate,
)
from quant_os.optimizers.engine import allocate
from quant_os.optimizers.policies import RegimeBlendPolicy, regime_blend, state_inputs, vol_target_overlay
from quant_os.regimes.models import RegimeHistory, RegimeSpec, RegimeState
from quant_os.risk.covariance import Covariance
from quant_os.risk.ewma import ewma_covariance
from quant_os.risk.copulas import CopulaSpec, fit_copula
from quant_os.risk.covariance import cov_to_corr, estimation_window
from quant_os.risk.dependence import pseudo_observations
from quant_os.risk.estimators import estimate_covariance
from quant_os.risk.evaluation import realized_volatility
from quant_os.risk.margins import fit_margins, simulate_returns
from quant_os.risk.specs import CovarianceSpec

ScenarioSource = Literal["none", "historical", "copula", "regime_mc"]  # regime_mc: Spec 06 Rev 4 R3
AnyReturnSpec = HistoricalMeanSpec | EquilibriumSpec | BlackLittermanSpec
RF_LOOKBACK = 30  # sessions searched back for the latest known T-bill rate


def risk_free_at(t: dt.date, settings: Settings, sessions: Any) -> float:
    """Latest daily ``r_f`` known at the close of ``t`` (DTB3, Spec 00 §3; Spec 07 E13)."""
    rf = load_risk_free(shift_sessions(sessions, t, RF_LOOKBACK), t, as_of=t, settings=settings)
    ok = np.isfinite(rf.values)
    if not ok.any():
        raise InsufficientDataError(f"no risk-free rate known at {t}")
    return float(rf.values[ok][-1])


def _signal_candidates(views: Sequence[Any], t: dt.date, assets: tuple[str, ...],
                       classes: dict[str, str], settings: Settings, sessions: Any,
                       regime_ctx: Any = None) -> list[ViewCandidate | Inactive]:
    """Resolve active static and signal views at ``t`` from PIT data (Spec 07 §6.1–6.2)."""
    out: list[ViewCandidate | Inactive] = []
    for v in active_views(views, t):  # a handful of views (non-temporal)
        if not isinstance(v, SignalViewSpec):
            out.append(static_candidate(v))
            continue
        if v.signal == "regime_tilt":  # Spec 07 Rev 2 R11
            moments = None if regime_ctx is None else regime_ctx.moments
            if moments is not None and moments.assets != assets:
                raise ValueError("regime moments must be on the covariance's eligible assets")
            out.extend(regime_tilt_views(v, moments, classes))
            continue
        if v.signal == "momentum_xs":
            lookback = int(v.params.get("lookback", MOMENTUM_LOOKBACK))
            panel = load_returns(assets, shift_sessions(sessions, t, lookback - 1), t, kind="log",
                                 as_of=t, settings=settings)
            out.append(momentum_view(v, panel.values, assets, classes))
            continue
        series = MACRO_SIGNALS[v.signal][0]
        window = int(v.params.get("window", MACRO_Z_WINDOW))
        try:
            mp = load_macro([series], shift_sessions(sessions, t, window - 1), t, as_of=t,
                            mode="vintage", settings=settings)
        except (FileNotFoundError, InsufficientDataError):
            out.append(Inactive(v.name, "signal_data_unavailable"))
            continue
        out.append(macro_carry_view(v, mp.values[:, 0]))
    return out


def return_model(
    assets: Sequence[str],
    as_of: dt.date,
    spec: AnyReturnSpec,
    *,
    cov: Any,
    settings: Settings | None = None,
    sessions: Any = None,
    regime_ctx: Any = None,
) -> ReturnModel:
    """PIT ``ReturnModel`` at the close of ``as_of`` on ``cov.assets`` (Spec 07 §3, §11).

    Loads ``r_f`` (DTB3 as known at ``t``), the 756-session window (historical), signal
    inputs (log returns, macro vintages) and view files; the math is pure.
    """
    settings = settings or Settings()
    sessions = _db_sessions(settings) if sessions is None else sessions
    rf = risk_free_at(as_of, settings, sessions)
    if isinstance(spec, HistoricalMeanSpec):
        lo = shift_sessions(sessions, as_of, spec.window - 1)
        panel = load_returns(assets, lo, as_of, kind="simple", as_of=as_of, settings=settings)
        win = estimation_window(panel, as_of, spec.window)
        if not set(cov.assets) <= set(win.assets):
            raise InsufficientDataError(
                f"historical mean window lacks {sorted(set(cov.assets) - set(win.assets))}")
        rfs = load_risk_free(lo, as_of, as_of=as_of, settings=settings).values
        rf_mean = float(np.nanmean(rfs)) if np.isfinite(rfs).any() else rf
        pos = {a: i for i, a in enumerate(win.assets)}
        mu = win.values.mean(axis=0)[[pos[a] for a in cov.assets]] - rf_mean
        return build_return_model(spec, cov, rf, historical_mu_excess=mu, as_of=as_of)
    cands: list[ViewCandidate | Inactive] = []
    if isinstance(spec, BlackLittermanSpec):
        views = list(spec.views)
        if spec.views_file is not None:
            views += list(load_view_file(spec.views_file))
        cands = _signal_candidates(views, as_of, tuple(cov.assets), asset_class_map(cov.assets),
                                   settings, sessions, regime_ctx)
    return build_return_model(spec, cov, rf, candidates=cands, as_of=as_of)


def asset_class_map(assets: Sequence[str]) -> dict[str, str]:
    """``asset → asset_class`` from the versioned registry (Spec 01 §4.1)."""
    reg = load_asset_registry()
    m = dict(zip(reg["asset_id"].to_list(), reg["asset_class"].to_list(), strict=True))
    return {a: m[a] for a in assets if a in m}


def _scenarios(assets: Sequence[str], t: dt.date, source: ScenarioSource, window: int,
               settings: Settings, sessions: Any, n_paths: int, seed: int,
               on_degenerate: Literal["raise", "exclude"]) -> ScenarioSet | None:
    if source == "none":
        return None
    if source == "regime_mc":  # Spec 06 Rev 4 R3 (opt-in): Spec 09 FHS scenarios, equally weighted
        from quant_os.api.stress import regime_mc_scenarios

        return regime_mc_scenarios(t, tuple(assets), n_paths=n_paths, seed=seed, settings=settings)
    lo = shift_sessions(sessions, t, window - 1)
    if source == "historical":
        panel = load_returns(assets, lo, t, kind="simple", as_of=t, settings=settings)
        win = estimation_window(panel, t, window)
        return ScenarioSet(values=win.values, assets=win.assets, kind="historical", end=t)
    panel = load_returns(assets, lo, t, kind="log", as_of=t, settings=settings)
    win = estimation_window(panel, t, window, kind="log")
    fit = fit_copula(pseudo_observations(win, on_degenerate=on_degenerate), CopulaSpec())
    margins = fit_margins(win, on_degenerate=on_degenerate)
    sim = log_to_simple(simulate_returns(fit, margins, n_paths, seed=seed))
    return ScenarioSet(values=sim, assets=fit.assets, kind="copula", n_obs=win.values.shape[0],
                       seed=seed, end=t)


def optimization_inputs(
    assets: Sequence[str],
    as_of: dt.date,
    *,
    window: int = DEFAULT_COV_WINDOW,
    estimator: CovarianceSpec | None = None,
    cluster_estimator: CovarianceSpec | None = None,
    scenarios: ScenarioSource = "historical",
    scenario_window: int = DEFAULT_SCENARIO_WINDOW,
    scenarios_required: bool = False,
    n_paths: int = OPT_SCENARIO_PATHS,
    seed: int = DEFAULT_SEED,
    w_prev: np.ndarray | None = None,
    mu: Literal["historical"] | AnyReturnSpec | None = None,
    returns_required: bool = True,
    on_degenerate: Literal["raise", "exclude"] = "raise",
    settings: Settings | None = None,
    sessions: Any = None,
    regime: RegimeSpec | None = None,
    regime_cov: Literal["mixture", "none"] = "mixture",
    regime_required: bool = True,
    regime_state: RegimeState | None = None,
) -> OptimizationInputs:
    """Build ``OptimizationInputs`` at the close of ``as_of`` (Spec 06 §4.1–4.2).

    Without enough history for the scenario window, ``scenarios`` is ``None`` unless
    ``scenarios_required`` (then ``InsufficientDataError``). ``mu="historical"`` adds the
    mean daily simple return of the scenario window (illustrative frontier only, Q11).
    A ``ReturnModelSpec`` (Spec 06 Rev 2 R4) builds a PIT ``ReturnModel``: ``inputs.returns``
    and ``inputs.mu = μ^ex + r_f``. Without enough data for it, ``InsufficientDataError``
    unless ``returns_required=False`` (then both stay ``None``).

    ``regime`` (Spec 06 Rev 3 R1–R2) attaches a ``RegimeContext`` built on the window's
    eligible assets; with ``regime_cov="mixture"`` the covariance becomes ``Σ_mix`` (and
    the return model is built on it). ``regime_state`` reuses a state already fitted at
    ``as_of`` (histories share one per date). Without enough data: ``regime_required``
    raises, else the unconditional inputs are returned with a ``RegimeUnavailable`` warning.
    """
    settings = settings or Settings()
    sessions = _db_sessions(settings) if sessions is None else sessions
    start = shift_sessions(sessions, as_of, window - 1)
    panel = load_returns(assets, start, as_of, kind="simple", as_of=as_of, settings=settings)
    win = estimation_window(panel, as_of, window)
    cov = estimate_covariance(win, estimator, on_degenerate=on_degenerate)
    ctx = None
    if regime is not None:
        try:
            ctx = regime_context(cov, as_of, regime, settings=settings, state=regime_state,
                                 cov_mode=regime_cov)
        except InsufficientDataError as exc:
            if regime_required:
                raise
            warnings.warn(f"regime_unavailable at {as_of}: {exc}", RuntimeWarning, stacklevel=2)
        if ctx is not None and regime_cov == "mixture":
            cov = mixture_covariance(cov, ctx.moments, ctx.label)
    cc = None
    if cluster_estimator is not None:
        cc = cov_to_corr(estimate_covariance(win, cluster_estimator,
                                             on_degenerate=on_degenerate).matrix)[0]
    try:
        scen = _scenarios(assets, as_of, scenarios, scenario_window, settings, sessions,
                          n_paths, seed, on_degenerate)
    except InsufficientDataError:
        if scenarios_required:
            raise
        scen = None
    mu_vec = None
    rm = None
    if mu == "historical":
        if scen is not None and scen.kind == "historical":
            pos = {a: i for i, a in enumerate(scen.assets)}
            if set(cov.assets) <= set(pos):
                mu_vec = scen.values.mean(axis=0)[[pos[a] for a in cov.assets]]
    elif mu is not None:
        try:
            rm = return_model(assets, as_of, mu, cov=cov, settings=settings, sessions=sessions,
                              regime_ctx=ctx)
            mu_vec = rm.mu_total
        except InsufficientDataError:
            if returns_required:
                raise
    return OptimizationInputs(
        as_of=as_of, universe=tuple(assets), cov=cov, clustering_corr=cc, scenarios=scen,
        mu=mu_vec, asset_classes=asset_class_map(assets), w_prev=w_prev,
        excluded=dict(win.excluded), returns=rm, regime=ctx,
    )


def _ewma_forecast(assets: Sequence[str], t: dt.date, settings: Settings, sessions: Any,
                   window: int = DEFAULT_COV_WINDOW) -> Covariance:
    """EWMA forecast covariance (``h = DEFAULT_EWMA_HALF_LIFE``) for the overlay (§9.2)."""
    panel = load_returns(assets, shift_sessions(sessions, t, window - 1), t, kind="simple", as_of=t,
                         settings=settings)
    win = estimation_window(panel, t, window)
    e = ewma_covariance(win.values, half_life=DEFAULT_EWMA_HALF_LIFE)
    return Covariance(matrix=np.asarray(e.matrix, dtype=np.float64), assets=win.assets,
                      n_obs=win.values.shape[0], estimator=f"ewma{DEFAULT_EWMA_HALF_LIFE:g}", end=t)


def apply_policy(inputs: OptimizationInputs, spec: OptimizerSpec, constraints: ConstraintSet | None,
                 policy: Any, *, settings: Settings, sessions: Any,
                 return_spec: AnyReturnSpec | None = None) -> AllocationResult:
    """Run ``spec`` under a dynamic policy (Spec 08 §9) on PIT ``inputs``."""
    cs = ConstraintSet() if constraints is None else constraints
    if policy is None:
        return allocate(inputs, spec, cs)
    t = inputs.as_of
    assert t is not None
    if isinstance(policy, RegimeBlendPolicy):
        per = state_inputs(inputs)
        if spec.needs_returns:
            if return_spec is None:
                raise ValueError(f"{spec.label()} under regime_blend needs a return model spec")
            per = [inp.model_copy(update={"returns": (rm := return_model(
                inputs.universe, t, return_spec, cov=inp.cov, settings=settings, sessions=sessions,
                regime_ctx=inputs.regime)), "mu": rm.mu_total}) for inp in per]  # K ≤ 6 states
        return regime_blend(inputs, spec, cs, policy, per_state=per)
    risky = allocate(inputs, spec, cs.model_copy(update={"max_turnover": None}))
    if policy.forecast == "regime_mixture" and inputs.regime is not None:
        m = inputs.regime.moments
        cov_f = Covariance(matrix=np.array(m.cov_mix), assets=m.assets, n_obs=m.n_obs,
                           estimator="regime_mixture", end=t)
    else:
        cov_f = _ewma_forecast(inputs.universe, t, settings, sessions)
    return vol_target_overlay(risky, inputs, cov_f, policy, cs, spec=spec)


def allocation(assets: Sequence[str], as_of: dt.date, spec: OptimizerSpec,
               constraints: ConstraintSet | None = None, *, policy: Any = None,
               **input_kwargs: Any) -> AllocationResult:
    """One PIT allocation (Spec 06 §10), optionally under a dynamic policy (Spec 08 §9)."""
    kw = dict(input_kwargs)
    kw.setdefault("scenarios_required", spec.needs_scenarios)
    settings = kw.pop("settings", None) or Settings()
    sessions = kw.pop("sessions", None)
    sessions = _db_sessions(settings) if sessions is None else sessions
    inputs = optimization_inputs(assets, as_of, settings=settings, sessions=sessions, **kw)
    mu = kw.get("mu")
    return apply_policy(inputs, spec, constraints, policy, settings=settings, sessions=sessions,
                        return_spec=None if mu in (None, "historical") else mu)


def growth_since(assets: Sequence[str], decided: dt.date, t: dt.date, settings: Settings,
                 sessions: Any) -> np.ndarray:
    """Cumulative simple return per asset from the execution close (``decided``+1 session)
    to the close of ``t``, using only data known at ``t`` (Spec 06 §5.5)."""
    arr = sessions.to_numpy()
    i = int(np.searchsorted(arr, np.datetime64(decided, "D"), side="right"))  # index of decided+1
    if i + 1 >= arr.shape[0]:
        return np.zeros(len(assets))
    first = sessions[i + 1]  # returns after the execution close
    if first > t:
        return np.zeros(len(assets))
    panel = load_returns(assets, first, t, kind="simple", as_of=t, settings=settings)
    return np.prod(1.0 + np.nan_to_num(panel.values, nan=0.0), axis=0) - 1.0


def allocation_histories(
    assets: Sequence[str],
    start: dt.date,
    end: dt.date,
    specs: Mapping[str, OptimizerSpec],
    presets: Mapping[str, ConstraintSet],
    *,
    rebalance: Literal["M"] = "M",
    settings: Settings | None = None,
    quiet: bool = True,
    return_model: AnyReturnSpec | None = None,
    regime: RegimeSpec | None = None,
    policy: Any = None,
    regime_history_: RegimeHistory | None = None,
    **input_kwargs: Any,
) -> dict[tuple[str, str], AllocationHistory]:
    """Histories for every ``spec × preset`` on shared PIT inputs (Spec 06 §10, Rev 1).

    Scenario allocators start at the first month-end whose scenario window is complete;
    Σ-only allocators must have a full covariance window at every date (no partial
    history, as ``hrp_history``). ``return_model`` (Spec 06 Rev 2 R4) is built once per
    date and shared; return-dependent specs start at its first available date.

    ``regime`` (Spec 06 Rev 3 R4): the regime state is fitted once per date (warm-started
    PIT chain, or taken from ``regime_history_``) and shared by every spec × preset;
    ``policy`` wraps each spec (Spec 08 §9). Dates before the regime window reaches
    ``REGIME_MIN_OBS`` (or before the first regime fit) are skipped.
    """
    ret_spec = return_model
    if return_model is not None:
        input_kwargs = {**input_kwargs, "mu": return_model, "returns_required": False}
    if rebalance != "M":
        raise ValueError(f"only monthly rebalance ('M') is supported, got {rebalance!r}")
    settings = settings or Settings()
    sessions = _db_sessions(settings)
    dates = month_end_sessions(start, end)
    if not dates:
        raise ValueError(f"no month-end session between {start} and {end}")
    keys = [(s, p) for s in specs for p in presets]
    out: dict[tuple[str, str], list[tuple[dt.date, AllocationResult]]] = {k: [] for k in keys}
    prev_date: dt.date | None = None
    rstates: dict[dt.date, Any] = {}
    if regime is not None:
        rh = regime_history_ if regime_history_ is not None else regime_history(
            dates[0], dates[-1], regime, settings=settings)
        rstates = {s.as_of: s for s in rh.states}
        input_kwargs = {**input_kwargs, "regime": regime}
        input_kwargs.setdefault("regime_required", True)
    # Loop over rebalance dates (~12/year) and a handful of specs × presets (discrete sets).
    for t in dates:
        extra = {}
        if regime is not None:
            if t not in rstates:
                continue
            extra["regime_state"] = rstates[t]
        try:
            inputs = optimization_inputs(assets, t, settings=settings, sessions=sessions,
                                         **input_kwargs, **extra)
        except InsufficientDataError:
            if regime is not None and not any(out.values()):
                continue  # regime window not long enough yet (E13)
            raise
        growth = None if prev_date is None else growth_since(assets, prev_date, t, settings, sessions)
        for key in keys:
            spec, cs = specs[key[0]], presets[key[1]]
            if spec.needs_scenarios and inputs.scenarios is None:
                if out[key]:
                    raise InsufficientDataError(f"scenario window lost at {t} for {key}")
                continue
            if spec.needs_returns and inputs.returns is None:
                if out[key]:
                    raise InsufficientDataError(f"return model lost at {t} for {key}")
                continue
            w_prev = None
            if out[key] and growth is not None and out[key][-1][0] == prev_date:
                w_prev = drift_weights(out[key][-1][1].weights, growth)
            with warnings.catch_warnings():
                if quiet:
                    warnings.simplefilter("ignore")
                res = apply_policy(inputs.model_copy(update={"w_prev": w_prev}), spec, cs, policy,
                                   settings=settings, sessions=sessions, return_spec=ret_spec)
            out[key].append((t, res))
        prev_date = t
    hist: dict[tuple[str, str], AllocationHistory] = {}
    for key, rows in out.items():
        if not rows:
            continue
        res = tuple(r for _, r in rows)
        hist[key] = AllocationHistory(
            dates=np.array([d for d, _ in rows], dtype="datetime64[D]"), assets=tuple(assets),
            weights=np.vstack([r.weights for r in res]), results=res,
            turnover=np.array([np.nan if r.turnover is None else r.turnover for r in res]),
            method=key[0], preset=key[1])
    return hist


def allocation_history(assets: Sequence[str], start: dt.date, end: dt.date, spec: OptimizerSpec,
                       constraints: ConstraintSet | None = None, **kwargs: Any) -> AllocationHistory:
    """Decisions of one allocator at every month-end in ``[start, end]`` (Spec 06 §10)."""
    cs = ConstraintSet() if constraints is None else constraints
    kwargs.setdefault("scenarios_required", spec.needs_scenarios)
    res = allocation_histories(assets, start, end, {spec.label(): spec}, {cs.name: cs}, **kwargs)
    if not res:
        raise InsufficientDataError("no rebalance date with complete inputs")
    return next(iter(res.values()))


def allocation_ex_post(histories: Mapping[tuple[str, str], AllocationHistory], *,
                       horizon: int = EVAL_HORIZON, settings: Settings | None = None) -> pl.DataFrame:
    """Realized volatility over the next ``horizon`` sessions vs ex-ante (Spec 06 §11.3).

    Look-ahead by design: one final panel, used only to score decisions, never fed back.
    """
    settings = settings or Settings()
    sessions = _db_sessions(settings)
    last = sessions[-1]
    first_date = min(h.dates[0] for h in histories.values()).astype(dt.date)
    assets = next(iter(histories.values())).assets
    panel = load_returns(assets, first_date, last, kind="simple", as_of=last, settings=settings)
    pdates = panel.dates.astype("datetime64[D]")
    rows: list[dict[str, Any]] = []
    for (method, preset), h in histories.items():  # specs × presets × dates (discrete)
        for d, r in zip(h.dates.astype(dt.date), h.results, strict=True):
            held = [a for a, w in zip(h.assets, r.weights, strict=True) if w > 0]
            fut = _future_block(pdates, panel.values, panel.columns, d, held, horizon)
            if fut is None:
                continue
            pos = {a: i for i, a in enumerate(h.assets)}
            w = np.array([r.weights[pos[a]] for a in held])
            real = realized_volatility(w, fut)
            rows.append({"date": d, "method": method, "preset": preset, "realized_vol": real,
                         "ex_ante_vol": r.ex_ante.vol_ann,
                         "vfr": (real / r.ex_ante.vol_ann) ** 2})
    return pl.DataFrame(rows, infer_schema_length=None)
