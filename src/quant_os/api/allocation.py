"""Point-in-time allocation entry points (Spec 06 §10). I/O happens here, not in the math.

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
from quant_os.api.risk import _future_block
from quant_os.core.constants import (
    DEFAULT_COV_WINDOW,
    DEFAULT_SCENARIO_WINDOW,
    DEFAULT_SEED,
    EVAL_HORIZON,
    OPT_SCENARIO_PATHS,
)
from quant_os.core.errors import InsufficientDataError
from quant_os.core.returns import log_to_simple
from quant_os.data.calendar import shift_sessions
from quant_os.data.loaders import load_returns
from quant_os.data.registry import load_asset_registry
from quant_os.data.settings import Settings
from quant_os.optimizers.base import (
    AllocationHistory,
    AllocationResult,
    OptimizationInputs,
    OptimizerSpec,
    ScenarioSet,
)
from quant_os.optimizers.constraints import ConstraintSet, drift_weights
from quant_os.optimizers.engine import allocate
from quant_os.risk.copulas import CopulaSpec, fit_copula
from quant_os.risk.covariance import cov_to_corr, estimation_window
from quant_os.risk.dependence import pseudo_observations
from quant_os.risk.estimators import estimate_covariance
from quant_os.risk.evaluation import realized_volatility
from quant_os.risk.margins import fit_margins, simulate_returns
from quant_os.risk.specs import CovarianceSpec

ScenarioSource = Literal["none", "historical", "copula"]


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
    mu: Literal["historical"] | None = None,
    on_degenerate: Literal["raise", "exclude"] = "raise",
    settings: Settings | None = None,
    sessions: Any = None,
) -> OptimizationInputs:
    """Build ``OptimizationInputs`` at the close of ``as_of`` (Spec 06 §4.1–4.2).

    Without enough history for the scenario window, ``scenarios`` is ``None`` unless
    ``scenarios_required`` (then ``InsufficientDataError``). ``mu="historical"`` adds the
    mean daily simple return of the scenario window (illustrative frontier only, Q11).
    """
    settings = settings or Settings()
    sessions = _db_sessions(settings) if sessions is None else sessions
    start = shift_sessions(sessions, as_of, window - 1)
    panel = load_returns(assets, start, as_of, kind="simple", as_of=as_of, settings=settings)
    win = estimation_window(panel, as_of, window)
    cov = estimate_covariance(win, estimator, on_degenerate=on_degenerate)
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
    if mu == "historical" and scen is not None and scen.kind == "historical":
        pos = {a: i for i, a in enumerate(scen.assets)}
        if set(cov.assets) <= set(pos):
            mu_vec = scen.values.mean(axis=0)[[pos[a] for a in cov.assets]]
    return OptimizationInputs(
        as_of=as_of, universe=tuple(assets), cov=cov, clustering_corr=cc, scenarios=scen,
        mu=mu_vec, asset_classes=asset_class_map(assets), w_prev=w_prev,
        excluded=dict(win.excluded),
    )


def allocation(assets: Sequence[str], as_of: dt.date, spec: OptimizerSpec,
               constraints: ConstraintSet | None = None, **input_kwargs: Any) -> AllocationResult:
    """One PIT allocation (Spec 06 §10)."""
    kw = dict(input_kwargs)
    kw.setdefault("scenarios_required", spec.needs_scenarios)
    return allocate(optimization_inputs(assets, as_of, **kw), spec, constraints)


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
    **input_kwargs: Any,
) -> dict[tuple[str, str], AllocationHistory]:
    """Histories for every ``spec × preset`` on shared PIT inputs (Spec 06 §10, Rev 1).

    Scenario allocators start at the first month-end whose scenario window is complete;
    Σ-only allocators must have a full covariance window at every date (no partial
    history, as ``hrp_history``).
    """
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
    # Loop over rebalance dates (~12/year) and a handful of specs × presets (discrete sets).
    for t in dates:
        inputs = optimization_inputs(assets, t, settings=settings, sessions=sessions, **input_kwargs)
        growth = None if prev_date is None else growth_since(assets, prev_date, t, settings, sessions)
        for key in keys:
            spec, cs = specs[key[0]], presets[key[1]]
            if spec.needs_scenarios and inputs.scenarios is None:
                if out[key]:
                    raise InsufficientDataError(f"scenario window lost at {t} for {key}")
                continue
            w_prev = None
            if out[key] and growth is not None and out[key][-1][0] == prev_date:
                w_prev = drift_weights(out[key][-1][1].weights, growth)
            with warnings.catch_warnings():
                if quiet:
                    warnings.simplefilter("ignore")
                res = allocate(inputs.model_copy(update={"w_prev": w_prev}), spec, cs)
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
