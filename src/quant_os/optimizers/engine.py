"""``allocate``: one entry point for every allocator (Spec 06 §3, §4, §7).

Pipeline: eligibility (Σ window ∩ scenario window for scenario allocators, §4.3) →
canonical order (Spec 02 E8) → feasibility (§5.4) → native solve or heuristic +
projection (§5.6) → finalization (§5.7) → diagnostics.
"""

from __future__ import annotations

import warnings
from typing import Any

import numpy as np
import numpy.typing as npt

from quant_os.core.constants import TRADING_DAYS
from quant_os.core.errors import (
    DegenerateAssetError,
    InsufficientDataError,
    NumericalWarning,
    OptimizationError,
)
from quant_os.optimizers.base import (
    AllocationResult,
    CVaRSpec,
    EqualWeightSpec,
    ExAnteRisk,
    ExpectedReturnReport,
    GMVSpec,
    HERCSpec,
    HRPSpec,
    InverseVolSpec,
    MeanVarianceSpec,
    NCOSpec,
    OptimizationInputs,
    OptimizerSpec,
    RiskBudgetSpec,
    SolverReport,
    budgets_vector,
)
from quant_os.optimizers.baselines import equal_weight, gmv_long_only, inverse_vol
from quant_os.optimizers.clustering import build_tree
from quant_os.optimizers.constraints import (
    ConstraintSet,
    ResolvedConstraints,
    check_feasibility,
    constraint_report,
    finalize_weights,
    full_turnover,
    in_omega,
    project_weights,
)
from quant_os.optimizers.cvar import cvar_weights
from quant_os.optimizers.herc import herc_weights
from quant_os.optimizers.mean_variance import (
    max_sharpe_weights,
    min_variance_target,
    utility_weights,
)
from quant_os.optimizers.hrp import HRPResult, _check_clustering_corr, hrp_weights
from quant_os.optimizers.nco import nco_weights
from quant_os.optimizers.risk_budgeting import (
    risk_budgeting_cvx,
    risk_budgeting_newton,
    variance_contributions,
)
from quant_os.risk.covariance import Covariance, degenerate_mask
from quant_os.risk.tail import component_es, historical_var_es

FloatArray = npt.NDArray[np.float64]


def _entropy_bets(rc: FloatArray) -> float:
    p = np.clip(rc, 0.0, None)
    if p.sum() <= 0:
        return float("nan")
    p = p / p.sum()
    nz = p[p > 0]
    return float(np.exp(-(nz * np.log(nz)).sum()))


def _scatter(values: FloatArray, eligible: tuple[str, ...], universe: tuple[str, ...]) -> FloatArray:
    pos = {a: i for i, a in enumerate(universe)}
    out = np.zeros(len(universe), dtype=np.float64)
    out[[pos[a] for a in eligible]] = values
    return out


def _tail_diagnostics(inputs: OptimizationInputs, w_full: FloatArray) -> dict[str, Any]:
    """CES shares (N,) at 95% and 99%, ES95, ES99 on the input scenarios.

    Weights on assets outside the scenario set are dropped and the rest renormalized
    (Spec 05 Rev 1 R8); the dropped mass is reported.
    """
    out: dict[str, Any] = {"ces95": None, "ces99": None, "es95": None, "es99": None, "dropped": 0.0}
    sc = inputs.scenarios
    if sc is None:
        return out
    pos = {a: i for i, a in enumerate(inputs.universe)}
    w_s = np.array([w_full[pos[a]] for a in sc.assets])
    kept = float(w_s.sum())
    out["dropped"] = 1.0 - kept
    if kept <= 1e-12:
        return out
    w_s = w_s / kept
    port = sc.values @ w_s
    for a, tag in ((0.95, "95"), (0.99, "99")):  # two confidence levels
        out[f"es{tag}"] = historical_var_es(port, a).es
        ces = component_es(sc.values, w_s, a)
        if float(ces.sum()) > 0:
            sh = np.zeros(len(inputs.universe))
            sh[[pos[x] for x in sc.assets]] = ces / float(ces.sum())
            out[f"ces{tag}"] = sh
    return out


def _eligible(inputs: OptimizationInputs, spec: Any) -> tuple[tuple[str, ...], dict[str, str]]:
    cov = inputs.cov
    excluded = {a: r for a, r in {**cov.excluded, **inputs.excluded}.items()
                if a in inputs.universe and a not in cov.assets}
    bad = degenerate_mask(cov.matrix)
    if bad.any():
        names = tuple(a for a, b in zip(cov.assets, bad, strict=True) if b)
        raise DegenerateAssetError(f"zero-variance assets: {list(names)}", names)
    elig = set(cov.assets)
    if spec.needs_scenarios:
        if inputs.scenarios is None:
            raise ValueError(f"{spec.label()} needs a scenario set")
        sc = set(inputs.scenarios.assets)
        for a in sorted(elig - sc):
            excluded[a] = "scenario_window_coverage"
        elig &= sc
    for a in inputs.universe:
        if a not in elig and a not in excluded:
            excluded[a] = "not_in_inputs"
    if not elig:
        raise InsufficientDataError("no eligible asset to allocate")
    return tuple(sorted(elig)), excluded


def _sub(inputs: OptimizationInputs, eligible: tuple[str, ...]
         ) -> tuple[FloatArray, FloatArray | None, FloatArray | None, FloatArray | None]:
    cov = inputs.cov
    pos = {a: i for i, a in enumerate(cov.assets)}
    idx = np.array([pos[a] for a in eligible], dtype=np.intp)
    s = np.array(cov.matrix[np.ix_(idx, idx)], dtype=np.float64)
    cc = None
    if inputs.clustering_corr is not None:
        cc = _check_clustering_corr(inputs.clustering_corr, len(cov.assets))[np.ix_(idx, idx)]
    mu = None if inputs.mu is None else np.asarray(inputs.mu)[idx]
    r = None
    if inputs.scenarios is not None and set(eligible) <= set(inputs.scenarios.assets):
        sp = {a: i for i, a in enumerate(inputs.scenarios.assets)}
        r = inputs.scenarios.values[:, [sp[a] for a in eligible]]
        if (np.var(r, axis=0) <= 0.0).any():
            names = tuple(a for a, v in zip(eligible, np.var(r, axis=0) <= 0.0, strict=True) if v)
            raise DegenerateAssetError(f"constant scenario columns: {list(names)}", names)
    return s, cc, mu, r


def allocate(inputs: OptimizationInputs, spec: OptimizerSpec,
             constraints: ConstraintSet | None = None) -> AllocationResult:
    """Weights for ``spec`` under ``constraints`` (Spec 06 §10).

    Raises
    ------
    OptimizationError
        Singular-by-construction covariance (detoned) for any allocator but equal
        weight (E6), solver status other than optimal, or a finalization failure.
    InfeasibleConstraintsError
        The constraints admit no portfolio (E8).
    DegenerateAssetError, InsufficientDataError, ValueError, ConfigurationError
    """
    constraints = ConstraintSet() if constraints is None else constraints
    if inputs.cov.is_singular and not isinstance(spec, EqualWeightSpec):
        raise OptimizationError("singular covariance (detoned) is for clustering only (Spec 06 E6)")
    eligible, excluded = _eligible(inputs, spec)
    s, cc, mu, r = _sub(inputs, eligible)
    rc = check_feasibility(constraints, eligible, inputs.asset_classes,
                           universe=inputs.universe, w_prev=inputs.w_prev)
    n = len(eligible)
    extras: dict[str, Any] = {}
    solver: SolverReport | None = None
    proj = 0.0

    def heuristic(w0: FloatArray) -> FloatArray:
        nonlocal proj, solver
        w, proj, rep = project_weights(w0, rc)
        solver = rep
        return w

    if spec.needs_returns and inputs.returns is None:
        raise ValueError(f"{spec.label()} requires inputs.returns (a return model, Spec 07)")
    if n == 1 and isinstance(spec, MeanVarianceSpec) and spec.objective == "max_sharpe":
        if float(_rm_sub(inputs, eligible, "prior")[0][0]) <= 0.0:  # Spec 07 E14 / E7
            raise OptimizationError("no feasible portfolio has positive expected excess return; "
                                    "max-Sharpe undefined (Spec 07 E7)")
    if n == 1:
        w = np.ones(1)
    elif isinstance(spec, EqualWeightSpec):
        w = heuristic(equal_weight(n))
    elif isinstance(spec, InverseVolSpec):
        w = heuristic(inverse_vol(s))
    elif isinstance(spec, HRPSpec):
        hrp = hrp_weights(
            Covariance(matrix=s, assets=eligible, n_obs=inputs.cov.n_obs,
                       estimator=inputs.cov.estimator),
            linkage_method=spec.linkage_method, linkage_input=spec.linkage_input,
            clustering_corr=cc)
        extras.update(linkage=hrp.linkage, order=hrp.order)
        w = heuristic(np.asarray(hrp.weights))
    elif isinstance(spec, HERCSpec):
        tree = build_tree(s, clustering_corr=cc, linkage_method=spec.linkage_method,
                          linkage_input=spec.linkage_input, n_clusters=spec.n_clusters)
        extras.update(linkage=tree.linkage, n_clusters=tree.n_clusters,
                      cluster_labels=tree.labels, order=tuple(eligible[i] for i in tree.order))
        w = heuristic(herc_weights(tree, risk_measure=spec.risk_measure, cov=s, scenarios=r,
                                   alpha=spec.alpha))
    elif isinstance(spec, NCOSpec):
        tree = build_tree(s, clustering_corr=cc, linkage_method=spec.linkage_method,
                          linkage_input=spec.linkage_input, n_clusters=spec.n_clusters)
        w0, big_w = nco_weights(tree, s, inner=spec.inner, outer=spec.outer)
        extras.update(linkage=tree.linkage, n_clusters=tree.n_clusters,
                      cluster_labels=tree.labels, inner_weights=big_w,
                      order=tuple(eligible[i] for i in tree.order))
        w = heuristic(w0)
    elif isinstance(spec, GMVSpec):
        lam = np.linalg.eigvalsh(s / float(np.mean(np.diag(s))))
        if lam.min() <= 1e-12 * lam.max():  # E5: singular Σ ⇒ minimizer may be non-unique
            warnings.warn("GMV on a singular covariance: the minimizer may be non-unique "
                          "(deterministic via canonical order, Spec 06 E5)", NumericalWarning,
                          stacklevel=2)
        w, solver = gmv_long_only(s, rc)
    elif isinstance(spec, RiskBudgetSpec):
        b = budgets_vector(spec.budgets, eligible)
        w, solver, how = _risk_budgeting(spec, b, s, r, rc)
        extras["rb_solver"] = how
    elif isinstance(spec, MeanVarianceSpec):
        w, solver, mv_extras = _mean_variance(inputs, spec, eligible, rc)
        extras.update(mv_extras)
    elif isinstance(spec, CVaRSpec):
        assert r is not None
        sol = cvar_weights(r, rc, alpha=spec.alpha, mu=mu, min_return=spec.min_return,
                           turnover_penalty=spec.turnover_penalty)
        w, solver = sol.weights, sol.report
        extras.update(cvar=sol.cvar, cvar_var=sol.var)
    else:  # pragma: no cover - exhaustive union
        raise TypeError(f"unknown optimizer spec {spec!r}")

    w = finalize_weights(w, rc)
    rcv = variance_contributions(s, w)
    if isinstance(spec, RiskBudgetSpec):
        b = budgets_vector(spec.budgets, eligible)
        if spec.risk_measure == "variance":
            extras["rb_deviation"] = float(np.max(np.abs(rcv - b)))
        else:
            assert r is not None
            ces = component_es(r, w, spec.alpha)
            extras["rb_deviation"] = float(np.max(np.abs(ces / ces.sum() - b)))
    return _result(inputs, spec, rc, eligible, excluded, s, w, rcv, proj, solver, extras)


def _rm_sub(inputs: OptimizationInputs, eligible: tuple[str, ...], source: str
            ) -> tuple[FloatArray, FloatArray]:
    """``(μ^ex, Σ_mv)`` of the return model on ``eligible`` (canonical order)."""
    rm = inputs.returns
    assert rm is not None
    pos = {a: i for i, a in enumerate(rm.assets)}
    idx = np.array([pos[a] for a in eligible], dtype=np.intp)
    cov = rm.cov_for(source)  # type: ignore[arg-type]
    return np.asarray(rm.mu_excess)[idx], np.asarray(cov)[np.ix_(idx, idx)]


def _mean_variance(inputs: OptimizationInputs, spec: MeanVarianceSpec, eligible: tuple[str, ...],
                   rc: ResolvedConstraints) -> tuple[FloatArray, SolverReport, dict[str, Any]]:
    """Spec 07 §8 dispatch; ``μ`` excess, ``Σ_mv`` per ``cov_source``."""
    rm = inputs.returns
    assert rm is not None
    mu, s_mv = _rm_sub(inputs, eligible, spec.cov_source)
    lam = np.linalg.eigvalsh(s_mv / float(np.mean(np.diag(s_mv))))
    if lam.min() <= 1e-12 * lam.max():  # E10: singular Σ ⇒ minimizer may be non-unique
        warnings.warn("mean-variance on a singular covariance: the minimizer may be non-unique "
                      "(Spec 07 §8.5)", NumericalWarning, stacklevel=3)
    ex: dict[str, Any] = {"return_model": rm.label, "cov_source": spec.cov_source}
    if rm.bl is not None:  # view diagnostics travel with the decision (report, Spec 07 §12)
        ex.update(bl_chi2=rm.bl.chi2, bl_chi2_pvalue=rm.bl.chi2_pvalue,
                  bl_views=tuple(v.name for v in rm.bl.views), bl_dropped=dict(rm.bl.dropped))
    if spec.objective == "utility":
        gamma = spec.risk_aversion if spec.risk_aversion is not None else rm.delta
        if gamma is None:
            raise ValueError("risk_aversion is required when the return model has no δ "
                             "(historical)")
        w, rep = utility_weights(mu, s_mv, rc, gamma, turnover_penalty=spec.turnover_penalty)
        ex["gamma"] = float(gamma)
        return w, rep, ex
    if spec.objective == "min_variance":
        assert spec.target_return is not None
        mu_b = mu if spec.target_basis == "excess" else mu + rm.rf_daily
        sol = min_variance_target(mu_b, s_mv, rc, spec.target_return / TRADING_DAYS,
                                  turnover_penalty=spec.turnover_penalty)
        ex["target_binding"] = sol.binding
        return sol.weights, sol.report, ex
    sh = max_sharpe_weights(mu, s_mv, rc)
    ex["charnes_cooper_k"] = sh.k
    return sh.weights, sh.report, ex


def _expected(inputs: OptimizationInputs, spec: Any, eligible: tuple[str, ...],
              w: FloatArray) -> ExpectedReturnReport | None:
    """Spec 06 Rev 2 R2: ex-ante return of ``w`` under the input return model."""
    rm = inputs.returns
    if rm is None:
        return None
    source = spec.cov_source if isinstance(spec, MeanVarianceSpec) else "prior"
    mu, s_mv = _rm_sub(inputs, eligible, source)
    full = np.full(len(inputs.universe), np.nan)
    pos = {a: i for i, a in enumerate(inputs.universe)}
    full[[pos[a] for a in eligible]] = mu * TRADING_DAYS
    exr = float(mu @ w) * TRADING_DAYS
    var = float(w @ s_mv @ w)
    vol = float(np.sqrt(max(var, 0.0) * TRADING_DAYS))
    return ExpectedReturnReport(
        return_model=rm.label, mu_excess_ann=full, portfolio_excess_ann=exr,
        portfolio_total_ann=exr + rm.rf_daily * TRADING_DAYS, vol_ann=vol,
        sharpe_ex_ante=exr / vol if vol > 0 else None)


def _risk_budgeting(spec: RiskBudgetSpec, b: FloatArray, s: FloatArray, r: FloatArray | None,
                    rc: ResolvedConstraints) -> tuple[FloatArray, SolverReport | None, str]:
    if spec.risk_measure == "variance":
        try:
            sol = risk_budgeting_newton(s, b)
        except OptimizationError:  # singular Newton system (E5): the cone program still works
            sol = None
        if sol is not None and in_omega(sol.weights, rc):  # unconstrained optimum ∈ Ω (§7.2)
            return sol.weights, SolverReport(solver="newton", status="optimal",
                                             iterations=sol.iterations), "newton"
        w, rep = risk_budgeting_cvx(b, rc, cov=s)
        return w, rep, "homogenized"
    assert r is not None
    w, rep = risk_budgeting_cvx(b, rc, scenarios=r, alpha=spec.alpha)
    return w, rep, "homogenized"


def _result(inputs: OptimizationInputs, spec: Any, rc: ResolvedConstraints,
            eligible: tuple[str, ...], excluded: dict[str, str], s: FloatArray, w: FloatArray,
            rcv: FloatArray, proj: float, solver: SolverReport | None,
            extras: dict[str, Any]) -> AllocationResult:
    uni = inputs.universe
    w_full = _scatter(w, eligible, uni)
    tail = _tail_diagnostics(inputs, w_full)
    if tail["dropped"] > 1e-12:
        extras["weight_dropped"] = tail["dropped"]
    vol = float(np.sqrt(max(float(w @ s @ w), 0.0)))  # rank-deficient Σ: −1e-20 rounding
    ex = ExAnteRisk(vol_daily=vol, vol_ann=vol * np.sqrt(TRADING_DAYS), es_95=tail["es95"], es_99=tail["es99"],
                    effective_n=float(1.0 / (w**2).sum()), effective_bets=_entropy_bets(rcv),
                    max_weight=float(w.max()))
    to = None if inputs.w_prev is None else full_turnover(w_full, inputs.w_prev)
    params = {"estimator": inputs.cov.estimator, "n_obs": inputs.cov.n_obs,
              "clustering_corr": inputs.clustering_corr is not None,
              "scenarios": None if inputs.scenarios is None else inputs.scenarios.kind,
              "n_scenarios": None if inputs.scenarios is None else inputs.scenarios.values.shape[0],
              "preset": rc.name, "spec": spec.model_dump(),
              "return_model": None if inputs.returns is None else inputs.returns.label}
    if inputs.regime is not None:  # Spec 06 Rev 3 R3 (keys absent without a regime: C1)
        params["regime"] = inputs.regime.label
        extras.setdefault("regime_filtered", np.array(inputs.regime.state.filtered))
        extras.setdefault("regime_predicted", np.array(inputs.regime.state.predicted))
    return AllocationResult(
        as_of=inputs.as_of if inputs.as_of is not None else inputs.cov.end,
        method=spec.label(), assets=uni, weights=w_full, eligible=eligible, excluded=excluded,
        covariance=s, risk_contributions=_scatter(rcv, eligible, uni), es_contributions=tail["ces95"],
        es99_contributions=tail["ces99"], ex_ante=ex, turnover=to,
        constraints=constraint_report(w, rc, projection_distance=proj), solver=solver,
        params=params,
        extras=extras, expected=_expected(inputs, spec, eligible, w),
    )


def as_allocation(hrp: HRPResult, inputs: OptimizationInputs) -> AllocationResult:
    """Adapter ``HRPResult → AllocationResult`` (Spec 06 §4.4); weights unchanged."""
    eligible = hrp.eligible
    pos = {a: i for i, a in enumerate(hrp.assets)}
    w = np.array([hrp.weights[pos[a]] for a in eligible])
    rc = check_feasibility(ConstraintSet(), eligible, inputs.asset_classes,
                           universe=inputs.universe, w_prev=inputs.w_prev)
    s = np.asarray(hrp.covariance)
    rcv = variance_contributions(s, w)
    return _result(inputs, HRPSpec(linkage_method=hrp.params["linkage_method"],  # type: ignore[arg-type]
                                   linkage_input=hrp.params["linkage_input"]),  # type: ignore[arg-type]
                   rc, eligible, dict(hrp.excluded), s, w, rcv, 0.0, None,
                   {"linkage": hrp.linkage, "order": hrp.order})


def result_for_weights(inputs: OptimizationInputs, spec: Any, constraints: ConstraintSet | None,
                       w_full: npt.ArrayLike, extras: dict[str, Any], *,
                       projection_distance: float = 0.0) -> AllocationResult:
    """``AllocationResult`` for externally composed weights (Spec 08 §9: policies).

    ``w_full`` is indexed like ``inputs.universe`` and must be zero off the eligible
    set. The weights pass ``finalize_weights`` (unchanged when already clean and in
    ``Ω``), so every Spec 06 guarantee holds for blended / overlaid portfolios.
    """
    constraints = ConstraintSet() if constraints is None else constraints
    eligible, excluded = _eligible(inputs, spec)
    s, _, _, _ = _sub(inputs, eligible)
    pos = {a: i for i, a in enumerate(inputs.universe)}
    wf = np.asarray(w_full, dtype=np.float64)
    off = [a for a in inputs.universe if a not in set(eligible)]
    if off and np.abs(wf[[pos[a] for a in off]]).max() > 1e-12:
        raise OptimizationError("composed weights put mass on ineligible assets")
    rc = check_feasibility(constraints, eligible, inputs.asset_classes,
                           universe=inputs.universe, w_prev=inputs.w_prev)
    w = finalize_weights(wf[[pos[a] for a in eligible]], rc)
    rcv = variance_contributions(s, w)
    return _result(inputs, spec, rc, eligible, excluded, s, w, rcv, projection_distance, None,
                   dict(extras))
