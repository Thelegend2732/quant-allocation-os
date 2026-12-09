"""Dynamic allocation policies: regime blend and volatility-target overlay (Spec 08 §9). Pure.

Both wrap any ``OptimizerSpec``. ``regime_blend`` mixes regime-optimal portfolios with
the predicted regime probabilities; ``vol_target_overlay`` scales a risky allocation
toward the cash asset so that its forecast volatility does not exceed a target
(never levering up).
"""

from __future__ import annotations

import math
import warnings
from collections.abc import Sequence
from typing import Annotated, Any, Literal

import numpy as np
import numpy.typing as npt
from pydantic import BaseModel, ConfigDict, Field

from quant_os.core.constants import TRADING_DAYS, VT_MIN_SCALE, VT_TARGET_VOL
from quant_os.core.errors import ConfigurationError, InfeasibleConstraintsError, NumericalWarning
from quant_os.optimizers.base import AllocationResult, OptimizationInputs
from quant_os.optimizers.constraints import (
    ConstraintSet,
    GroupLimit,
    check_feasibility,
    full_turnover,
    project_weights,
)
from quant_os.optimizers.engine import allocate, result_for_weights
from quant_os.risk.covariance import Covariance

FloatArray = npt.NDArray[np.float64]
BISECTION_ITERS = 60
TURNOVER_TOL = 1e-10


class RegimeBlendPolicy(BaseModel):
    """``w = Σ_k q_k w^(k)`` over regime-optimal portfolios (Spec 08 §9.1)."""

    model_config = ConfigDict(frozen=True)
    kind: Literal["regime_blend"] = "regime_blend"

    def label(self) -> str:
        return "regime_blend"


class VolTargetOverlay(BaseModel):
    """Scale toward the cash asset to cap forecast volatility (Spec 08 §9.2, Q12)."""

    model_config = ConfigDict(frozen=True)
    kind: Literal["vol_target"] = "vol_target"
    target_vol: float = Field(default=VT_TARGET_VOL, gt=0.0)
    min_scale: float = Field(default=VT_MIN_SCALE, ge=0.0, le=1.0)
    cash_asset: str = "SHY"
    forecast: Literal["regime_mixture", "ewma"] = "regime_mixture"

    def label(self) -> str:
        return f"vt{self.target_vol:.0%}"


PolicySpec = Annotated[RegimeBlendPolicy | VolTargetOverlay, Field(discriminator="kind")]


# --------------------------------------------------------------------------- regime blend


def state_inputs(inputs: OptimizationInputs) -> list[OptimizationInputs]:
    """``inputs`` with ``cov = Σ_k`` per regime (no return model, regime context dropped)."""
    if inputs.regime is None:
        raise ValueError("regime_blend needs inputs.regime")
    m = inputs.regime.moments
    if m.assets != inputs.cov.assets:
        raise ValueError("regime moments must be on the covariance's eligible assets")
    out = []
    for k in range(m.cov.shape[0]):  # K ≤ 6 states (non-temporal)
        cov = inputs.cov.model_copy(update={"matrix": np.array(m.cov[k]),
                                            "estimator": f"regime_state{k}", "diagnostics": None})
        out.append(inputs.model_copy(update={"cov": cov, "regime": None, "returns": None, "mu": None}))
    return out


def regime_blend(inputs: OptimizationInputs, spec: Any, constraints: ConstraintSet | None,
                 policy: RegimeBlendPolicy = RegimeBlendPolicy(), *,
                 per_state: Sequence[OptimizationInputs] | None = None) -> AllocationResult:
    """Blend of regime-optimal portfolios with weights ``q_{t+1|t}`` (Spec 08 §9.1).

    Every Spec 06 constraint (box, groups, turnover ``½‖w − w̃‖₁ ≤ c``) is convex, so the
    blend of feasible portfolios is feasible (P1): no projection is used.

    Parameters
    ----------
    inputs : OptimizationInputs with a ``RegimeContext``.
    per_state : inputs with ``cov = Σ_k`` (and a ``ReturnModel`` on ``Σ_k`` when ``spec``
        needs returns). Default: ``state_inputs(inputs)`` (Σ-only specs).

    Raises
    ------
    InfeasibleConstraintsError
        A regime portfolio is infeasible (message names the regime).
    """
    if inputs.regime is None:
        raise ValueError("regime_blend needs inputs.regime")
    q = np.asarray(inputs.regime.state.predicted, dtype=np.float64)
    if per_state is None:
        if getattr(spec, "needs_returns", False):
            raise ValueError(f"{spec.label()} needs per-state return models (pass per_state)")
        per_state = state_inputs(inputs)
    if len(per_state) != q.shape[0]:
        raise ValueError("one input per regime is required")
    ws = []
    for k, inp in enumerate(per_state):  # K ≤ 6 states (non-temporal)
        try:
            ws.append(allocate(inp.model_copy(update={"w_prev": inputs.w_prev}), spec, constraints).weights)
        except InfeasibleConstraintsError as exc:
            raise InfeasibleConstraintsError(f"regime {k}: {exc}") from exc
    wk = np.vstack(ws)
    w = q @ wk
    extras = {"policy": policy.label(), "regime_state_weights": wk, "regime_blend_q": q}
    res = result_for_weights(inputs, spec, constraints, w, extras)
    return res.model_copy(update={"method": f"{res.method}+{policy.label()}"})


# ----------------------------------------------------------------------- vol-target overlay


def vol_scale(a: float, b: float, e: float, target_daily: float, min_scale: float) -> tuple[float, bool]:
    """Exact ``s`` with ``σ(s) = σ*`` for ``σ²(s) = s²a + 2s(1−s)b + (1−s)²e`` (Spec 08 §9.2).

    Returns ``(s, cash_above_target)``: ``s = 1`` when ``σ(1) ≤ σ*``; ``s = s_min`` (flag)
    when the cash asset itself is at or above target; otherwise the unique root of the
    convex quadratic in ``(0, 1)`` clipped to ``[s_min, 1]``.
    """
    t2 = target_daily**2
    if a <= t2:
        return 1.0, False
    if e >= t2:
        return min_scale, True
    alpha = a - 2.0 * b + e  # (w − e_c)ᵀ Σ (w − e_c) > 0 because σ(1) > σ(0)
    beta = 2.0 * (b - e)
    gamma = e - t2
    disc = max(beta * beta - 4.0 * alpha * gamma, 0.0)
    root = (2.0 * -gamma) / (beta + math.sqrt(disc)) if beta + math.sqrt(disc) > 0 else \
        (-beta + math.sqrt(disc)) / (2.0 * alpha)  # stable form of the positive root
    return float(min(max(root, min_scale), 1.0)), False


def _overlay_constraints(cs: ConstraintSet, cash: str, cash_class: str, cash_group: str,
                         relief: float) -> ConstraintSet:
    """Raise the cash asset's box and every group containing it by ``relief = 1 − s``."""
    lo, hi = cs.bounds.get(cash, cs.default_bounds)
    bounds = {**cs.bounds, cash: (lo, min(1.0, hi + relief))}
    groups: dict[str, GroupLimit] = {}
    for name, g in cs.groups.items():  # a handful of groups (non-temporal)
        vals = (g.value,) if isinstance(g.value, str) else tuple(g.value)
        hit = (g.by == "asset_class" and cash_class in vals) or (g.by == "asset_group" and cash_group in vals) \
            or (g.by == "assets" and cash in vals)
        groups[name] = g.model_copy(update={"upper": min(1.0, g.upper + relief)}) if hit else g
    return cs.model_copy(update={"bounds": bounds, "groups": groups, "name": f"{cs.name}+overlay"})


def vol_target_overlay(result: AllocationResult, inputs: OptimizationInputs, cov_f: Covariance,
                       policy: VolTargetOverlay, constraints: ConstraintSet | None = None,
                       *, spec: Any = None) -> AllocationResult:
    """``w(s) = s·w + (1 − s)·e_c`` with ``s`` the exact volatility-target scale (Spec 08 §9.2).

    Parameters
    ----------
    result : risky allocation (solved **without** a turnover cap).
    inputs : the inputs of ``result``; ``inputs.w_prev`` is the drifted previous total.
    cov_f : forecast covariance (``Σ_mix`` or EWMA) containing every held asset and the cash asset.
    constraints : preset of the **total** portfolio; its turnover cap applies to the total.
    spec : the risky optimizer spec (for the result label / params).

    Raises
    ------
    ConfigurationError
        The cash asset is not eligible (E15).
    """
    from quant_os.data.registry import ASSET_GROUPS  # registry constants only

    cs = ConstraintSet() if constraints is None else constraints
    cash = policy.cash_asset
    uni = result.assets
    if cash not in uni or cash not in cov_f.assets or cash not in result.eligible:
        raise ConfigurationError("vol target needs an eligible cash asset")
    pos_f = {a: i for i, a in enumerate(cov_f.assets)}
    held = [a for a, w in zip(uni, result.weights, strict=True) if w > 0.0]
    missing = sorted(set(held) - set(pos_f))
    if missing:
        raise ValueError(f"forecast covariance lacks held assets {missing}")
    idx = [pos_f[a] for a in uni if a in pos_f]
    sub_assets = [a for a in uni if a in pos_f]
    sf = np.asarray(cov_f.matrix, dtype=np.float64)[np.ix_(idx, idx)]
    pu = {a: i for i, a in enumerate(uni)}
    w = np.array([result.weights[pu[a]] for a in sub_assets])
    ec = np.array([1.0 if a == cash else 0.0 for a in sub_assets])
    a_, b_, e_ = float(w @ sf @ w), float(w @ sf @ ec), float(sf[pos := sub_assets.index(cash), pos])
    target = policy.target_vol / math.sqrt(TRADING_DAYS)
    s0, cash_hot = vol_scale(a_, b_, e_, target, policy.min_scale)
    if cash_hot:
        warnings.warn("vol target below cash volatility: scale set to min_scale", NumericalWarning,
                      stacklevel=2)
    w_full = np.asarray(result.weights, dtype=np.float64)
    e_full = np.array([1.0 if a == cash else 0.0 for a in uni])

    def total(s: float) -> FloatArray:
        return s * w_full + (1.0 - s) * e_full

    s = s0
    relaxed = False
    proj = 0.0
    tau = cs.max_turnover
    wp = inputs.w_prev
    if tau is not None and wp is not None:
        lo_s = policy.min_scale

        def to(x: float) -> float:
            return full_turnover(total(x), wp)

        if to(s) > tau + TURNOVER_TOL:
            # turnover(s) is convex piecewise-linear: its minimum sits at a breakpoint
            d = w_full - e_full
            with np.errstate(divide="ignore", invalid="ignore"):
                bps = np.where(np.abs(d) > 0, (wp - e_full) / d, np.nan)
            cands = np.concatenate([[lo_s, 1.0], bps[np.isfinite(bps) & (bps > lo_s) & (bps < 1.0)]])
            vals = 0.5 * np.abs(cands[:, None] * d[None, :] + e_full[None, :] - wp[None, :]).sum(axis=1)
            s_best = float(cands[int(np.argmin(vals))])
            if vals.min() <= tau + TURNOVER_TOL:
                lo, hi = (s, s_best)
                for _ in range(BISECTION_ITERS):  # bisection (non-temporal, ≤ 60)
                    mid = 0.5 * (lo + hi)
                    if to(mid) <= tau:
                        hi = mid
                    else:
                        lo = mid
                s = hi
            else:
                relaxed = True
    relief = 1.0 - s
    cls = inputs.asset_classes.get(cash, "")
    cs_total = _overlay_constraints(cs, cash, cls, ASSET_GROUPS.get(cls, ""), relief)
    w_tot = total(s)
    sig = lambda x: math.sqrt(max(float(x @ sf @ x), 0.0) * TRADING_DAYS)  # noqa: E731
    sub_idx = [pu[a] for a in sub_assets]
    if relaxed:
        eligible = tuple(sorted(result.eligible))
        rc = check_feasibility(cs_total, eligible, inputs.asset_classes, universe=uni, w_prev=wp)
        pe = {a: i for i, a in enumerate(uni)}
        w_e, proj, _ = project_weights(w_tot[[pe[a] for a in eligible]], rc)
        w_tot = np.zeros(len(uni))
        w_tot[[pe[a] for a in eligible]] = w_e
    extras = {**{k: v for k, v in result.extras.items() if k.startswith("regime_")},
              "policy": policy.label(), "vt_scale": float(s), "vt_scale_unconstrained": float(s0),
              "vt_sigma_forecast": sig(w), "vt_sigma_final": sig(w_tot[sub_idx]),
              "vt_forecast": cov_f.estimator, "overlay_cash_relief": float(relief),
              "turnover_cap_relaxed": relaxed, "risky_weights": np.array(w_full)}
    sp = spec if spec is not None else _spec_from(result)
    res = result_for_weights(inputs, sp, cs_total, w_tot, extras, projection_distance=proj)
    return res.model_copy(update={"method": f"{result.method}+{policy.label()}"})


def _spec_from(result: AllocationResult) -> Any:
    from pydantic import TypeAdapter

    from quant_os.optimizers.base import OptimizerSpec

    return TypeAdapter(OptimizerSpec).validate_python(result.params["spec"])
