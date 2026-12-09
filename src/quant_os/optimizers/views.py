"""Black-Litterman views (Spec 07 §4.3, §6): schema, TOML files, PIT signal views, pick matrix.

Static views come from versioned TOML files and are active on ``[effective_from, expires]``.
Signal views are pure functions of data known at ``t`` passed in by the API (returns,
macro values as known at ``t``). ``build_pick_matrix`` resolves every candidate on the
eligible set of the covariance into ``(P, Q, Ω)``; views it cannot express are dropped
with a reason, never silently.
"""

from __future__ import annotations

import datetime as dt
import math
import tomllib
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Annotated, Any, Literal

import numpy as np
import numpy.typing as npt
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from quant_os.core.constants import (
    MACRO_Z_WINDOW,
    MIN_COVERAGE,
    MOMENTUM_LOOKBACK,
    MOMENTUM_N,
    MOMENTUM_SKIP,
    SIGNAL_Z_CLIP,
    TRADING_DAYS,
    VAR_FLOOR,
    VIEW_SIGNAL_IC,
)
from quant_os.data.registry import ASSET_GROUPS, REFERENCE_WEIGHTS

FloatArray = npt.NDArray[np.float64]
VIEW_SCHEMA_VERSION = 1


# --------------------------------------------------------------------------- uncertainty


class HeLitterman(BaseModel):
    """``ω_k = p_k τΣ p_kᵀ`` (He & Litterman 1999)."""

    model_config = ConfigDict(frozen=True)
    method: Literal["he_litterman"] = "he_litterman"


class Idzorek(BaseModel):
    """``ω_k = (1/C_k − 1)·p_k τΣ p_kᵀ`` (Idzorek 2005, closed form of Walters 2014)."""

    model_config = ConfigDict(frozen=True)
    method: Literal["idzorek"] = "idzorek"
    confidence: float

    @field_validator("confidence")
    @classmethod
    def _c(cls, v: float) -> float:
        if not (0.0 <= v <= 1.0) or not math.isfinite(v):
            raise ValueError("Idzorek confidence must be in [0, 1]")
        return v


class Manual(BaseModel):
    """``ω_k = σ_view² / 252`` with ``σ_view`` annualized (Spec 07 §6.4)."""

    model_config = ConfigDict(frozen=True)
    method: Literal["manual"] = "manual"
    std_ann: float

    @field_validator("std_ann")
    @classmethod
    def _s(cls, v: float) -> float:
        if not (v >= 0.0) or not math.isfinite(v):
            raise ValueError("manual view std must be finite and >= 0")
        return v


Uncertainty = Annotated[HeLitterman | Idzorek | Manual, Field(discriminator="method")]


# --------------------------------------------------------------------------------- specs


class Leg(BaseModel):
    """One side of a view: tickers and how to weight them (Spec 07 §4.3)."""

    model_config = ConfigDict(frozen=True)
    assets: tuple[str, ...]
    weighting: Literal["equal", "equilibrium", "explicit"] = "equal"
    weights: dict[str, float] | None = None

    @model_validator(mode="after")
    def _check(self) -> Leg:
        if not self.assets:
            raise ValueError("a view leg needs at least one asset")
        if len(set(self.assets)) != len(self.assets):
            raise ValueError("duplicate assets in a view leg")
        if self.weighting == "explicit":
            if self.weights is None or set(self.weights) != set(self.assets):
                raise ValueError("explicit weighting needs one weight per leg asset")
            if any(not (w > 0.0 and math.isfinite(w)) for w in self.weights.values()):
                raise ValueError("explicit leg weights must be finite and > 0")
        elif self.weights is not None:
            raise ValueError("weights are only allowed with weighting='explicit'")
        return self


class ViewSpec(BaseModel):
    """A static (owner-authored) view, active on ``[effective_from, expires]``."""

    model_config = ConfigDict(frozen=True)
    name: str
    kind: Literal["absolute", "relative"]
    long: Leg
    short: Leg | None = None
    q_ann: float
    uncertainty: Uncertainty | None = None
    effective_from: dt.date
    expires: dt.date | None = None
    rationale: str = ""

    @model_validator(mode="after")
    def _check(self) -> ViewSpec:
        if not math.isfinite(self.q_ann):
            raise ValueError(f"view {self.name}: q_ann must be finite")
        if (self.kind == "relative") != (self.short is not None):
            raise ValueError(f"view {self.name}: a short leg is required iff kind == 'relative'")
        if self.short is not None and set(self.long.assets) & set(self.short.assets):
            raise ValueError(f"view {self.name}: an asset cannot be in both legs")
        if self.expires is not None and self.expires < self.effective_from:
            raise ValueError(f"view {self.name}: expires before effective_from")
        return self

    def active(self, t: dt.date) -> bool:
        return self.effective_from <= t and (self.expires is None or t <= self.expires)


SignalName = Literal["momentum_xs", "credit_carry", "term_carry", "regime_tilt"]  # Spec 07 Rev 2 R11


class SignalViewSpec(BaseModel):
    """A rule-based view computed from point-in-time data (Spec 07 §6.2)."""

    model_config = ConfigDict(frozen=True)
    name: str
    signal: SignalName
    params: dict[str, float | int | str] = {}
    uncertainty: Uncertainty | None = None
    effective_from: dt.date | None = None

    def active(self, t: dt.date) -> bool:
        return self.effective_from is None or self.effective_from <= t


AnyView = ViewSpec | SignalViewSpec


def default_signal_views(confidence: float = 0.25) -> tuple[SignalViewSpec, ...]:
    """The three illustrative signal views of Spec 07 §6.2 / Q9 (Idzorek 25 %)."""
    u = Idzorek(confidence=confidence)
    return (
        SignalViewSpec(name="momentum_xs", signal="momentum_xs", uncertainty=u),
        SignalViewSpec(name="credit_carry", signal="credit_carry", uncertainty=u),
        SignalViewSpec(name="term_carry", signal="term_carry", uncertainty=u),
    )


# ----------------------------------------------------------------------------- TOML file


def _parse_uncertainty(raw: Any) -> Uncertainty | None:
    if raw is None:
        return None
    if raw == "he_litterman":
        return HeLitterman()
    if isinstance(raw, Mapping) and set(raw) == {"idzorek"}:
        return Idzorek(confidence=float(raw["idzorek"]))
    if isinstance(raw, Mapping) and set(raw) == {"manual_std_ann"}:
        return Manual(std_ann=float(raw["manual_std_ann"]))
    raise ValueError(f"invalid uncertainty {raw!r}: use 'he_litterman', {{idzorek = C}} or "
                     "{manual_std_ann = s}")


def _parse_leg(raw: Mapping[str, Any]) -> Leg:
    return Leg(assets=tuple(str(a).upper() for a in raw["assets"]),
               weighting=raw.get("weighting", "equal"),
               weights=None if raw.get("weights") is None
               else {str(k).upper(): float(v) for k, v in raw["weights"].items()})


def parse_views(text: str) -> tuple[ViewSpec, ...]:
    """Parse a view file's TOML text (pure; Spec 07 §6.1)."""
    doc = tomllib.loads(text)
    if doc.get("schema_version") != VIEW_SCHEMA_VERSION:
        raise ValueError(f"view file schema_version must be {VIEW_SCHEMA_VERSION}, "
                         f"got {doc.get('schema_version')!r}")
    out: list[ViewSpec] = []
    for raw in doc.get("view", []):  # a handful of views (non-temporal)
        out.append(ViewSpec(
            name=raw["name"], kind=raw["kind"], long=_parse_leg(raw["long"]),
            short=None if "short" not in raw else _parse_leg(raw["short"]),
            q_ann=float(raw["q_ann"]), uncertainty=_parse_uncertainty(raw.get("uncertainty")),
            effective_from=raw["effective_from"], expires=raw.get("expires"),
            rationale=raw.get("rationale", "")))
    names = [v.name for v in out]
    if len(set(names)) != len(names):
        raise ValueError(f"duplicate view names in file: {names}")
    return tuple(out)


def load_view_file(path: str | Path) -> tuple[ViewSpec, ...]:
    """Read and parse a TOML view file (thin I/O wrapper around ``parse_views``)."""
    return parse_views(Path(path).read_text(encoding="utf-8"))


def active_views(views: Sequence[AnyView], t: dt.date) -> tuple[AnyView, ...]:
    """Views that exist at decision date ``t`` (PIT gate, Spec 07 §6.1)."""
    names = [v.name for v in views]
    if len(set(names)) != len(names):
        raise ValueError(f"duplicate view names: {names}")
    return tuple(v for v in views if v.active(t))


# ------------------------------------------------------------------------ candidates


@dataclass(frozen=True)
class ViewCandidate:
    """A view before eligibility resolution. ``q_ann`` fixed (static) or ``score`` (signal)."""

    name: str
    kind: Literal["absolute", "relative"]
    long: Leg
    short: Leg | None
    source: Literal["static", "signal"]
    uncertainty: Uncertainty | None
    q_ann: float | None = None
    score: float | None = None
    rationale: str = ""


@dataclass(frozen=True)
class Inactive:
    name: str
    reason: str


def static_candidate(v: ViewSpec) -> ViewCandidate:
    return ViewCandidate(v.name, v.kind, v.long, v.short, "static", v.uncertainty,
                         q_ann=v.q_ann, rationale=v.rationale)


def momentum_view(spec: SignalViewSpec, log_returns: npt.ArrayLike, assets: Sequence[str],
                  asset_classes: Mapping[str, str]) -> ViewCandidate | Inactive:
    """12-1 cross-sectional momentum (Spec 07 §6.2).

    ``log_returns`` is the ``T × N`` log-return panel whose **last row is the close of
    t** (columns ``assets``). Score = Σ log returns over sessions ``(t−252, t−21]``;
    long the top ``n`` risky assets (``rates_short`` excluded), short the bottom ``n``,
    ties broken by ticker. Assets with coverage < ``MIN_COVERAGE`` are not ranked.
    """
    lookback = int(spec.params.get("lookback", MOMENTUM_LOOKBACK))
    skip = int(spec.params.get("skip", MOMENTUM_SKIP))
    n = int(spec.params.get("n", MOMENTUM_N))
    x = np.asarray(log_returns, dtype=np.float64)
    if x.ndim != 2 or x.shape[1] != len(assets):
        raise ValueError("log_returns must be T × len(assets)")
    if x.shape[0] < lookback:
        return Inactive(spec.name, "signal_insufficient_history")
    block = x[x.shape[0] - lookback: x.shape[0] - skip]  # sessions (t−lookback, t−skip]
    cover = np.isfinite(block).mean(axis=0)
    score = np.nansum(block, axis=0)
    risky = np.array([asset_classes.get(a) != "rates_short" for a in assets])
    ok = (cover >= MIN_COVERAGE) & risky
    names = [a for a, o in zip(assets, ok, strict=True) if o]
    if len(names) < 2 * n:
        return Inactive(spec.name, "signal_insufficient_history")
    vals = {a: float(s) for a, s, o in zip(assets, score, ok, strict=True) if o}
    ranked = sorted(names, key=lambda a: (-vals[a], a))
    long, short = tuple(sorted(ranked[:n])), tuple(sorted(ranked[-n:]))
    return ViewCandidate(spec.name, "relative", Leg(assets=long), Leg(assets=short), "signal",
                         spec.uncertainty, score=1.0,
                         rationale=f"12-1 momentum: long {list(long)} vs short {list(short)}")


MACRO_SIGNALS: dict[str, tuple[str, tuple[str, ...], tuple[str, ...]]] = {
    # signal → (FRED series, long leg (equilibrium-weighted), short leg)
    "credit_carry": ("BAA10Y", ("LQD", "HYG"), ("IEF",)),
    "term_carry": ("T10Y2Y", ("TLT",), ("SHY",)),
}


def macro_zscore(values: npt.ArrayLike, window: int = MACRO_Z_WINDOW) -> float | None:
    """z-score of the latest known value over the trailing ``window`` sessions, clipped.

    ``values`` are the series as known at ``t`` (last row = t). ``None`` when fewer than
    ``⌈MIN_COVERAGE·window⌉`` observations or zero dispersion.
    """
    v = np.asarray(values, dtype=np.float64)[-window:]
    if v.shape[0] < window:
        return None
    ok = v[np.isfinite(v)]
    if ok.shape[0] < math.ceil(MIN_COVERAGE * window):
        return None
    sd = float(ok.std(ddof=1))
    if not sd > 0.0:
        return None
    z = (float(ok[-1]) - float(ok.mean())) / sd
    return float(np.clip(z, -SIGNAL_Z_CLIP, SIGNAL_Z_CLIP))


def macro_carry_view(spec: SignalViewSpec, macro_values: npt.ArrayLike) -> ViewCandidate | Inactive:
    """Credit / term carry tilt from a macro z-score (Spec 07 §6.2)."""
    series, long, short = MACRO_SIGNALS[spec.signal]
    z = macro_zscore(macro_values, int(spec.params.get("window", MACRO_Z_WINDOW)))
    if z is None:
        return Inactive(spec.name, "signal_insufficient_history")
    if abs(z) < 1e-12:
        return Inactive(spec.name, "zero_signal")
    return ViewCandidate(spec.name, "relative", Leg(assets=long, weighting="equilibrium"),
                         Leg(assets=short), "signal", spec.uncertainty, score=z,
                         rationale=f"{series} z-score {z:+.2f}")


REGIME_TILT_GROUPS: tuple[str, ...] = ("equity", "govt", "credit", "real_assets")


def regime_tilt_views(spec: SignalViewSpec, moments: Any | None,
                      asset_classes: Mapping[str, str]) -> list[ViewCandidate | Inactive]:
    """Absolute regime-mixture views on the four asset groups (Spec 07 Rev 2 R11, Spec 08 §8.3).

    For group ``G`` with leg ``p_G`` (``REFERENCE_WEIGHTS`` over the members present in
    ``moments.assets``, renormalized):

    ``q_G = 252 · p_G μ_mix^ex`` (annualized excess), ``s_G² = Σ_k q_k² p_G Σ_k p_Gᵀ / (n_eff,k + κ_0)``,
    ``ω_G = 252 · s_G² · c_ω`` (daily Σ units) ⇔ ``Manual(std_ann = 252 · s_G · √c_ω)``.

    ``moments`` is a ``RegimeMoments`` (``None`` ⇒ every view inactive, ``"regime_unavailable"``).
    The caller must resolve the views on ``moments.assets`` (the covariance's eligible set).
    """
    names = [f"{spec.name}:{g}" for g in REGIME_TILT_GROUPS]
    if moments is None:
        return [Inactive(n, "regime_unavailable") for n in names]
    c_om = float(spec.params.get("confidence_scale", 1.0))
    if not (c_om > 0.0 and math.isfinite(c_om)):
        raise ValueError("regime_tilt confidence_scale must be finite and > 0")
    assets = tuple(moments.assets)
    out: list[ViewCandidate | Inactive] = []
    for g, name in zip(REGIME_TILT_GROUPS, names, strict=True):  # four groups (non-temporal)
        members = [a for a in assets if ASSET_GROUPS.get(asset_classes.get(a, ""), "") == g
                   and REFERENCE_WEIGHTS.get(a, 0.0) > 0.0]
        if not members:
            out.append(Inactive(name, "leg_ineligible"))
            continue
        raw = np.array([REFERENCE_WEIGHTS[a] for a in members])
        pos = {a: i for i, a in enumerate(assets)}
        p = np.zeros(len(assets))
        p[[pos[a] for a in members]] = raw / raw.sum()
        q_ann = TRADING_DAYS * float(p @ moments.mu_excess_mix)
        pvar_k = np.einsum("i,kij,j->k", p, moments.cov, p)
        s2 = float(np.sum(moments.q**2 * pvar_k / (moments.n_eff + moments.prior_obs)))
        if not s2 > 0.0:
            out.append(Inactive(name, "degenerate_view_portfolio"))
            continue
        std_ann = TRADING_DAYS * math.sqrt(s2 * c_om)
        leg = Leg(assets=tuple(members), weighting="explicit",
                  weights={a: float(REFERENCE_WEIGHTS[a]) for a in members})
        out.append(ViewCandidate(name, "absolute", leg, None, "signal", Manual(std_ann=std_ann),
                                 q_ann=q_ann, rationale=f"regime-mixture excess return of {g}: "
                                 f"{q_ann:+.2%} p.a. (view s.d. {std_ann:.2%})"))
    return out


# --------------------------------------------------------------------------- pick matrix


@dataclass(frozen=True)
class ViewRecord:
    name: str
    kind: str
    source: str
    method: str
    confidence: float | None
    std_ann: float | None
    q_ann: float
    score: float | None
    p: dict[str, float]
    rationale: str


@dataclass(frozen=True)
class PickSet:
    """``(P, Q, Ω)`` on the eligible set (daily units, Spec 07 §6.4)."""

    assets: tuple[str, ...]
    p: FloatArray  # (K, N')
    q: FloatArray  # (K,) daily excess
    omega: FloatArray  # (K,) diagonal, same units as Σ; 0 = certain view
    records: tuple[ViewRecord, ...]
    dropped: dict[str, str] = field(default_factory=dict)

    @property
    def k(self) -> int:
        return int(self.q.shape[0])


def _leg_vector(leg: Leg, assets: tuple[str, ...], w_eq: FloatArray,
                on_ineligible: str) -> FloatArray | None:
    pos = {a: i for i, a in enumerate(assets)}
    members = [a for a in leg.assets if a in pos]
    if not members or (on_ineligible == "drop" and len(members) < len(leg.assets)):
        return None
    if leg.weighting == "equal":
        raw = np.ones(len(members))
    elif leg.weighting == "equilibrium":
        raw = np.array([w_eq[pos[a]] for a in members])
        if raw.sum() <= 0.0:  # no equilibrium weight on the survivors: fall back to equal
            raw = np.ones(len(members))
    else:
        assert leg.weights is not None
        raw = np.array([leg.weights[a] for a in members])
    v = np.zeros(len(assets))
    v[[pos[a] for a in members]] = raw / raw.sum()
    return v


def build_pick_matrix(
    candidates: Sequence[ViewCandidate | Inactive],
    assets: Sequence[str],
    w_eq: npt.ArrayLike,
    cov: npt.ArrayLike,
    tau: float,
    *,
    default_uncertainty: Literal["he_litterman", "idzorek"] = "he_litterman",
    on_ineligible: Literal["renormalize", "drop"] = "renormalize",
    ic: float = VIEW_SIGNAL_IC,
) -> PickSet:
    """Resolve views on the eligible set into ``(P, Q, Ω)`` (Spec 07 §6.3–6.5).

    Absolute legs sum to +1; relative legs to ±1. ``C = 0`` removes a view exactly;
    a view portfolio with zero prior variance is dropped. Signal views get
    ``q = κ·σ_ann(p)·score``. Idzorek ``C`` uses the default 50 % only through
    ``default_uncertainty="idzorek"`` (⇒ He-Litterman ω).
    """
    el = tuple(assets)
    s = np.asarray(cov, dtype=np.float64)
    weq = np.asarray(w_eq, dtype=np.float64)
    names = [c.name for c in candidates]
    if len(set(names)) != len(names):
        raise ValueError(f"duplicate view names: {names}")
    dropped: dict[str, str] = {}
    rows: list[FloatArray] = []
    qs: list[float] = []
    oms: list[float] = []
    recs: list[ViewRecord] = []
    var_tol = VAR_FLOOR * float(np.max(np.diag(s))) if s.size else VAR_FLOOR
    for c in candidates:  # a handful of views (non-temporal)
        if isinstance(c, Inactive):
            dropped[c.name] = c.reason
            continue
        unc = c.uncertainty
        if unc is None:
            unc = HeLitterman() if default_uncertainty == "he_litterman" else Idzorek(confidence=0.5)
        if isinstance(unc, Idzorek) and unc.confidence == 0.0:
            dropped[c.name] = "zero_confidence"
            continue
        p = _leg_vector(c.long, el, weq, on_ineligible)
        if p is not None and c.short is not None:
            sh = _leg_vector(c.short, el, weq, on_ineligible)
            p = None if sh is None else p - sh
        if p is None:
            dropped[c.name] = "leg_ineligible"
            continue
        pvar = float(p @ s @ p)
        if pvar <= var_tol:
            dropped[c.name] = "degenerate_view_portfolio"
            continue
        if c.q_ann is not None:
            q_ann = c.q_ann
        else:
            assert c.score is not None
            q_ann = ic * math.sqrt(TRADING_DAYS * pvar) * c.score
        prior = tau * pvar
        if isinstance(unc, HeLitterman):
            om = prior
        elif isinstance(unc, Idzorek):
            om = (1.0 / unc.confidence - 1.0) * prior
        else:
            om = unc.std_ann**2 / TRADING_DAYS
        rows.append(p)
        qs.append(q_ann / TRADING_DAYS)
        oms.append(om)
        recs.append(ViewRecord(
            name=c.name, kind=c.kind, source=c.source, method=unc.method,
            confidence=unc.confidence if isinstance(unc, Idzorek) else None,
            std_ann=unc.std_ann if isinstance(unc, Manual) else None,
            q_ann=q_ann, score=c.score,
            p={a: float(x) for a, x in zip(el, p, strict=True) if x != 0.0},
            rationale=c.rationale))
    k = len(rows)
    return PickSet(assets=el, p=np.array(rows, dtype=np.float64).reshape(k, len(el)),
                   q=np.array(qs, dtype=np.float64), omega=np.array(oms, dtype=np.float64),
                   records=tuple(recs), dropped=dropped)
