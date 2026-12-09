"""Phase 5 evaluation entry points (Spec 10 §10): PIT weight histories, cache, return panel.

I/O at the edge. The Phase 4 allocation histories are recomputed through the public
allocation API (identical calls to ``scripts/run_regimes_phase4.py``) plus the annual-refit
runs of §9.3, and cached as Parquet under a git-ignored directory (A4). Later runs read the
cache directly.
"""

from __future__ import annotations

import datetime as dt
import hashlib
import json
import time
import warnings
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl

from quant_os.backtest.replay import WeightSchedule
from quant_os.core.errors import InsufficientDataError
from quant_os.data.loaders import load_returns, load_risk_free
from quant_os.data.settings import Settings

ASSETS: tuple[str, ...] = ("SPY", "IWM", "EFA", "EEM", "SHY", "IEF", "TLT", "TIP", "LQD", "HYG", "EMB", "VNQ",
                           "GLD", "DBC")
CACHE_VERSION = "spec10-v1"
DEFAULT_CACHE_DIR = Path("reports") / "cache" / "phase5"  # reports/ and *.parquet are git-ignored
ANNUAL_VARIANTS = ("b) Σ_mix", "d) Σ_mix + VT(SHY)", "f) BL regime_tilt + VT(SHY)")  # §9.3


def cache_key(as_of: dt.date, alloc_start: dt.date, hist_start: dt.date) -> str:
    """Hash of everything that determines the cached histories."""
    from quant_os.regimes.models import RegimeSpec

    payload = {"version": CACHE_VERSION, "as_of": str(as_of), "alloc_start": str(alloc_start),
               "hist_start": str(hist_start), "assets": ASSETS, "regime_spec": RegimeSpec().model_dump(mode="json")}
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()[:16]


def _history_rows(variant: str, refit: str, h: Any) -> pl.DataFrame:
    k = h.dates.shape[0]
    base = pl.DataFrame({
        "variant": [variant] * k, "method": [h.method] * k, "preset": [h.preset] * k, "refit": [refit] * k,
        "date": h.dates.astype("datetime64[D]"),
        "ex_ante_vol": [r.ex_ante.vol_ann for r in h.results],
        "vt_scale": [float(r.extras.get("vt_scale", np.nan)) for r in h.results],
        "turnover_decision": h.turnover.astype(np.float64),
    })
    w = pl.DataFrame({a: h.weights[:, j] for j, a in enumerate(h.assets)})
    return pl.concat([base, w], how="horizontal")


def _regime_rows(refit: str, rh: Any) -> pl.DataFrame:
    k = rh.filtered.shape[1]
    return pl.DataFrame({"refit": [refit] * rh.dates.shape[0], "date": rh.dates.astype("datetime64[D]"),
                         **{f"p{i}": rh.filtered[:, i] for i in range(k)},
                         **{f"q{i}": rh.predicted[:, i] for i in range(k)}})


def build_phase4_cache(as_of: dt.date, cache_dir: Path, *, alloc_start: dt.date = dt.date(2008, 1, 1),
                       hist_start: dt.date = dt.date(2005, 1, 1), settings: Settings | None = None,
                       log: Any = print) -> Path:
    """Recompute the Phase 4 histories (monthly refit) and the annual-refit runs; write Parquet.

    Same calls as ``scripts/run_regimes_phase4.py`` (Spec 08 §12.1, Rev 1 R2/R4). Returns the
    cache sub-directory.
    """
    from quant_os.api.allocation import allocation_histories
    from quant_os.api.regimes import regime_features, regime_history
    from quant_os.optimizers import GMVSpec, HRPSpec, RiskBudgetSpec, constraint_preset
    from quant_os.optimizers.base import MeanVarianceSpec
    from quant_os.optimizers.black_litterman import BlackLittermanSpec, EquilibriumSpec
    from quant_os.optimizers.policies import RegimeBlendPolicy, VolTargetOverlay
    from quant_os.optimizers.views import SignalViewSpec
    from quant_os.regimes.models import RegimeSpec

    settings = settings or Settings()
    t0 = time.perf_counter()
    out = cache_dir / f"{as_of}_{cache_key(as_of, alloc_start, hist_start)}"
    out.mkdir(parents=True, exist_ok=True)
    warnings.simplefilter("ignore")
    spec = RegimeSpec()
    spec_a = spec.model_copy(update={"hmm": spec.hmm.model_copy(update={"refit": "annual"})})
    feats = regime_features(as_of, spec, settings=settings)
    hist = regime_history(hist_start, as_of, spec, features=feats, settings=settings)
    log(f"  regime history (monthly refit): {hist.dates.shape[0]} dates, {time.perf_counter() - t0:.0f}s")
    hist_a = regime_history(hist_start, as_of, spec_a, features=feats, settings=settings)
    log(f"  regime history (annual refit): {hist_a.dates.shape[0]} dates, {time.perf_counter() - t0:.0f}s")
    presets = {"long_only": constraint_preset("long_only"), "policy": constraint_preset("policy")}
    sigma_specs = {"ERC": RiskBudgetSpec(), "HRP": HRPSpec(), "GMV": GMVSpec()}
    mv = {"MV(BL eq)": MeanVarianceSpec(cov_source="prior")}
    tilt_specs = {"MV(BL tilt)": MeanVarianceSpec(cov_source="prior")}
    tilt = BlackLittermanSpec(views=(SignalViewSpec(name="regime_tilt", signal="regime_tilt"),))
    end = hist.dates[-1].astype(dt.date)
    kw: dict[str, Any] = {"scenarios": "none", "settings": settings}

    def regime_runs(h: Any, rspec: Any, label: str) -> dict:
        pol = {"b) Σ_mix": None, "c) regime_blend": RegimeBlendPolicy(), "d) Σ_mix + VT(SHY)": VolTargetOverlay(),
               "e) BL regime_tilt on Σ_mix": None, "f) BL regime_tilt + VT(SHY)": VolTargetOverlay()}[label]
        common = dict(regime=rspec, policy=pol, regime_history_=h, **kw)
        if label.startswith(("e)", "f)")):
            return allocation_histories(ASSETS, alloc_start, end, tilt_specs, presets, return_model=tilt, **common)
        r = {} if label.startswith("d)") else allocation_histories(ASSETS, alloc_start, end, sigma_specs, presets,
                                                                   **common)
        r |= allocation_histories(ASSETS, alloc_start, end, mv, presets, return_model=EquilibriumSpec(), **common)
        return r

    frames: list[pl.DataFrame] = []
    a = allocation_histories(ASSETS, alloc_start, end, sigma_specs, presets, **kw)
    a |= allocation_histories(ASSETS, alloc_start, end, mv, presets, return_model=EquilibriumSpec(), **kw)
    frames += [_history_rows("a) Σ window", "none", h) for h in a.values()]
    log(f"  a) Σ window: {time.perf_counter() - t0:.0f}s")
    labels = ("b) Σ_mix", "c) regime_blend", "d) Σ_mix + VT(SHY)", "e) BL regime_tilt on Σ_mix",
              "f) BL regime_tilt + VT(SHY)")
    for label in labels:  # five regime variants (non-temporal)
        frames += [_history_rows(label, "monthly", h) for h in regime_runs(hist, spec, label).values()]
        log(f"  {label} (monthly refit): {time.perf_counter() - t0:.0f}s")
    for label in ANNUAL_VARIANTS:  # §9.3 refit sensitivity (non-temporal)
        frames += [_history_rows(label, "annual", h) for h in regime_runs(hist_a, spec_a, label).values()]
        log(f"  {label} (annual refit): {time.perf_counter() - t0:.0f}s")
    pl.concat(frames, how="vertical").write_parquet(out / "schedules.parquet")
    pl.concat([_regime_rows("monthly", hist), _regime_rows("annual", hist_a)]).write_parquet(out / "regimes.parquet")
    (out / "manifest.json").write_text(json.dumps({
        "version": CACHE_VERSION, "as_of": str(as_of), "alloc_start": str(alloc_start), "hist_start": str(hist_start),
        "assets": ASSETS, "built": dt.datetime.now().isoformat(timespec="seconds"),
        "seconds": round(time.perf_counter() - t0, 1)}, indent=2), encoding="utf-8")
    log(f"  cache written to {out} in {time.perf_counter() - t0:.0f}s")
    return out


def cache_path(as_of: dt.date, cache_dir: Path, *, alloc_start: dt.date = dt.date(2008, 1, 1),
               hist_start: dt.date = dt.date(2005, 1, 1)) -> Path:
    return cache_dir / f"{as_of}_{cache_key(as_of, alloc_start, hist_start)}"


def phase4_cache(as_of: dt.date, cache_dir: Path = DEFAULT_CACHE_DIR, *, rebuild: bool = False,
                 cache_only: bool = False, settings: Settings | None = None, log: Any = print, **kw: Any) -> Path:
    """Cache directory for ``as_of``: reuse if complete, else build (``cache_only`` → error)."""
    path = cache_path(as_of, cache_dir, **kw)
    ready = all((path / f).exists() for f in ("schedules.parquet", "regimes.parquet", "manifest.json"))
    if ready and not rebuild:
        log(f"  reusing cache {path}")
        return path
    if cache_only:
        raise FileNotFoundError(f"no complete Phase 5 cache at {path} (run without --cache-only)")
    return build_phase4_cache(as_of, cache_dir, settings=settings, log=log, **kw)


def load_schedules(path: Path) -> dict[tuple[str, str, str, str], WeightSchedule]:
    """``(variant, method, preset, refit) → WeightSchedule`` from a cache directory."""
    df = pl.read_parquet(path / "schedules.parquet")
    out: dict[tuple[str, str, str, str], WeightSchedule] = {}
    for key, g in df.sort("date").group_by(["variant", "method", "preset", "refit"], maintain_order=True):
        v, m, p, r = (str(x) for x in key)
        out[(v, m, p, r)] = WeightSchedule(
            label=f"{v} | {m} | {p}" + ("" if r in ("none", "monthly") else f" | {r} refit"),
            dates=g["date"].to_numpy().astype("datetime64[D]"), assets=ASSETS,
            weights=g.select(ASSETS).to_numpy(), ex_ante_vol=g["ex_ante_vol"].to_numpy(),
            vt_scale=g["vt_scale"].to_numpy(), turnover_decision=g["turnover_decision"].to_numpy())
    return out


def load_regimes(path: Path) -> dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """``refit → (dates, filtered (J×K), predicted (J×K))``."""
    df = pl.read_parquet(path / "regimes.parquet")
    out: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
    for refit in ("monthly", "annual"):  # two refit cadences
        g = df.filter(pl.col("refit") == refit).sort("date")
        pc = [c for c in g.columns if c.startswith("p")]
        qc = [c for c in g.columns if c.startswith("q")]
        out[refit] = (g["date"].to_numpy().astype("datetime64[D]"), g.select(pc).to_numpy(), g.select(qc).to_numpy())
    return out


def evaluation_panel(start: dt.date, as_of: dt.date, assets: Sequence[str] = ASSETS,
                     settings: Settings | None = None) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Daily simple returns ``(T × N)``, DTB3 ``r_f (T,)`` and sessions, as known at ``as_of``.

    Trailing sessions where **no** asset has a return yet (prices not loaded for the last
    calendar session) are dropped; ``r_f`` NaNs are rejected.
    """
    settings = settings or Settings()
    panel = load_returns(assets, start, as_of, kind="simple", as_of=as_of, settings=settings)
    r = panel.values
    dates = panel.dates.astype("datetime64[D]")
    has = ~np.all(np.isnan(r), axis=1)
    last = int(np.flatnonzero(has)[-1]) + 1
    r, dates = r[:last], dates[:last]
    rf = load_risk_free(start, as_of, as_of=as_of, settings=settings)
    rfd = rf.dates.astype("datetime64[D]")
    pos = np.searchsorted(rfd, dates)
    if np.any(pos >= rfd.shape[0]) or np.any(rfd[np.minimum(pos, rfd.shape[0] - 1)] != dates):
        raise InsufficientDataError("risk-free series does not cover the return sessions")
    rfv = rf.values[pos]
    if np.any(np.isnan(rfv)):
        raise InsufficientDataError("risk-free rate missing inside the evaluation window")
    return dates, r, rfv


def static_schedule(label: str, dates: np.ndarray, sessions: np.ndarray, returns: np.ndarray,
                    target: Mapping[str, float] | None, assets: Sequence[str] = ASSETS) -> WeightSchedule:
    """Benchmark schedule (Spec 10 §4.2) rebalanced at ``dates``.

    ``target`` weights renormalized over assets with a valid return at ``t_k`` (listed);
    ``None`` = equal weight over those assets.
    """
    pos = np.searchsorted(sessions, dates)
    valid = ~np.isnan(returns[pos])  # (K, N): listed and priced at t_k
    base = np.ones(len(assets)) if target is None else np.array([target.get(a, 0.0) for a in assets])
    w = valid * base
    tot = w.sum(1, keepdims=True)
    if np.any(tot <= 0):
        raise InsufficientDataError(f"{label}: no eligible benchmark asset at some decision date")
    return WeightSchedule(label=label, dates=dates, assets=tuple(assets), weights=w / tot)
