"""Phase 4 regime report (Spec 08 §12).

Usage
-----
    uv run python scripts/run_regimes_phase4.py --as-of 2026-12-09 --out reports/

At ``as_of``: PIT features (realtime, vintage-consistent transforms), K-selection
(K ∈ {2,3,4} × {diag, full}), the default 3-state diagonal HMM in detail, filtered vs
smoothed (hindsight) probabilities, regime-conditional moments. History: month-ends
from ``--hist-start``, refit monthly (and annually for comparison). Allocations from
``--alloc-start`` under ``long_only`` / ``policy``: ERC, HRP, GMV and MV(BL equilibrium),
each with (a) unconditional Σ, (b) Σ_mix, (c) regime_blend; (d) Σ_mix + vol-target overlay
on SHY for MV only (Rev 1 R4); (e) MV on BL with the ``regime_tilt`` views and (f) (e) + overlay. Reads the local DuckDB only
(no FRED / Tiingo call). No realized performance (Phase 5).
"""

from __future__ import annotations

import argparse
import datetime as dt
import html as html_lib
import sys
import time
import warnings
from pathlib import Path
from typing import Any

import numpy as np
import plotly.io as pio
import polars as pl

from quant_os.api.allocation import allocation_histories, optimization_inputs
from quant_os.api.regimes import regime_features, regime_history
from quant_os.core.macro_pit import long_panel
from quant_os.data.loaders import load_macro_rows
from quant_os.optimizers import GMVSpec, HRPSpec, RiskBudgetSpec, constraint_preset
from quant_os.optimizers.base import MeanVarianceSpec
from quant_os.optimizers.black_litterman import BlackLittermanSpec, EquilibriumSpec
from quant_os.optimizers.policies import RegimeBlendPolicy, VolTargetOverlay
from quant_os.optimizers.views import SignalViewSpec
from quant_os.regimes.hmm import fit_hmm, hmm_smoother, used_columns
from quant_os.regimes.models import HMMSpec, RegimeSpec
from quant_os.regimes.state import regime_state
from quant_os.viz.regimes import (
    feature_quality_figure,
    regime_allocation_figure,
    regime_correlation_figure,
    regime_moments_figure,
    regime_probability_figure,
    state_names,
    state_profile_figure,
    transition_figure,
)

ASSETS = ("SPY", "IWM", "EFA", "EEM", "SHY", "IEF", "TLT", "TIP", "LQD", "HYG", "EMB", "VNQ", "GLD", "DBC")
CRISIS_DATES = (("GFC: Lehman", "2008-09-30"), ("GFC: trough", "2008-12-31"), ("GFC: Mar-09", "2009-03-31"),
                ("Covid: Mar-20", "2020-03-31"), ("Covid: Apr-20", "2020-04-30"), ("2022: Jun", "2022-06-30"),
                ("2022: Oct", "2022-10-31"), ("Shutdown: Oct-25", "2025-10-31"), ("Shutdown: Nov-25", "2025-11-28"),
                ("Shutdown: Dec-25", "2025-12-31"), ("Shutdown: Jan-26", "2026-01-30"), ("Nov-26", "2026-11-30"))
CSS = """body{font-family:Inter,-apple-system,Segoe UI,Roboto,sans-serif;color:#191919;max-width:1180px;margin:24px auto;
padding:0 16px}h1{font-size:24px}h2{font-size:18px;margin-top:32px;border-bottom:1px solid #e6e6e6}
table{border-collapse:collapse;font-size:12px;margin:8px 0}td,th{border-bottom:1px solid #e6e6e6;padding:3px 8px;
text-align:right}th{background:#fafafa}td:first-child,th:first-child{text-align:left}p{font-size:13px;color:#444}"""


def _args(argv: list[str] | None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--as-of", type=dt.date.fromisoformat, default=dt.date(2026, 12, 9))
    p.add_argument("--hist-start", type=dt.date.fromisoformat, default=dt.date(2005, 1, 1))  # Rev 1 R3
    p.add_argument("--alloc-start", type=dt.date.fromisoformat, default=dt.date(2008, 1, 1))
    p.add_argument("--out", type=Path, default=Path("reports"))
    p.add_argument("--skip-allocations", action="store_true")
    return p.parse_args(argv)


def _table(df: pl.DataFrame, pct: set[str] = frozenset(), dec: int = 3) -> str:  # type: ignore[assignment]
    head = "".join(f"<th>{html_lib.escape(c)}</th>" for c in df.columns)
    body = []
    for row in df.iter_rows():
        cells = []
        for c, v in zip(df.columns, row, strict=True):
            if isinstance(v, float):
                cells.append(f"{v:.1%}" if c in pct else f"{v:.{dec}f}")
            else:
                cells.append(html_lib.escape(str(v)))
        body.append("<tr>" + "".join(f"<td>{x}</td>" for x in cells) + "</tr>")
    return f"<table><tr>{head}</tr>{''.join(body)}</table>"


def _naive_ip(as_of: dt.date) -> tuple[np.ndarray, np.ndarray]:
    """Naive 'realtime panel, then YoY' INDPRO growth (the D2 counterexample, for display)."""
    rows, st, cal = load_macro_rows(["INDPRO"], as_of=as_of)
    month_ends = cal.filter(cal >= dt.date(2022, 1, 1)).to_frame("date").group_by(
        pl.col("date").dt.truncate("1mo").alias("m")).agg(pl.col("date").max()).sort("date")["date"]
    lp = long_panel(rows, month_ends, cal, ("INDPRO",), st, mode="realtime", as_of=as_of)
    lp = lp.sort("date")
    v = lp["value"].to_numpy().astype(float)
    yoy = np.full(v.shape[0], np.nan)
    yoy[12:] = np.log(v[12:]) - np.log(v[:-12])
    return lp["date"].to_numpy(), yoy


def main(argv: list[str] | None = None) -> int:  # noqa: PLR0915 - linear report script
    args = _args(argv)
    args.out.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    warnings.simplefilter("ignore")
    spec = RegimeSpec()
    feats = regime_features(args.as_of, spec)
    feats.frame().write_csv(args.out / "regime_features.csv")
    print(f"features: {feats.n} regime dates, last {feats.dates[-1]} (partial={feats.partial_last})")

    # ---- K selection
    ksel = []
    for k in (2, 3, 4):  # model grid (non-temporal)
        for cov in ("diag", "full"):
            p = fit_hmm(feats, HMMSpec(n_states=k, covariance_type=cov))
            ksel.append({"K": k, "cov": cov, "loglik": p.loglik, "BIC": p.bic, "AIC": p.aic,
                         "converged": p.converged, "n_iter": p.n_iter})
    ksel_df = pl.DataFrame(ksel).sort("BIC")

    # ---- state at as_of
    state = regime_state(feats, spec)
    par = state.params
    x = used_columns(feats, par)
    smoothed = hmm_smoother(x, par)
    names = state_names(par.n_states)
    prof = pl.DataFrame({"state": names, "stress_score": par.stress_scores,
                         "duration_m": par.expected_durations(), "stationary": par.stationary(),
                         **{f: par.means_original()[:, i] for i, f in enumerate(par.features)}})

    # ---- history (PIT)
    t1 = time.perf_counter()
    hist = regime_history(args.hist_start, args.as_of, spec, features=feats)
    hist_a = regime_history(args.hist_start, args.as_of,
                            spec.model_copy(update={"hmm": spec.hmm.model_copy(update={"refit": "annual"})}),
                            features=feats, keep_states=False)
    print(f"regime history: {hist.dates.shape[0]} dates in {time.perf_counter() - t1:.0f}s")
    hist.frame().write_csv(args.out / "regime_history.csv")
    fdates = feats.dates
    pos = {d: i for i, d in enumerate(fdates)}
    hidx = np.array([pos[d] for d in hist.dates])
    share = pl.DataFrame({
        "state": names,
        "PIT (monthly refit)": np.bincount(hist.filtered.argmax(1), minlength=par.n_states) / hist.dates.shape[0],
        "PIT (annual refit)": np.bincount(hist_a.filtered.argmax(1), minlength=par.n_states) / hist_a.dates.shape[0],
        "in-sample filtered": np.bincount(state.filtered_path[hidx].argmax(1), minlength=par.n_states) / hidx.size,
        "smoothed (hindsight)": np.bincount(smoothed[hidx].argmax(1), minlength=par.n_states) / hidx.size})
    gap = float(np.abs(hist.filtered - smoothed[hidx]).sum(1).mean() / 2)
    crisis = []
    hpos = {d: i for i, d in enumerate(hist.dates)}
    for label, d in CRISIS_DATES:  # a dozen fixed dates
        dd = np.datetime64(d, "D")
        if dd not in hpos:
            continue
        j = hpos[dd]
        crisis.append({"event": label, "date": d, "PIT state": names[int(hist.filtered[j].argmax())],
                       "PIT p(stress)": float(hist.filtered[j, -1]), "PIT p(calm)": float(hist.filtered[j, 0]),
                       "smoothed p(stress)": float(smoothed[pos[dd], -1]),
                       "missing features": ", ".join(c for c, v in zip(feats.columns, feats.values[pos[dd]], strict=True)
                                                     if not np.isfinite(v)) or "-"})
    crisis.append({"event": "as_of (partial month)", "date": str(args.as_of), "PIT state": names[int(state.filtered.argmax())],
                   "PIT p(stress)": float(state.filtered[-1]), "PIT p(calm)": float(state.filtered[0]),
                   "smoothed p(stress)": float(smoothed[-1, -1]),
                   "missing features": ", ".join(c for c, o in zip(feats.columns, state.observed_mask_t, strict=True)
                                                 if not o) or "-"})
    crisis_df = pl.DataFrame(crisis)
    sh_rows = []
    for d in ("2025-09-30", "2025-10-31", "2025-11-28", "2025-12-31", "2026-01-30", "2026-10-30", "2026-11-30"):
        j = pos[np.datetime64(d, "D")]
        sh_rows.append({"date": d, **{f"{c}": (f"{feats.values[j, i]:.4f} (age {feats.age_sessions[j, i]})"
                                                if np.isfinite(feats.values[j, i]) else "NaN")
                                       for i, c in enumerate(feats.columns) if c in ("ip_yoy", "unemp_gap", "cpi_yoy")}})
    j = feats.n - 1
    sh_rows.append({"date": f"{args.as_of} (as_of)", **{c: (f"{feats.values[j, i]:.4f} (age {feats.age_sessions[j, i]})"
                                                          if np.isfinite(feats.values[j, i]) else "NaN")
                                                      for i, c in enumerate(feats.columns)
                                                      if c in ("ip_yoy", "unemp_gap", "cpi_yoy")}})
    shutdown_df = pl.DataFrame(sh_rows)
    bf = pl.DataFrame({"feature": list(feats.columns),
                       "missing (all)": list(feats.missing_share().values()),
                       "lag_assumed (1991-)": list(feats.lag_assumed_share().values()),
                       "lag_assumed (2005-)": list(feats.lag_assumed_share(dt.date(2005, 1, 1)).values()),
                       "lag_assumed (2010-)": list(feats.lag_assumed_share(dt.date(2010, 1, 1)).values())})

    # ---- moments at the last month-end
    t_m = hist.dates[-1].astype(dt.date)
    inp = optimization_inputs(ASSETS, t_m, regime=spec, regime_state=hist.states[-1], scenarios="none")
    mom = inp.regime.moments  # type: ignore[union-attr]
    a = list(mom.assets)
    mom_df = pl.DataFrame({"asset": a, **{f"vol_{n}": np.sqrt(np.diag(mom.cov[k]) * 252) for k, n in enumerate(names)},
                           "vol_uncond": np.sqrt(np.diag(mom.cov_uncond) * 252),
                           "vol_mixture": np.sqrt(np.diag(mom.cov_mix) * 252),
                           **{f"mu_ex_{n}": mom.mu_excess[k] * 252 for k, n in enumerate(names)}})
    mom_df.write_csv(args.out / "regime_moments_asof.csv")
    pi, pt = a.index("SPY"), a.index("TLT")
    sb = {n: float(mom.corr(k)[pi, pt]) for k, n in enumerate(names)}

    figs: list[tuple[str, Any]] = [
        ("Regime probabilities", regime_probability_figure(hist, state.filtered_path, smoothed, fdates)),
        ("State profiles", state_profile_figure(par)),
        ("Transitions", transition_figure(par, hist)),
        ("Feature quality", feature_quality_figure(feats, _naive_ip(args.as_of))),
        ("Regime correlations", regime_correlation_figure(mom)),
        ("Regime moments", regime_moments_figure(mom)),
    ]

    alloc_df = None
    if not args.skip_allocations:
        t2 = time.perf_counter()
        presets = {"long_only": constraint_preset("long_only"), "policy": constraint_preset("policy")}
        sigma_specs = {"ERC": RiskBudgetSpec(), "HRP": HRPSpec(), "GMV": GMVSpec()}
        mv = {"MV(BL eq)": MeanVarianceSpec(cov_source="prior")}
        common = {"scenarios": "none", "settings": None}
        runs: dict[str, dict] = {}
        end = hist.dates[-1].astype(dt.date)
        kw = dict(common)
        kw.pop("settings")
        runs["a) Σ window"] = allocation_histories(ASSETS, args.alloc_start, end, sigma_specs, presets, **kw)
        runs["a) Σ window"] |= allocation_histories(ASSETS, args.alloc_start, end, mv, presets,
                                                   return_model=EquilibriumSpec(), **kw)
        for label, pol in (("b) Σ_mix", None), ("c) regime_blend", RegimeBlendPolicy()),
                           ("d) Σ_mix + VT(SHY)", VolTargetOverlay())):  # three variants
            # Rev 1 R4: the vol-target overlay is applied to the higher-risk MV / BL allocations only
            r = {} if isinstance(pol, VolTargetOverlay) else allocation_histories(
                ASSETS, args.alloc_start, end, sigma_specs, presets, regime=spec, policy=pol,
                regime_history_=hist, **kw)
            r |= allocation_histories(ASSETS, args.alloc_start, end, mv, presets, regime=spec, policy=pol,
                                      regime_history_=hist, return_model=EquilibriumSpec(), **kw)
            runs[label] = r
            print(f"  {label}: {time.perf_counter() - t2:.0f}s")
        tilt = BlackLittermanSpec(views=(SignalViewSpec(name="regime_tilt", signal="regime_tilt"),))
        runs["e) BL regime_tilt on Σ_mix"] = allocation_histories(
            ASSETS, args.alloc_start, end, {"MV(BL tilt)": MeanVarianceSpec(cov_source="prior")}, presets,
            regime=spec, regime_history_=hist, return_model=tilt, **kw)
        runs["f) BL regime_tilt + VT(SHY)"] = allocation_histories(
            ASSETS, args.alloc_start, end, {"MV(BL tilt)": MeanVarianceSpec(cov_source="prior")}, presets,
            regime=spec, regime_history_=hist, return_model=tilt, policy=VolTargetOverlay(), **kw)
        print(f"allocations in {time.perf_counter() - t2:.0f}s")
        rows, frames = [], []
        ref = None
        for variant, hs in runs.items():  # five variants × specs × presets (discrete)
            for (method, preset), h in hs.items():
                key = (method.split("+")[0], preset)
                if variant.startswith("a)") and ref is None:
                    ref = {}
                if variant.startswith("a)"):
                    ref[key] = h  # type: ignore[index]
                sp = h.assets.index("SHY")
                w_mean = h.weights.mean(0)
                base = ref.get((key[0], preset)) if ref else None  # type: ignore[union-attr]
                act = np.nan
                if base is not None and not variant.startswith("a)"):
                    common_d, i1, i2 = np.intersect1d(h.dates, base.dates, return_indices=True)
                    act = float(0.5 * np.abs(h.weights[i1] - base.weights[i2]).sum(1).mean())
                rows.append({"variant": variant, "method": method, "preset": preset, "months": h.dates.shape[0],
                             "SHY mean": float(w_mean[sp]), "equity mean": float(w_mean[:4].sum()),
                             "govt mean": float(w_mean[4:8].sum()), "credit mean": float(w_mean[8:11].sum()),
                             "real mean": float(w_mean[11:].sum()),
                             "active vs (a)": act,
                             "turnover mean": float(np.nanmean(h.turnover)),
                             "ex-ante vol median": float(np.median([r.ex_ante.vol_ann for r in h.results])),
                             "vt_scale median": float(np.nanmedian([r.extras.get("vt_scale", np.nan) for r in h.results]))
                             if variant.startswith(("d)", "f)")) else np.nan})
                fr = h.frame().with_columns(pl.lit(variant).alias("variant"))
                frames.append(fr)
        alloc_df = pl.DataFrame(rows)
        pl.concat(frames, how="diagonal_relaxed").write_csv(args.out / "regime_allocations.csv")
        alloc_df.write_csv(args.out / "regime_allocation_summary.csv")
        sel = {f"{v} {m}": h for v, hs in runs.items() for (m, p), h in hs.items()
               if p == "policy" and m.startswith("MV(")}
        figs.append(("Dynamic allocation — MV / Black-Litterman, policy preset", regime_allocation_figure(sel)))

    pct_cols = {"PIT (monthly refit)", "PIT (annual refit)", "in-sample filtered", "smoothed (hindsight)",
                "PIT p(stress)", "PIT p(calm)", "smoothed p(stress)", "missing (all)", "lag_assumed (1991-)",
                "lag_assumed (2005-)", "lag_assumed (2010-)", "stationary", "SHY mean", "equity mean", "govt mean",
                "credit mean", "real mean", "active vs (a)", "turnover mean", "ex-ante vol median",
                "vt_scale median"} | {c for c in mom_df.columns if c.startswith(("vol_", "mu_ex_"))}
    parts = [f"<h1>Phase 4 — Macro regimes &amp; dynamic allocation (Spec 08)</h1>"
             f"<p>As of {args.as_of} (κ = {args.as_of - dt.timedelta(days=1)}). Features macro_market_v1, realtime, "
             f"vintage-consistent; Gaussian HMM K = 3, diagonal, expanding window, canonical labels by stress score. "
             f"Outward signal is filtered / predicted only; smoothed curves are hindsight diagnostics. "
             f"Mean PIT vs smoothed total-variation gap: {gap:.1%}. SPY–TLT correlation by regime: "
             f"{', '.join(f'{k} {v:+.2f}' for k, v in sb.items())}. No realized performance (Phase 5).</p>",
             "<h2>K selection (as_of fit)</h2>", _table(ksel_df, dec=1),
             "<h2>State profile (original units)</h2>", _table(prof, {"stationary"}, 4),
             "<h2>Share of months per state</h2>", _table(share, pct_cols),
             "<h2>Regimes vs crises and today</h2>", _table(crisis_df, pct_cols),
             "<h2>Shutdown handling (monthly features with age in sessions)</h2>", _table(shutdown_df),
             "<h2>Backfill (is_lag_assumed) and missing shares</h2>", _table(bf, pct_cols),
             "<h2>Regime moments at the last month-end</h2>", _table(mom_df, pct_cols)]
    if alloc_df is not None:
        parts += ["<h2>Dynamic allocation comparison</h2>", _table(alloc_df, pct_cols)]
    first = True
    for title, fig in figs:
        parts.append(f"<h2>{html_lib.escape(title)}</h2>")
        parts.append(pio.to_html(fig, include_plotlyjs=first, full_html=False, config={"displaylogo": False}))
        first = False
    page = (f"<!doctype html><html><head><meta charset='utf-8'><title>Phase 4 regimes</title>"
            f"<style>{CSS}</style></head><body>{''.join(parts)}</body></html>")
    (args.out / "regimes_phase4.html").write_text(page, encoding="utf-8")
    with pl.Config(tbl_rows=80, tbl_cols=20, tbl_width_chars=260, float_precision=4):
        print(ksel_df)
        print(prof)
        print(share)
        print(f"mean PIT-smoothed TV gap: {gap:.4f}; SPY-TLT corr by regime: {sb}")
        print(crisis_df)
        print(shutdown_df)
        print(bf)
        print(mom_df)
        if alloc_df is not None:
            print(alloc_df)
    print(f"wrote {args.out / 'regimes_phase4.html'} in {time.perf_counter() - t0:.0f}s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
