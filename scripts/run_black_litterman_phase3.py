"""Phase 3 Black-Litterman / mean-variance report (Spec 07 §12).

Usage
-----
    uv run python scripts/run_black_litterman_phase3.py --as-of 2026-12-07 --out reports/

At the last month-end ``t``: equilibrium priors under four ``w_eq`` sources, the
Black-Litterman posterior with the illustrative views (three PIT signal views +
the static file view dated ``t``), per-view impact, χ² consistency, Idzorek confidence
sweeps, weights under ``long_only`` / ``policy`` and mean-variance frontiers. History
(month-ends from ``--start``): MV utility (γ = δ) on the equilibrium prior, on BL with
**signal views only** (no static view is backdated) and on the 756-session historical
mean (γ = 2.5), to show the stability gap (Michaud 1989). No realized performance.

Writes ``reports/black_litterman_phase3.html``, ``reports/bl_posterior_asof.csv``,
``reports/bl_history.csv`` and ``reports/bl_summary.csv``.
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

from quant_os.api import (
    allocation_histories,
    asset_class_map,
    month_end_sessions,
    optimization_inputs,
)
from quant_os.core.constants import TRADING_DAYS
from quant_os.data.registry import ASSET_GROUPS
from quant_os.data.settings import Settings
from quant_os.optimizers import (
    BlackLittermanSpec,
    CVaRSpec,
    EqualWeightSpec,
    EquilibriumSpec,
    GMVSpec,
    HistoricalMeanSpec,
    HRPSpec,
    MeanVarianceSpec,
    PickSet,
    PriorSpec,
    RiskBudgetSpec,
    SignalViewSpec,
    allocate,
    black_litterman,
    check_feasibility,
    constraint_preset,
    default_signal_views,
    idzorek_omega,
    load_view_file,
    mv_frontier,
    utility_weights,
)
from quant_os.risk.specs import CovarianceSpec, LedoitWolfSpec
from quant_os.viz.black_litterman import (
    confidence_sweep_figure,
    mv_frontier_figure,
    prior_comparison_figure,
    prior_posterior_figure,
    stability_figure,
    view_consistency_figure,
    view_impact_figure,
)
from quant_os.viz.optimizers import (
    concentration_figure,
    turnover_figure,
    weights_comparison_figure,
    weights_history_figure,
)

UNIVERSE = ("SPY", "IWM", "EFA", "EEM", "VNQ", "SHY", "IEF", "TLT", "TIP", "LQD",
            "HYG", "EMB", "GLD", "DBC")
VIEW_FILE = Path("config/views/illustrative.toml")
PRESETS = {"long_only": constraint_preset("long_only"), "policy": constraint_preset("policy")}
CSS = """
:root{--text:#191919;--muted:#666;--line:#e6e6e6;--bg:#fff}
body{background:var(--bg);color:var(--text);font-family:Inter,-apple-system,Segoe UI,Roboto,sans-serif;
max-width:1180px;margin:24px auto;padding:0 16px;line-height:1.45}
h1{font-size:22px;margin:0 0 4px} h2{font-size:17px;margin:32px 0 6px} p{color:var(--muted);margin:4px 0 12px}
.scroll{overflow-x:auto} table{border-collapse:collapse;font-size:13px;width:100%;font-variant-numeric:tabular-nums}
th,td{padding:6px 8px;border-bottom:1px solid var(--line);text-align:right;white-space:nowrap}
thead th{color:var(--muted);font-weight:600} thead th:first-child,thead th:nth-child(2){text-align:left}
tbody td:first-child,tbody td:nth-child(2){text-align:left;font-weight:600}
"""


def _args(argv: list[str] | None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--as-of", type=dt.date.fromisoformat, default=dt.date.today())
    p.add_argument("--start", type=dt.date.fromisoformat, default=dt.date(2006, 1, 1))
    p.add_argument("--out", type=Path, default=Path("reports"))
    p.add_argument("--no-history", action="store_true", help="single-date sections only")
    return p.parse_args(argv)


def _table(df: pl.DataFrame, pct: set[str], dec: set[str]) -> str:
    head = "".join(f"<th>{html_lib.escape(c)}</th>" for c in df.columns)
    body = []
    for row in df.iter_rows():
        cells = []
        for c, v in zip(df.columns, row, strict=True):
            if v is None or (isinstance(v, float) and np.isnan(v)):
                s = "–"
            elif c in pct:
                s = f"{v:.2%}"
            elif c in dec:
                s = f"{v:.3f}"
            else:
                s = html_lib.escape(str(v))
            cells.append(f"<td>{s}</td>")
        body.append("<tr>" + "".join(cells) + "</tr>")
    return f"<div class='scroll'><table><thead><tr>{head}</tr></thead><tbody>{''.join(body)}</tbody></table></div>"


def _bl_spec(views: tuple[Any, ...], *, he_litterman: bool = False,
             file: Path | None = VIEW_FILE) -> BlackLittermanSpec:
    if he_litterman:  # same views, uncertainty left to the He-Litterman default
        views = tuple(v.model_copy(update={"uncertainty": None}) for v in views)
        file_views = () if file is None else tuple(v.model_copy(update={"uncertainty": None})
                                                   for v in load_view_file(file))
        return BlackLittermanSpec(views=views + file_views)
    return BlackLittermanSpec(views=views, views_file=file)


def _sweeps(bl, rc_by_preset, n: int = 11) -> dict[str, dict[str, tuple[np.ndarray, np.ndarray]]]:
    """Idzorek sweep per view alone: share of the 100 % tilt achieved (Spec 07 §12.2)."""
    grid = np.linspace(0.0, 1.0, n)
    s, w_eq, d, tau = bl.sigma, bl.w_eq, bl.delta, bl.tau
    out: dict[str, dict[str, tuple[np.ndarray, np.ndarray]]] = {}
    for k, rec in enumerate(bl.views):  # K views × 11 confidences (small, fixed)
        p = bl.p[k]
        ws: dict[str, list[np.ndarray]] = {"unconstrained": [], **{pr: [] for pr in rc_by_preset}}
        for c in grid:
            if c == 0.0:
                ps = PickSet(assets=bl.assets, p=np.zeros((0, len(p))), q=np.zeros(0), omega=np.zeros(0),
                             records=())
            else:
                ps = PickSet(assets=bl.assets, p=p[None, :], q=bl.q[k:k + 1],
                             omega=np.array([idzorek_omega(p, s, tau, float(c))]), records=())
            post = black_litterman(s, w_eq, d, tau, ps)
            ws["unconstrained"].append(np.linalg.solve(d * s, post.mu_bl))
            for pr, (rc, order) in rc_by_preset.items():
                w, _ = utility_weights(post.mu_bl[order], post.sigma_bl[np.ix_(order, order)], rc, d)
                ws[pr].append(w)
        series = {}
        for name, lst in ws.items():
            arr = np.vstack(lst)
            full = arr[-1] - arr[0]
            denom = float(full @ full)
            series[name] = (grid, (arr - arr[0]) @ full / denom if denom > 1e-24 else np.zeros(n))
        out[rec.name] = series
    return out


def _stability(h, cash: str = "SHY") -> dict[str, float]:
    j = h.assets.index(cash)
    res = h.results
    exp = [r.expected for r in res if r.expected is not None]
    return {
        "first_date": str(h.dates[0]), "n_dates": len(res),
        "turnover_monthly_mean": float(np.nanmean(h.turnover)),
        "turnover_monthly_p90": float(np.nanpercentile(h.turnover, 90)),
        "weight_std_mean": float(np.mean(np.std(h.weights, axis=0))),
        "shy_weight_median": float(np.median(h.weights[:, j])),
        "max_weight_median": float(np.median(h.weights.max(axis=1))),
        "months_max_weight_ge_50": float(np.mean(h.weights.max(axis=1) >= 0.5)),
        "effective_n_median": float(np.median([r.ex_ante.effective_n for r in res])),
        "vol_ann_median": float(np.median([r.ex_ante.vol_ann for r in res])),
        "exp_excess_ann_median": float(np.median([e.portfolio_excess_ann for e in exp])) if exp else np.nan,
        "sharpe_ex_ante_median": float(np.nanmedian([np.nan if e.sharpe_ex_ante is None else e.sharpe_ex_ante
                                                     for e in exp])) if exp else np.nan,
    }


def main(argv: list[str] | None = None) -> int:  # noqa: PLR0915 - linear report script
    args = _args(argv)
    if hasattr(sys.stdout, "reconfigure"):  # Windows consoles default to cp1252
        sys.stdout.reconfigure(encoding="utf-8")
    assets = UNIVERSE
    settings = Settings()
    classes = asset_class_map(assets)
    groups = {a: ASSET_GROUPS[c] for a, c in classes.items()}
    dates = month_end_sessions(args.start, args.as_of)
    t = dates[-1]
    t0 = time.perf_counter()
    signals = default_signal_views()
    bl_spec = _bl_spec(signals)
    print(f"[1/4] single date {t}: priors, posterior, allocations", flush=True)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        inp_bl = optimization_inputs(assets, t, settings=settings, mu=bl_spec)
        inp_hl = optimization_inputs(assets, t, settings=settings, mu=_bl_spec(signals, he_litterman=True),
                                     scenarios="none")
        inp_eq = optimization_inputs(assets, t, settings=settings, mu=EquilibriumSpec())
        inp_hist = optimization_inputs(assets, t, settings=settings, mu=HistoricalMeanSpec())
        lwcc = CovarianceSpec(base=LedoitWolfSpec(kind="ledoit_wolf"))
        inp_lw = optimization_inputs(assets, t, settings=settings, mu=bl_spec, estimator=lwcc,
                                     scenarios="none")
        priors = {}
        for src in ("reference", "equal", "inverse_vol", "erc"):  # four w_eq sources
            rm = optimization_inputs(assets, t, settings=settings, scenarios="none",
                                     mu=EquilibriumSpec(prior=PriorSpec(weights=src))).returns  # type: ignore[arg-type]
            assert rm is not None and rm.bl is not None
            priors[src] = rm.bl
    bl = inp_bl.returns.bl  # type: ignore[union-attr]
    bl_hl = inp_hl.returns.bl  # type: ignore[union-attr]
    assert bl is not None and bl_hl is not None
    w_eq_full = {a: 0.0 for a in assets}
    w_eq_full.update(dict(zip(bl.assets, bl.w_eq.tolist(), strict=True)))

    mv = MeanVarianceSpec()
    eq_excess = float(bl.mu_bl @ bl.w_eq) * TRADING_DAYS
    eq_total = eq_excess + inp_bl.returns.rf_daily * TRADING_DAYS  # type: ignore[union-attr]
    runs: dict[str, tuple[Any, Any]] = {
        "MV(Π), Σ_BL": (inp_eq, mv),
        "MV(Π), Σ": (inp_eq, MeanVarianceSpec(cov_source="prior")),
        "MV(μ_BL), Σ_BL": (inp_bl, mv),
        "MV(μ_BL), Σ": (inp_bl, MeanVarianceSpec(cov_source="prior")),
        "MV(μ_BL, He-Litterman Ω)": (inp_hl, mv),
        "MV(μ_BL), LW-CC Σ": (inp_lw, mv),
        "Max-Sharpe(μ_BL)": (inp_bl, MeanVarianceSpec(objective="max_sharpe")),
        "Min-var @ w_eq return": (inp_bl, MeanVarianceSpec(objective="min_variance", target_return=eq_excess)),
        "Mean-CVaR(μ_BL) @ w_eq return": (inp_bl, CVaRSpec(min_return=eq_total)),
        "MV(historical), γ=2.5": (inp_hist, MeanVarianceSpec(risk_aversion=2.5, cov_source="prior")),
        "GMV": (inp_bl, GMVSpec()), "ERC": (inp_bl, RiskBudgetSpec()), "HRP": (inp_bl, HRPSpec()),
        "EW": (inp_bl, EqualWeightSpec()),
    }
    single: dict[tuple[str, str], Any] = {}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for name, (inp, spec) in runs.items():  # ~14 allocations × 2 presets (fixed)
            for p, cs in PRESETS.items():
                single[(name, p)] = allocate(inp, spec, cs)

    print("[2/4] confidence sweeps and frontiers", flush=True)
    order = np.array([bl.assets.index(a) for a in sorted(bl.assets)])
    rc_by = {p: (check_feasibility(cs, tuple(sorted(bl.assets)), classes), order)
             for p, cs in PRESETS.items()}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        sweeps = _sweeps(bl, rc_by)
        rc_lo = rc_by["long_only"][0]
        hist_rm = inp_hist.returns
        assert hist_rm is not None
        hpos = np.array([hist_rm.assets.index(a) for a in sorted(bl.assets)])
        frontiers = {
            "Equilibrium Π (Σ_BL)": mv_frontier(bl.pi[order], bl.sigma_bl[np.ix_(order, order)], rc_lo),
            "Posterior μ_BL (Σ_BL)": mv_frontier(bl.mu_bl[order], bl.sigma_bl[np.ix_(order, order)], rc_lo),
            "Historical mean (Σ)": mv_frontier(hist_rm.mu_excess[hpos],
                                               hist_rm.cov_prior[np.ix_(hpos, hpos)], rc_lo),
        }
    points = {}
    for name in ("MV(μ_BL), Σ_BL", "GMV", "ERC", "HRP", "EW", "MV(historical), γ=2.5"):
        r = single[(name, "long_only")]
        w = np.array([r.weight_map()[a] for a in bl.assets])
        points[name] = (float(np.sqrt(w @ bl.sigma_bl @ w * TRADING_DAYS)), float(bl.mu_bl @ w * TRADING_DAYS))

    hist: dict[tuple[str, str], Any] = {}
    if not args.no_history:
        print(f"[3/4] histories: 3 return models x {len(PRESETS)} presets, {len(dates)} month-ends", flush=True)
        models = {
            "Equilibrium": (EquilibriumSpec(), MeanVarianceSpec()),
            "BL (signal views)": (BlackLittermanSpec(views=signals), MeanVarianceSpec()),
            "Historical mean": (HistoricalMeanSpec(), MeanVarianceSpec(risk_aversion=2.5, cov_source="prior")),
        }
        for label, (rm_spec, spec) in models.items():  # three return models (fixed)
            t1 = time.perf_counter()
            h = allocation_histories(assets, args.start, args.as_of, {label: spec}, PRESETS,
                                     settings=settings, return_model=rm_spec, scenarios="none")
            hist.update(h)
            print(f"      {label}: {time.perf_counter() - t1:.0f}s", flush=True)

    print("[4/4] report", flush=True)
    args.out.mkdir(parents=True, exist_ok=True)
    post_rows = []
    for i, a in enumerate(bl.assets):
        row = {"asset": a, "w_eq": float(bl.w_eq[i]), "pi_ann": float(bl.pi_ann[i]),
               "mu_bl_ann": float(bl.mu_bl_ann[i]), "se_ann": float(bl.se_ann[i]),
               "mu_bl_he_litterman_ann": float(bl_hl.mu_bl_ann[i])}
        for k, rec in enumerate(bl.views):
            row[f"contrib_{rec.name}"] = float(bl.contributions[k, i] * TRADING_DAYS)
        post_rows.append(row)
    post_df = pl.DataFrame(post_rows)
    post_df.write_csv(args.out / "bl_posterior_asof.csv")
    views_df = pl.DataFrame([{
        "view": r.name, "source": r.source, "uncertainty": r.method,
        "confidence": r.confidence, "score": r.score, "Q (ann.)": r.q_ann,
        "PΠ (ann.)": float(bl.p[k] @ bl.pi * TRADING_DAYS),
        "Pμ_BL (ann.)": float(bl.p[k] @ bl.mu_bl * TRADING_DAYS),
        "Pμ_BL He-Litterman (ann.)": float(bl.p[k] @ bl_hl.mu_bl * TRADING_DAYS) if k < bl_hl.k else None,
        "λ_k": float(bl.lambda_[k]), "portfolio": ", ".join(f"{a} {v:+.2f}" for a, v in r.p.items()),
    } for k, r in enumerate(bl.views)], infer_schema_length=None)
    alloc_rows = []
    for (name, p), r in single.items():
        e = r.expected
        alloc_rows.append({"allocation": name, "preset": p, "SHY": r.weight_map()["SHY"],
                           "max weight": r.ex_ante.max_weight, "effective N": r.ex_ante.effective_n,
                           "exp. excess (BL)": None if e is None else e.portfolio_excess_ann,
                           "vol": None if e is None else e.vol_ann,
                           "Sharpe (ex-ante)": None if e is None else e.sharpe_ex_ante,
                           "binding": ";".join(r.constraints.binding_names())})
    alloc_df = pl.DataFrame(alloc_rows, infer_schema_length=None)

    figs = [
        ("Prior vs posterior", prior_posterior_figure(bl)),
        ("Impact of each view", view_impact_figure(bl)),
        ("Equilibrium priors", prior_comparison_figure(priors)),
        ("Confidence sweeps", confidence_sweep_figure(sweeps)),
        ("Weights at as_of", weights_comparison_figure(
            {k: v for k, v in single.items() if k[0] in (
                "MV(Π), Σ", "MV(Π), Σ_BL", "MV(μ_BL), Σ_BL", "Max-Sharpe(μ_BL)", "Min-var @ w_eq return",
                "Mean-CVaR(μ_BL) @ w_eq return", "MV(historical), γ=2.5")}, groups)),
        ("Mean-variance frontiers", mv_frontier_figure(frontiers, points)),
    ]
    stab_df = None
    if hist:
        stats = {f"{m} · {p}": _stability(h) for (m, p), h in hist.items()}
        stab_df = pl.DataFrame([{"model": k.split(" · ")[0], "preset": k.split(" · ")[1], **v}
                                for k, v in stats.items()], infer_schema_length=None)
        stab_df.write_csv(args.out / "bl_summary.csv")
        pl.concat([h.frame() for h in hist.values()], how="diagonal_relaxed").write_csv(
            args.out / "bl_history.csv")
        hb = hist[("BL (signal views)", "long_only")]
        pv = np.array([r.extras.get("bl_chi2_pvalue", np.nan) for r in hb.results])
        nv = np.array([len(r.extras.get("bl_views", ())) for r in hb.results])
        figs += [
            ("Stability (Michaud)", stability_figure(stats, [
                ("turnover_monthly_mean", "Mean monthly turnover", ".0%"),
                ("weight_std_mean", "Mean weight std over time", ".1%"),
                ("months_max_weight_ge_50", "Months with a weight ≥ 50%", ".0%"),
                ("effective_n_median", "Median effective N", ".1f")])),
            ("View consistency over time", view_consistency_figure(hb.dates, pv, nv)),
            ("Turnover", turnover_figure(hist)),
            ("Concentration", concentration_figure(hist)),
            ("Weights history — long_only", weights_history_figure(hist, groups, "long_only")),
            ("Weights history — policy", weights_history_figure(hist, groups, "policy")),
        ]
    pct = {"w_eq", "pi_ann", "mu_bl_ann", "se_ann", "mu_bl_he_litterman_ann", "Q (ann.)", "PΠ (ann.)",
           "Pμ_BL (ann.)", "Pμ_BL He-Litterman (ann.)", "SHY", "max weight", "exp. excess (BL)", "vol",
           "confidence", "turnover_monthly_mean", "turnover_monthly_p90", "weight_std_mean",
           "shy_weight_median", "max_weight_median", "months_max_weight_ge_50", "vol_ann_median",
           "exp_excess_ann_median"} | {c for c in post_df.columns if c.startswith("contrib_")}
    dec = {"score", "λ_k", "effective N", "Sharpe (ex-ante)", "effective_n_median", "sharpe_ex_ante_median"}
    parts = [f"<h1>Phase 3 — Black-Litterman &amp; mean-variance (Spec 07)</h1>"
             f"<p>14 ETFs, decision date {t}. Σ: sample, 252 sessions; prior: reference w_eq, δ = {bl.delta:g}, "
             f"τ = {bl.tau:g}; r_f (DTB3) = {inp_bl.returns.rf_daily * TRADING_DAYS:.2%}. "  # type: ignore[union-attr]
             "Views are <b>illustrative</b> (Spec 07 Q9), not research claims; no realized performance "
             f"is evaluated (Phase 5). χ² = {bl.chi2:.4f}, p = {bl.chi2_pvalue:.4f} with K = {bl.k} views; "
             f"dropped: {html_lib.escape(str(bl.dropped) or '{}')}.</p>",
             "<h2>Views at as_of</h2>", _table(views_df, pct, dec),
             "<h2>Prior and posterior by asset</h2>", _table(post_df, pct, dec),
             "<h2>Allocations at as_of</h2>", _table(alloc_df, pct, dec)]
    if stab_df is not None:
        parts += ["<h2>History: stability by return model (MV utility)</h2>", _table(stab_df, pct, dec)]
    first_plot = True
    for title, fig in figs:
        parts.append(f"<h2>{html_lib.escape(title)}</h2>")
        parts.append(pio.to_html(fig, include_plotlyjs=first_plot, full_html=False,
                                 config={"displaylogo": False}))
        first_plot = False
    page = (f"<!doctype html><html><head><meta charset='utf-8'><title>Phase 3 Black-Litterman</title>"
            f"<style>{CSS}</style></head><body>{''.join(parts)}</body></html>")
    (args.out / "black_litterman_phase3.html").write_text(page, encoding="utf-8")

    with pl.Config(tbl_rows=60, tbl_cols=20, tbl_width_chars=240, float_precision=4):
        print(views_df)
        print(post_df.select(["asset", "w_eq", "pi_ann", "mu_bl_ann", "se_ann", "mu_bl_he_litterman_ann"]))
        print(alloc_df)
        if stab_df is not None:
            print(stab_df)
    print(f"wrote {args.out / 'black_litterman_phase3.html'} in {time.perf_counter() - t0:.0f}s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
