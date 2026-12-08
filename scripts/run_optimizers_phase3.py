"""Phase 3 optimizer comparison report (Spec 06 §11).

Usage
-----
    uv run python scripts/run_optimizers_phase3.py --as-of 2026-12-07 --out reports/

Runs nine allocators (EW, IV, GMV, HRP, HERC, ERC, RB-ES, NCO, Min-CVaR) under the
``long_only`` and ``policy`` presets at every month-end, on strict point-in-time inputs
(252-session covariance, 756-session historical scenarios), with turnover measured
against drifted pre-trade weights. At the last decision date it adds LW-CC / detoned-
tree variants, t-copula scenarios and an illustrative Mean-CVaR frontier.

Writes ``reports/optimizers_phase3.html``, ``reports/optimizers_history.csv``,
``reports/optimizers_summary.csv`` and ``reports/optimizers_ex_post.csv``.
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
    allocation_ex_post,
    allocation_histories,
    asset_class_map,
    month_end_sessions,
    optimization_inputs,
)
from quant_os.core.constants import TRADING_DAYS
from quant_os.data.registry import ASSET_GROUPS
from quant_os.data.settings import Settings
from quant_os.optimizers import (
    CVaRSpec,
    EqualWeightSpec,
    GMVSpec,
    HERCSpec,
    HRPSpec,
    InverseVolSpec,
    NCOSpec,
    RiskBudgetSpec,
    allocate,
    check_feasibility,
    constraint_preset,
    efficient_frontier,
)
from quant_os.risk.specs import CovarianceSpec, DenoiseSpec, DetoneSpec, LedoitWolfSpec
from quant_os.viz.optimizers import (
    concentration_figure,
    constraint_activity_figure,
    cvar_frontier_figure,
    ex_ante_risk_figure,
    risk_decomposition_figure,
    turnover_figure,
    weights_comparison_figure,
    weights_history_figure,
)

UNIVERSE = ("SPY", "IWM", "EFA", "EEM", "VNQ", "SHY", "IEF", "TLT", "TIP", "LQD",
            "HYG", "EMB", "GLD", "DBC")
SPECS = {
    "EW": EqualWeightSpec(),
    "IV": InverseVolSpec(),
    "GMV": GMVSpec(),
    "HRP": HRPSpec(),
    "HERC": HERCSpec(),
    "ERC": RiskBudgetSpec(),
    "RB-ES": RiskBudgetSpec(risk_measure="es"),
    "NCO": NCOSpec(),
    "Min-CVaR": CVaRSpec(),
}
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
    p.add_argument("--assets", nargs="+", default=list(UNIVERSE))
    p.add_argument("--n-paths", type=int, default=20_000)
    return p.parse_args(argv)


def _group_shares(vec: np.ndarray | None, assets: tuple[str, ...], groups: dict[str, str]) -> dict[str, float]:
    out = {g: 0.0 for g in ("equity", "govt", "credit", "real_assets")}
    if vec is None:
        return {g: float("nan") for g in out}
    for a, v in zip(assets, vec, strict=True):
        out[groups[a]] += float(v)
    return out


def summary_frame(histories: dict, groups: dict[str, str], cash: str = "SHY") -> pl.DataFrame:
    rows: list[dict[str, Any]] = []
    for (m, p), h in histories.items():
        j = h.assets.index(cash)
        res = h.results
        rc_cash = np.array([r.risk_contributions[j] for r in res])
        es_cash = np.array([np.nan if r.es99_contributions is None else r.es99_contributions[j] for r in res])
        rc_eq = np.array([_group_shares(r.risk_contributions, h.assets, groups)["equity"] for r in res])
        es_eq = np.array([_group_shares(r.es99_contributions, h.assets, groups)["equity"] for r in res])
        last = res[-1]
        rows.append({
            "allocator": m, "preset": p, "first_date": str(h.dates[0]), "n_dates": len(res),
            "shy_weight_median": float(np.median(h.weights[:, j])),
            "shy_weight_last": float(last.weights[j]),
            "effective_bets_median": float(np.median([r.ex_ante.effective_bets for r in res])),
            "effective_n_median": float(np.median([r.ex_ante.effective_n for r in res])),
            "turnover_monthly_mean": float(np.nanmean(h.turnover)),
            "turnover_annual": float(np.nanmean(h.turnover) * 12),
            "vol_ann_median": float(np.median([r.ex_ante.vol_ann for r in res])),
            "es99_median": float(np.nanmedian([np.nan if r.ex_ante.es_99 is None else r.ex_ante.es_99
                                                for r in res])),
            "shy_rc_var_median": float(np.median(rc_cash)),
            "shy_ces99_median": float(np.nanmedian(es_cash)),
            "equity_rc_var_median": float(np.median(rc_eq)),
            "equity_ces99_median": float(np.nanmedian(es_eq)),
            "cap_relaxed_share": float(np.mean([r.constraints.turnover_cap_relaxed for r in res])),
            "rb_deviation_median": (float(np.median([r.extras["rb_deviation"] for r in res]))
                                    if "rb_deviation" in last.extras else None),
        })
    return pl.DataFrame(rows, infer_schema_length=None)


def _table(df: pl.DataFrame, pct: set[str], dec: set[str]) -> str:
    head = "".join(f"<th>{html_lib.escape(c)}</th>" for c in df.columns)
    body = []
    for row in df.iter_rows():
        cells = []
        for c, v in zip(df.columns, row, strict=True):
            if v is None or (isinstance(v, float) and np.isnan(v)):
                s = "–"
            elif c in pct:
                s = f"{v:.1%}"
            elif c in dec:
                s = f"{v:.2f}"
            else:
                s = html_lib.escape(str(v))
            cells.append(f"<td>{s}</td>")
        body.append("<tr>" + "".join(cells) + "</tr>")
    return f"<div class='scroll'><table><thead><tr>{head}</tr></thead><tbody>{''.join(body)}</tbody></table></div>"


def main(argv: list[str] | None = None) -> int:
    args = _args(argv)
    if hasattr(sys.stdout, "reconfigure"):  # Windows consoles default to cp1252
        sys.stdout.reconfigure(encoding="utf-8")
    assets = tuple(args.assets)
    settings = Settings()
    groups = {a: ASSET_GROUPS[c] for a, c in asset_class_map(assets).items()}
    dates = month_end_sessions(args.start, args.as_of)
    last = dates[-1]
    t0 = time.perf_counter()
    print(f"[1/4] histories: {len(SPECS)} allocators x {len(PRESETS)} presets, "
          f"{len(dates)} month-ends {dates[0]} -> {last}", flush=True)
    hist = allocation_histories(assets, args.start, args.as_of, SPECS, PRESETS, settings=settings)
    print(f"      done in {time.perf_counter() - t0:.0f}s", flush=True)

    print("[2/4] last-date variants (LW-CC, detoned tree, t-copula scenarios, frontier)", flush=True)
    lwcc = CovarianceSpec(base=LedoitWolfSpec(kind="ledoit_wolf"))
    detoned = CovarianceSpec(base=LedoitWolfSpec(kind="ledoit_wolf"), denoise=DenoiseSpec(),
                             detone=DetoneSpec())
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        inp_hist = optimization_inputs(assets, last, settings=settings, mu="historical")
        inp_lw = optimization_inputs(assets, last, settings=settings, estimator=lwcc,
                                     cluster_estimator=detoned)
        inp_cop = optimization_inputs(assets, last, settings=settings, scenarios="copula",
                                      n_paths=args.n_paths)
        variants: dict[tuple[str, str], Any] = {}
        for name in ("GMV", "HRP", "HERC", "ERC", "NCO"):
            variants[(f"{name} (LW-CC, detoned tree)", "long_only")] = allocate(inp_lw, SPECS[name], PRESETS["long_only"])
        for name in ("RB-ES", "Min-CVaR"):
            for p, cs in PRESETS.items():
                variants[(f"{name} (t-copula)", p)] = allocate(inp_cop, SPECS[name], cs)
        rc_lo = check_feasibility(PRESETS["long_only"], tuple(sorted(inp_hist.cov.assets)),
                                  inp_hist.asset_classes)
        sc = inp_hist.scenarios
        assert sc is not None and inp_hist.mu is not None
        order = list(rc_lo.assets)
        spos = {a: i for i, a in enumerate(sc.assets)}
        cpos = {a: i for i, a in enumerate(inp_hist.cov.assets)}
        r_hist = sc.values[:, [spos[a] for a in order]]
        mu = np.asarray(inp_hist.mu)[[cpos[a] for a in order]]
        frontier = efficient_frontier(r_hist, mu, rc_lo)
        cop = inp_cop.scenarios
        assert cop is not None
        cpos2 = {a: i for i, a in enumerate(cop.assets)}
        frontier_cop = efficient_frontier(cop.values[:, [cpos2[a] for a in order]], mu, rc_lo)
    upos = {a: i for i, a in enumerate(assets)}
    points: dict[str, tuple[float, float]] = {}
    for m in SPECS:
        r = hist[(m, "long_only")].results[-1]
        w = np.array([r.weights[upos[a]] for a in order])
        port = r_hist @ w
        from quant_os.risk.tail import historical_var_es

        points[m] = (historical_var_es(port, 0.95).es, float(mu @ w))

    print("[3/4] ex-post realized volatility (next 21 sessions)", flush=True)
    ex_post = allocation_ex_post(hist, settings=settings)

    print("[4/4] report", flush=True)
    args.out.mkdir(parents=True, exist_ok=True)
    summ = summary_frame(hist, groups)
    vfr = ex_post.group_by(["method", "preset"]).agg(
        pl.col("realized_vol").median().alias("realized_vol_median"),
        pl.col("vfr").median().alias("vfr_median")).rename({"method": "allocator"})
    summ = summ.join(vfr, on=["allocator", "preset"], how="left")
    summ.write_csv(args.out / "optimizers_summary.csv")
    pl.concat([h.frame() for h in hist.values()], how="diagonal_relaxed").write_csv(
        args.out / "optimizers_history.csv")
    ex_post.write_csv(args.out / "optimizers_ex_post.csv")

    last_res = {k: h.results[-1] for k, h in hist.items()}
    var_rows = []
    for (m, p), r in variants.items():
        var_rows.append({"variant": m, "preset": p, "SHY weight": r.weight_map()["SHY"],
                         "effective bets": r.ex_ante.effective_bets, "vol (ann.)": r.ex_ante.vol_ann,
                         "ES99 (hist.)": r.ex_ante.es_99, "max weight": r.ex_ante.max_weight})
    var_df = pl.DataFrame(var_rows)
    figs = [
        ("Current allocation", weights_comparison_figure(last_res, groups)),
        ("Variance vs ES99 contributions — long_only", risk_decomposition_figure(last_res, groups, "long_only")),
        ("Variance vs ES99 contributions — policy", risk_decomposition_figure(last_res, groups, "policy")),
        ("Concentration", concentration_figure(hist)),
        ("Turnover", turnover_figure(hist)),
        ("Ex-ante risk", ex_ante_risk_figure(hist)),
        ("Constraint activity", constraint_activity_figure(hist, "policy")),
        ("Weights history — long_only", weights_history_figure(hist, groups, "long_only")),
        ("Weights history — policy", weights_history_figure(hist, groups, "policy")),
        ("Mean-CVaR frontier", cvar_frontier_figure(frontier, points, frontier_cop)),
    ]
    show = summ.select(["allocator", "preset", "shy_weight_median", "shy_weight_last",
                        "effective_bets_median", "turnover_monthly_mean", "vol_ann_median",
                        "es99_median", "shy_rc_var_median", "shy_ces99_median",
                        "equity_rc_var_median", "equity_ces99_median", "cap_relaxed_share",
                        "vfr_median"])
    pct = {"shy_weight_median", "shy_weight_last", "turnover_monthly_mean", "vol_ann_median",
           "es99_median", "shy_rc_var_median", "shy_ces99_median", "equity_rc_var_median",
           "equity_ces99_median", "cap_relaxed_share", "SHY weight", "vol (ann.)", "ES99 (hist.)",
           "max weight"}
    dec = {"effective_bets_median", "vfr_median", "effective bets"}
    parts = [f"<h1>Phase 3 — optimizer comparison (Spec 06)</h1>"
             f"<p>14 ETFs, {len(dates)} month-ends {dates[0]} → {last}. Σ: sample, 252 sessions; "
             f"scenarios: 756 historical sessions (scenario allocators start when available). "
             f"Turnover vs drifted pre-trade weights. Medians over all decision dates.</p>",
             "<h2>Summary</h2>", _table(show, pct, dec),
             "<h2>Last-date variants</h2><p>LW constant-correlation covariance with the tree on the "
             "LW-CC + denoise + detone correlation; t-copula scenarios (20,000 paths, seed 42).</p>",
             _table(var_df, pct, dec)]
    for title, fig in figs:
        parts.append(f"<h2>{html_lib.escape(title)}</h2>")
        parts.append(pio.to_html(fig, include_plotlyjs=len(parts) <= 6,  # embed once; self-contained
                                 full_html=False, config={"displaylogo": False}))
    page = (f"<!doctype html><html><head><meta charset='utf-8'><title>Phase 3 optimizers</title>"
            f"<style>{CSS}</style></head><body>{''.join(parts)}</body></html>")
    (args.out / "optimizers_phase3.html").write_text(page, encoding="utf-8")

    with pl.Config(tbl_rows=40, tbl_cols=20, tbl_width_chars=220, float_precision=3):
        print(show)
        print(var_df)
    print(f"wrote {args.out / 'optimizers_phase3.html'} in {time.perf_counter() - t0:.0f}s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
