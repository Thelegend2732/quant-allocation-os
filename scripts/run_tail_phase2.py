"""Phase 2 copula / tail-dependence / expected-shortfall report (Spec 05 §12.3).

Usage
-----
    uv run python scripts/run_tail_phase2.py --as-of 2026-12-07 --window 756 --p 0.05 --out reports/

For every month-end session it fits the dependence views and tail-risk models on the
strict point-in-time 756-session **log**-return window (``load_returns(as_of=t_k)``),
then compares crisis windows (GFC 2008, COVID 2020, 2022 rates shock) before vs at the
trough. Writes ``reports/tail_phase2.html``, ``reports/tail_dependence_history.csv``
and ``reports/tail_risk_history.csv``; prints the headline findings.
"""

from __future__ import annotations

import argparse
import datetime as dt
import html as html_lib
import math
import sys
import time
import warnings
from itertools import combinations
from pathlib import Path

import numpy as np
import plotly.io as pio
import polars as pl

from quant_os.api import (
    dependence_history,
    hrp_allocation,
    log_window,
    tail_risk_history,
    var_backtest,
)
from quant_os.api.hrp import _db_sessions
from quant_os.core.constants import DEFAULT_COPULA_WINDOW, TAIL_MIN_COUNT, TAIL_QUANTILE
from quant_os.core.errors import InsufficientDataError, NumericalWarning
from quant_os.core.returns import log_to_simple
from quant_os.data.loaders import load_returns
from quant_os.data.registry import load_asset_registry
from quant_os.data.settings import Settings
from quant_os.risk import (
    CopulaSpec,
    EstimationWindow,
    TailRiskSpec,
    empirical_tail_dependence,
    gaussian_tail_concentration,
    kendall_tau_matrix,
    pseudo_observations,
    simulate_copula,
    tail_dependence,
    tail_risk_many,
    tau_to_rho,
)
from quant_os.viz import (
    component_es_figure,
    dependence_heatmaps_figure,
    dependence_history_figure,
    es_comparison_figure,
    pairwise_matrix_figure,
    rho_vs_lambda_figure,
    tail_concentration_figure,
    tail_dendrogram_figure,
)
from quant_os.viz.hrp import CORR_SCALE
from quant_os.viz.tail import SEQ_SCALE, pair_group

UNIVERSE = ("SPY", "IWM", "EFA", "EEM", "VNQ", "SHY", "IEF", "TLT", "TIP", "LQD",
            "HYG", "EMB", "GLD", "DBC")
# (name, "before" window end = SPY peak, "stress" window end = SPY trough) — Spec 05 §12.1
EPISODES = (
    ("GFC 2008", dt.date(2007, 10, 9), dt.date(2009, 3, 9)),
    ("COVID 2020", dt.date(2020, 2, 19), dt.date(2020, 3, 23)),
    ("2022 rates", dt.date(2022, 1, 3), dt.date(2022, 10, 12)),
)
CURVE_PAIRS = (("SPY", "EFA"), ("SPY", "HYG"), ("SPY", "TLT"), ("EEM", "EMB"))
PAIRWISE_P = 0.10  # Spec 05 Q13 panel: credit ETFs have < 500 common sessions in 2009
CSS = """
:root{--text:#191919;--muted:#666;--line:#e6e6e6;--bg:#fff}
body{background:var(--bg);color:var(--text);font-family:Inter,-apple-system,Segoe UI,Roboto,sans-serif;
max-width:1180px;margin:24px auto;padding:0 16px;line-height:1.45}
h1{font-size:22px;margin:0 0 4px} h2{font-size:17px;margin:32px 0 6px} p{color:var(--muted);margin:4px 0 12px}
.scroll{overflow-x:auto} table{border-collapse:collapse;font-size:13px;width:100%;font-variant-numeric:tabular-nums}
th,td{padding:6px 8px;border-bottom:1px solid var(--line);text-align:right;white-space:nowrap}
thead th{color:var(--muted);font-weight:600} thead th:first-child{text-align:left} tbody th{text-align:left;font-weight:600}
"""


def _args(argv: list[str] | None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--as-of", type=dt.date.fromisoformat, default=dt.date.today())
    p.add_argument("--window", type=int, default=DEFAULT_COPULA_WINDOW)
    p.add_argument("--p", type=float, default=TAIL_QUANTILE)
    p.add_argument("--start", type=dt.date.fromisoformat, default=None,
                   help="first month-end (default: first with a full window)")
    p.add_argument("--n-paths", type=int, default=100_000)
    p.add_argument("--out", type=Path, default=Path("reports"))
    p.add_argument("--assets", nargs="+", default=list(UNIVERSE))
    return p.parse_args(argv)


def _episode_window(assets, t, window, settings, sessions) -> tuple[EstimationWindow, str]:
    """PIT window ending ``t``; shortened (all sessions since the DB start) if history is short."""
    try:
        return log_window(assets, t, window, settings, sessions), ""
    except InsufficientDataError:
        lo = sessions.filter(sessions <= t)[-window]
        panel = load_returns(assets, lo, t, kind="log", as_of=t, settings=settings)
        first = int(np.argmax((~np.isnan(panel.values)).any(axis=1)))
        avail = panel.values.shape[0] - first  # sessions with at least one price-based return
        win = log_window(assets, t, avail, settings, sessions, min_obs=math.ceil(0.95 * avail))
        return win, f" (shortened: {win.values.shape[0]} sessions available)"


def _pairwise_panel(assets, t, window, settings, sessions, p):
    """Pairwise-complete τ, Λ̂_L(p) and Δ_L on the window ending ``t`` (Spec 05 Q13 exception).

    Each pair uses the rows where *both* assets have returns; no covariance is formed.
    """
    lo = sessions.filter(sessions <= t)[-window]
    panel = load_returns(assets, lo, t, kind="log", as_of=t, settings=settings)
    n = len(assets)
    lam, exc, nobs = (np.full((n, n), np.nan) for _ in range(3))
    for i, j in combinations(range(n), 2):  # ≤ 91 asset pairs, non-temporal
        x = panel.values[:, [i, j]]
        ok = ~np.isnan(x).any(axis=1)
        if ok.sum() < 20:
            continue
        win = EstimationWindow(values=np.ascontiguousarray(x[ok]), dates=panel.dates[ok],
                               assets=(assets[i], assets[j]), universe=(assets[i], assets[j]),
                               excluded={}, end=t, length=int(ok.sum()), kind="log")
        try:
            po = pseudo_observations(win)
            emp = empirical_tail_dependence(po, p)
        except InsufficientDataError:
            continue
        rho = tau_to_rho(kendall_tau_matrix(po.values))[0, 1]
        lam[i, j] = lam[j, i] = emp.lower[0, 1]
        exc[i, j] = exc[j, i] = emp.lower[0, 1] - float(gaussian_tail_concentration(rho, p))
        nobs[i, j] = nobs[j, i] = ok.sum()
    np.fill_diagonal(lam, 1.0)
    np.fill_diagonal(exc, 0.0)
    return lam, exc, nobs


def _curves(td, pairs, n_paths=200_000, seed=42) -> dict[str, pl.DataFrame]:
    """Empirical and model tail-concentration curves for a few pairs on one window."""
    qs = np.array([0.05, 0.075, 0.10, 0.15, 0.20, 0.30, 0.40, 0.50])
    out = {}
    for a, b in pairs:  # a handful of pairs
        if a not in td.assets or b not in td.assets:
            continue
        i, j = td.assets.index(a), td.assets.index(b)
        rho = float(td.rho_tau[i, j])
        fit = td.t_copula.model_copy(update={"corr": np.array([[1.0, rho], [rho, 1.0]])})
        u = simulate_copula(fit, n_paths, seed=seed)
        rank = td_ranks[td.end][:, [i, j]]
        t = rank.shape[0]
        rows = []
        for q in qs:  # 8 quantiles, non-temporal
            k = int(np.floor(q * t))
            for side in ("L", "R"):
                if side == "L":
                    emp = ((rank <= k).all(axis=1).sum()) / k
                    tm = float(((u <= q).all(axis=1)).mean() / q)
                    qq = q
                else:
                    emp = ((rank >= t + 1 - k).all(axis=1).sum()) / k
                    tm = float(((u >= 1 - q).all(axis=1)).mean() / q)
                    qq = 1 - q
                rows.append({"q": qq, "empirical": float(emp),
                             "gaussian": float(gaussian_tail_concentration(rho, q)),
                             "student_t": tm})
        out[f"{a}–{b}"] = pl.DataFrame(rows).sort("q")
    return out


td_ranks: dict[dt.date, np.ndarray] = {}


def _html_table(df: pl.DataFrame, fmt: dict[str, str]) -> str:
    head = "".join(f"<th>{html_lib.escape(c)}</th>" for c in df.columns)
    body = []
    for r in df.iter_rows(named=True):
        cells = []
        for c in df.columns:
            v = r[c]
            f = fmt.get(c)
            s = "—" if v is None else (format(v, f) if f and isinstance(v, (int, float)) else str(v))
            cells.append(f"<td>{html_lib.escape(s)}</td>")
        body.append("<tr>" + "".join(cells) + "</tr>")
    return f"<table><thead><tr>{head}</tr></thead><tbody>{''.join(body)}</tbody></table>"


def _top_pairs(td, n=8) -> pl.DataFrame:
    iu = np.triu_indices(len(td.assets), 1)
    df = pl.DataFrame({
        "pair": [f"{td.assets[i]}–{td.assets[j]}" for i, j in zip(*iu, strict=True)],
        "rho_tau": td.rho_tau[iu], "pearson": td.pearson[iu],
        "lambda_l": td.empirical_lower[iu], "gauss_l": td.gaussian_benchmark[iu],
        "excess_l": td.excess_lower[iu], "se": td.se_lower[iu], "t_lambda": td.t_lambda[iu],
    })
    return df.sort("excess_l", descending=True).head(n)


def _var_contrib(simple: np.ndarray, w: np.ndarray) -> np.ndarray:
    cov = np.cov(simple, rowvar=False, ddof=1)
    return w * (cov @ w) / float(w @ cov @ w)


def main(argv: list[str] | None = None) -> int:
    a = _args(argv)
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")  # cp1252 consoles cannot print Δ, ν
    settings = Settings()
    sessions = _db_sessions(settings)
    assets = tuple(a.assets)
    reg = load_asset_registry()
    classes = dict(zip(reg["asset_id"], reg["asset_class"], strict=True))
    probe = load_returns(assets, sessions[0], a.as_of, kind="log", as_of=a.as_of, settings=settings)
    first_data = int(np.argmax((~np.isnan(probe.values)).any(axis=1)))
    first_full = probe.dates[first_data + a.window - 1].astype(dt.date)  # full window behind it
    start = a.start or (first_full.replace(day=1) + dt.timedelta(days=32)).replace(day=1)
    warnings.simplefilter("ignore", NumericalWarning)  # ties / bounds are reported as flags

    t0 = time.perf_counter()
    hist = dependence_history(assets, start, a.as_of, window=a.window, p=a.p, settings=settings)
    t1 = time.perf_counter()
    spec = TailRiskSpec(n_paths=a.n_paths)
    risk = tail_risk_history(assets, start, a.as_of, window=a.window, spec=spec,
                             extra_copulas=(CopulaSpec(family="gaussian", corr_method="normal_scores"),),
                             settings=settings)
    t2 = time.perf_counter()
    bt_detail, bt_summary = var_backtest(risk, settings=settings)
    t3 = time.perf_counter()
    pairs = hist.pairs_frame()
    summary = hist.summary_frame()
    rframe = risk.frame()

    # ── crisis episodes (complete-case PIT windows) ──
    order_hrp = hrp_allocation(assets, a.as_of).order
    order = list(order_hrp) + [x for x in assets if x not in order_hrp]
    episodes: dict[str, dict[str, object]] = {}
    for name, before, stress in EPISODES:  # three episodes
        ep: dict[str, object] = {}
        for tag, t in (("before", before), ("stress", stress)):
            win, note = _episode_window(assets, t, a.window, settings, sessions)
            td = tail_dependence(win, p=a.p, archimedean=False)
            td_ranks[td.end] = pseudo_observations(win).ranks
            hrp = hrp_allocation(assets, t)
            pos = {x: i for i, x in enumerate(hrp.assets)}
            w = np.array([hrp.weights[pos[x]] for x in win.assets])
            dropped = 1.0 - float(w.sum())
            w = w / w.sum()
            rep = tail_risk_many(win, {"hrp": w, "equal": np.full(len(w), 1 / len(w))},
                                 spec)
            rep_g = tail_risk_many(win, {"hrp": w, "equal": np.full(len(w), 1 / len(w))},
                                   spec.model_copy(update={"methods": ("copula",),
                                                           "copula": CopulaSpec(family="gaussian", corr_method="normal_scores")}))
            ep[tag] = {"date": t, "td": td, "note": note, "rep": rep, "rep_g": rep_g, "w": w,
                       "assets": win.assets, "dropped": dropped,
                       "var_contrib": _var_contrib(log_to_simple(win.values), w)}
        episodes[name] = ep
    lam_pw, exc_pw, n_pw = _pairwise_panel(assets, EPISODES[0][2], a.window, settings, sessions,
                                           PAIRWISE_P)

    # latest window views
    win_last = log_window(assets, hist.dates[-1], a.window, settings, sessions)
    td_last = hist.results[-1]
    td_ranks[td_last.end] = pseudo_observations(win_last).ranks
    gfc_stress = episodes["GFC 2008"]["stress"]["td"]  # type: ignore[index]

    # ── figures ──
    sections: list[tuple[str, str, object]] = []
    for name, ep in episodes.items():
        b, s = ep["before"], ep["stress"]  # type: ignore[index]
        sections.append((f"{name}: before vs trough",
                         f"756-session PIT windows ending {b['date']}{b['note']} and {s['date']}{s['note']}. "
                         "Δ_L > 0: the pair crashes together more often than a Gaussian copula with the same "
                         "rank correlation predicts. Grey cells: asset not yet eligible (Spec 00 §4.3).",
                         dependence_heatmaps_figure({f"before {b['date']}": b["td"],
                                                     f"trough {s['date']}": s["td"]}, order)))
    sections.append(("GFC trough — pairwise-complete panel (Spec 05 Q13 exception)",
                     f"Each pair uses its own common history inside the window ending {EPISODES[0][2]}, so HYG "
                     f"and EMB appear. p = {PAIRWISE_P:g} because those pairs have only ~300–480 common "
                     f"sessions (k ≥ {TAIL_MIN_COUNT} required). Bivariate diagnostic only; never fed to a "
                     "multivariate model.",
                     pairwise_matrix_figure({f"λ̂_L({PAIRWISE_P:g})": lam_pw, f"Δ_L({PAIRWISE_P:g})": exc_pw},
                                            order, scales={f"λ̂_L({PAIRWISE_P:g})": (SEQ_SCALE, 0.0, 1.0),
                                                           f"Δ_L({PAIRWISE_P:g})": (CORR_SCALE, -0.5, 0.5)},
                                            title="GFC trough, pairwise-complete")))
    sections.append(("Rank correlation vs tail dependence (GFC trough)", "",
                     rho_vs_lambda_figure(gfc_stress, classes)))
    sections.append(("Rank correlation vs tail dependence (latest)", "",
                     rho_vs_lambda_figure(td_last, classes)))
    sections.append(("Tail concentration (latest window)",
                     "Left half L(q) = P(both below q)/q, right half R(q); asymmetry = crash dependence "
                     "stronger than rally dependence.", tail_concentration_figure(_curves(td_last, CURVE_PAIRS))))
    sections.append(("Dependence through time", "", dependence_history_figure(summary)))
    sections.append(("Clustering view (GFC trough)", "", tail_dendrogram_figure(gfc_stress)))
    for port in ("hrp", "equal"):
        sections.append((f"ES99 by method — {port}", "Error bars: 95% Monte Carlo band.",
                         es_comparison_figure(rframe, portfolio=port, alpha=0.99)))
    comp_rows = {}
    for name, ep in episodes.items():
        for tag in ("before", "stress"):
            e = ep[tag]  # type: ignore[index]
            ces = e["rep"]["hrp"].component_es[("copula_student_t", 0.99)]
            es = e["rep"]["hrp"].get("copula_student_t", 0.99).es
            full_c = np.zeros(len(assets))
            full_v = np.zeros(len(assets))
            for k, x in enumerate(e["assets"]):
                full_c[assets.index(x)] = ces[k] / es
                full_v[assets.index(x)] = e["var_contrib"][k]
            comp_rows[f"{name} {tag}"] = {"ces": full_c, "var": full_v}
    sections.append(("Euler ES99 vs variance contributions (HRP)", "",
                     component_es_figure(comp_rows, assets)))

    # ── tables ──
    ep_rows = []
    for name, ep in episodes.items():
        for tag in ("before", "stress"):
            e = ep[tag]  # type: ignore[index]
            td = e["td"]
            iu = np.triu_indices(len(td.assets), 1)
            for port in ("hrp", "equal"):
                r = e["rep"][port]
                ep_rows.append({
                    "episode": name, "window": tag, "end": str(e["date"]), "N": len(td.assets),
                    "T": td.n_obs, "nu": td.t_copula.nu, "mean_pearson": float(td.pearson[iu].mean()),
                    "mean_lambda_l": float(td.empirical_lower[iu].mean()),
                    "mean_excess_l": float(td.excess_lower[iu].mean()), "portfolio": port,
                    "es99_hist": r.get("historical", 0.99).es * 100,
                    "es99_gauss": r.get("gaussian", 0.99).es * 100,
                    "es99_gcop": e["rep_g"][port].get("copula_gaussian", 0.99).es * 100,
                    "es99_tcop": r.get("copula_student_t", 0.99).es * 100,
                })
    ep_table = pl.DataFrame(ep_rows)
    top = {f"{name} {tag}": _top_pairs(ep[tag]["td"]) for name, ep in episodes.items()  # type: ignore[index]
           for tag in ("before", "stress")}

    fmt = {c: ".3f" for c in ("nu", "mean_pearson", "mean_lambda_l", "mean_excess_l", "rho_tau",
                              "pearson", "lambda_l", "gauss_l", "excess_l", "se", "t_lambda")}
    fmt.update({c: ".2f" for c in ("es99_hist", "es99_gauss", "es99_gcop", "es99_tcop", "rate",
                                   "expected", "kupiec_lr", "kupiec_p")})
    body = [
        "<h1>Copulas, tail dependence & expected shortfall — Phase 2</h1>",
        f"<p>{len(assets)} ETFs, {len(hist.dates)} month-ends {hist.dates[0]} to {hist.dates[-1]}, "
        f"{a.window}-session PIT log-return windows, p = {a.p:g}, {a.n_paths:,} simulated paths "
        "(seed 42). Unconditional copulas on raw returns (Spec 05 Q9): volatility clustering inflates "
        "tail dependence measured in crisis windows.</p>",
        "<h2>Crisis windows — summary</h2><p>ES in % daily loss, 1-session horizon.</p>",
        f"<div class='scroll'>{_html_table(ep_table, fmt)}</div>",
    ]
    for k, df in top.items():
        body.append(f"<h2>Top pairs by excess Δ_L — {html_lib.escape(k)}</h2>")
        body.append(f"<div class='scroll'>{_html_table(df, fmt)}</div>")
    body.append("<h2>VaR backtest (next session, Kupiec POF)</h2>"
                "<p>Ex-post, look-ahead by design: realized loss on the session after each month-end.</p>")
    body.append(f"<div class='scroll'>{_html_table(bt_summary, fmt)}</div>")
    first = True
    for title, text, fig in sections:
        body.append(f"<h2>{html_lib.escape(title)}</h2>")
        if text:
            body.append(f"<p>{html_lib.escape(text)}</p>")
        body.append(pio.to_html(fig, full_html=False, include_plotlyjs=first,
                                config={"responsive": True}))
        first = False

    a.out.mkdir(parents=True, exist_ok=True)
    html_path = a.out / "tail_phase2.html"
    html_path.write_text(
        "<!doctype html><html lang='en'><head><meta charset='utf-8'>"
        "<meta name='viewport' content='width=device-width,initial-scale=1'>"
        f"<title>Tail Dependence Report</title><style>{CSS}</style></head><body>"
        + "\n".join(body) + "</body></html>", encoding="utf-8")
    pairs.write_csv(a.out / "tail_dependence_history.csv", float_precision=10)
    rframe.write_csv(a.out / "tail_risk_history.csv", float_precision=10)

    pl.Config.set_tbl_cols(-1)
    pl.Config.set_tbl_width_chars(240)
    pl.Config.set_tbl_hide_dataframe_shape(True)
    pl.Config.set_tbl_formatting("ASCII_MARKDOWN")
    with pl.Config(float_precision=3, tbl_rows=60):
        print(f"Tail report: {len(hist.dates)} month-ends {hist.dates[0]} .. {hist.dates[-1]}")
        print(ep_table)
        for k, df in top.items():
            print(f"\nTop excess Δ_L — {k}")
            print(df.head(5))
        print("\nPairwise-complete GFC trough, top Δ_L(0.10) involving HYG/EMB:")
        pw = [(assets[i], assets[j], exc_pw[i, j], lam_pw[i, j], n_pw[i, j])
              for i, j in combinations(range(len(assets)), 2)
              if np.isfinite(exc_pw[i, j]) and ({assets[i], assets[j]} & {"HYG", "EMB"})]
        for row in sorted(pw, key=lambda r: -r[2])[:6]:
            print(f"  {row[0]}–{row[1]}: Δ_L={row[2]:.3f}  λ̂_L={row[3]:.3f}  n={int(row[4])}")
        print("\nν̂ over history:", summary.select(
            pl.col("nu").min().alias("min"), pl.col("nu").median().alias("median"),
            pl.col("nu").max().alias("max"),
            pl.col("nu_at_bound").is_not_null().sum().alias("at_bound")))
        ratio = rframe.filter(pl.col("alpha") == 0.99).pivot(
            on="method", index=["date", "portfolio"], values="es").with_columns(
            (pl.col("copula_student_t") / pl.col("gaussian")).alias("t_over_gauss"),
            (pl.col("copula_student_t") / pl.col("copula_gaussian")).alias("t_over_gcop"),
            (pl.col("historical") / pl.col("gaussian")).alias("hist_over_gauss"))
        print("\nES99 ratios (mean over month-ends):")
        print(ratio.group_by("portfolio").agg(
            pl.col("t_over_gauss").mean(), pl.col("t_over_gcop").mean(),
            pl.col("hist_over_gauss").mean()).sort("portfolio"))
        print("\nVaR backtest:")
        print(bt_summary)
    print(f"dependence {t1 - t0:.0f}s, tail risk {t2 - t1:.0f}s, backtest {t3 - t2:.0f}s")
    print(f"wrote {html_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
