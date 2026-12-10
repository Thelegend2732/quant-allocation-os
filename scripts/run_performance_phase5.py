"""Phase 5 realized-performance report (Spec 10 §11).

Usage
-----
    uv run python scripts/run_performance_phase5.py --as-of 2026-12-09 --out reports/
    uv run python scripts/run_performance_phase5.py --cache-only        # iterate on metrics / report (A4)
    uv run python scripts/run_performance_phase5.py --rebuild-cache     # recompute the Phase 4 histories

Replays the 30 Phase 4 PIT weight histories (+ annual-refit runs for §9.3) and five static
benchmarks with execution at the close of t+1 (Spec 00 §4.4), linear costs on turnover against
weights drifted to the fill close, and reports realized metrics, Ledoit–Wolf ΔSharpe tests with
Holm adjustment, Deflated Sharpe, PIT-regime and episode diagnostics, refit sensitivity and
ex-ante vs ex-post calibration. Reads the local DuckDB only.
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

from quant_os.api.backtest import (
    ASSETS,
    DEFAULT_CACHE_DIR,
    evaluation_panel,
    load_regimes,
    load_schedules,
    phase4_cache,
    static_schedule,
)
from quant_os.backtest.conditional import calibration, episode_table, regime_label_agreement, regime_labels, regime_table
from quant_os.backtest.costs import break_even_cost
from quant_os.backtest.inference import (
    block_length,
    duplicate_clusters,
    dsr,
    holm,
    psr,
    sharpe_diff_hac,
    sharpe_diff_test,
)
from quant_os.backtest.metrics import drawdown, performance_summary, rolling_sharpe_vol, sharpe
from quant_os.backtest.replay import ReplayResult, WeightSchedule, replay
from quant_os.core.constants import (
    BOOT_BLOCK_MAX,
    BOOT_BLOCK_MIN,
    BOOT_REPS,
    COST_GRID_BPS,
    DUP_TE_TOL,
    EPISODES,
    HEADLINE_COST_BPS,
    TRADING_DAYS,
    VT_TARGET_VOL,
)
from quant_os.data.registry import REFERENCE_WEIGHTS
from quant_os.viz.performance import (
    calibration_figure,
    cost_sensitivity_figure,
    episode_figure,
    forest_figure,
    regime_performance_figure,
    rolling_figure,
    wealth_drawdown_figure,
)
from quant_os.viz.regimes import state_names

C = HEADLINE_COST_BPS
SHORT = {"a) Σ window": "(a) Σ window", "b) Σ_mix": "(b) Σ_mix", "c) regime_blend": "(c) blend",
         "d) Σ_mix + VT(SHY)": "(d) Σ_mix+VT", "e) BL regime_tilt on Σ_mix": "(e) BL tilt",
         "f) BL regime_tilt + VT(SHY)": "(f) BL tilt+VT"}
BENCH = {"60/40": {"SPY": 0.6, "IEF": 0.4}, "EW": None, "w_eq (static)": dict(REFERENCE_WEIGHTS),
         "SPY": {"SPY": 1.0}, "SHY": {"SHY": 1.0}}
CSS = """body{font-family:Inter,-apple-system,Segoe UI,Roboto,sans-serif;color:#191919;max-width:1180px;margin:24px auto;
padding:0 16px}h1{font-size:24px}h2{font-size:18px;margin-top:32px;border-bottom:1px solid #e6e6e6}
h3{font-size:14px;margin-top:20px}table{border-collapse:collapse;font-size:12px;margin:8px 0}
td,th{border-bottom:1px solid #e6e6e6;padding:3px 8px;text-align:right}th{background:#fafafa}
td:first-child,th:first-child{text-align:left}p,li{font-size:13px;color:#444}"""
PCT = {"cagr", "excess_cagr_rf", "excess_cagr_shy", "vol", "mdd", "cvar95_m", "var95_m", "turnover_m",
       "turnover_ann", "hit_rate", "te", "active_return", "mean_ann_arith", "cagr_chained", "worst_month",
       "mdd_chained", "mdd_within_mean", "cum_return", "worst_day", "ex_ante_median", "realized_median",
       "realized_full", "share_realized_above", "vt_binding_share", "realized_median_binding",
       "realized_median_free", "target", "active_weight", "label_disagreement", "CAGR net", "Vol", "MDD net",
       "CVaR95 m", "Turnover m", "DSR", "PSR(0)", "excess CAGR vs SHY"}
SIGNED = {"lag cost (ΔSR)", "ΔSR vs base", "delta_sr", "ci_low", "ci_high", "delta_sr_gross", "ΔSR annual−monthly"}


def _args(argv: list[str] | None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--as-of", type=dt.date.fromisoformat, default=dt.date(2026, 12, 9))
    p.add_argument("--out", type=Path, default=Path("reports"))
    p.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE_DIR)
    p.add_argument("--rebuild-cache", action="store_true", help="recompute the Phase 4 histories (~30 min)")
    p.add_argument("--cache-only", action="store_true", help="fail if the cache is missing (fast iteration)")
    p.add_argument("--reps", type=int, default=BOOT_REPS, help="bootstrap replications")
    return p.parse_args(argv)


def _fmt(c: str, v: Any, dec: int) -> str:
    if isinstance(v, bool) or v is None:
        return "" if v is None else str(v)
    if isinstance(v, float):
        if not np.isfinite(v):
            return "—" if np.isnan(v) else ("∞" if v > 0 else "−∞")
        if c in PCT:
            return f"{v:.1%}"
        return f"{v:+.{dec}f}" if c in SIGNED else f"{v:.{dec}f}"
    return html_lib.escape(str(v))


def _table(df: pl.DataFrame, dec: int = 3) -> str:
    head = "".join(f"<th>{html_lib.escape(c)}</th>" for c in df.columns)
    body = ["<tr>" + "".join(f"<td>{_fmt(c, v, dec)}</td>" for c, v in zip(df.columns, row, strict=True)) + "</tr>"
            for row in df.iter_rows()]
    return f"<table><tr>{head}</tr>{''.join(body)}</table>"


def _weekly(d: np.ndarray, v: np.ndarray, how: str = "last") -> tuple[np.ndarray, np.ndarray]:
    """Display-only weekly sampling (figures stay light): last value, or the weekly max (drawdowns)."""
    wk = (d.astype("datetime64[D]").astype(np.int64) + 3) // 7  # Monday-based week id
    _, first, inv = np.unique(wk, return_index=True, return_inverse=True)
    last = np.r_[first[1:], d.size] - 1
    if how == "max":
        out = np.full(first.size, -np.inf)
        np.maximum.at(out, inv, np.nan_to_num(v, nan=-np.inf))
        out[~np.isfinite(out)] = np.nan
        return d[last], out
    return d[last], v[last]


class Book:
    """Replays of one sample, aligned helpers for r_f and SHY."""

    def __init__(self, sessions: np.ndarray, returns: np.ndarray, rf: np.ndarray) -> None:
        self.sessions, self.returns, self.rf = sessions, returns, rf
        self.shy = returns[:, ASSETS.index("SHY")]
        self.res: dict[str, ReplayResult] = {}
        self.sched: dict[str, WeightSchedule] = {}

    def add(self, label: str, s: WeightSchedule, execution: str = "fill_t1") -> ReplayResult:
        res = replay(s, self.sessions, self.returns, execution=execution)  # type: ignore[arg-type]
        self.res[label], self.sched[label] = res, s
        return res

    def idx(self, res: ReplayResult) -> np.ndarray:
        return np.searchsorted(self.sessions, res.dates)

    def excess(self, label: str, cost: float = C) -> np.ndarray:
        r = self.res[label]
        return r.returns(cost) - self.rf[self.idx(r)]

    def summary(self, label: str, cost: float = C) -> dict[str, Any]:
        r = self.res[label]
        i = self.idx(r)
        s = performance_summary(r.returns(cost), self.rf[i], self.shy[i], r.segment, r.complete,
                                r.turnover_realized)
        s.update(start=str(r.dates[0]), end=str(r.dates[-1]), sharpe_gross=sharpe(r.gross, self.rf[i]))
        return s


def main(argv: list[str] | None = None) -> int:  # noqa: PLR0915 - linear report script
    args = _args(argv)
    args.out.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    warnings.simplefilter("ignore")
    path = phase4_cache(args.as_of, args.cache_dir, rebuild=args.rebuild_cache, cache_only=args.cache_only)
    sched = load_schedules(path)
    regs = load_regimes(path)
    sessions, rets, rf = evaluation_panel(dt.date(2007, 12, 1), args.as_of)
    print(f"panel {sessions[0]} → {sessions[-1]} ({sessions.size} sessions); cache {path.name}")
    names = state_names(regs["monthly"][1].shape[1])

    def label(k: tuple[str, str, str, str]) -> str:
        return f"{SHORT[k[0]]} | {k[1]} | {k[2]}" + ("" if k[3] in ("none", "monthly") else " | annual")

    morder = ("ERC", "HRP", "GMV", "MV(BL eq)", "MV(BL tilt)")
    main_keys = sorted((k for k in sched if k[3] in ("none", "monthly")),
                       key=lambda k: (k[2] != "policy", k[0], morder.index(k[1])))
    full_dates = sched[("a) Σ window", "ERC", "long_only", "none")].dates
    common_dates = sched[("b) Σ_mix", "ERC", "long_only", "monthly")].dates
    common_start = common_dates[0]

    # ---------------------------------------------------------------- replays
    com, full, lagfree = Book(sessions, rets, rf), Book(sessions, rets, rf), Book(sessions, rets, rf)
    keymap: dict[str, tuple[str, str, str, str]] = {}
    for k in main_keys:  # 30 strategies (discrete set)
        lab = label(k)
        keymap[lab] = k
        s = sched[k].restrict(start=common_start)
        com.add(lab, s)
        lagfree.add(lab, s, "close_t")
        if k[0].startswith("a)"):
            full.add(lab, sched[k])
    for b, tgt in BENCH.items():  # five benchmarks
        com.add(b, static_schedule(b, common_dates, sessions, rets, tgt))
        lagfree.add(b, static_schedule(b, common_dates, sessions, rets, tgt), "close_t")
        full.add(b, static_schedule(b, full_dates, sessions, rets, tgt))
    annual = Book(sessions, rets, rf)
    for k in (k for k in sched if k[3] == "annual"):  # refit sensitivity runs
        annual.add(label(k), sched[k].restrict(start=common_start))
    strat = [label(k) for k in main_keys]
    print(f"replays done in {time.perf_counter() - t0:.0f}s ({len(com.res)} common, {len(full.res)} full)")

    # ---------------------------------------------------------------- baselines, tests, DSR
    def base_of(lab: str) -> str | None:
        v, m, p, _ = keymap[lab]
        if v.startswith("a)"):
            return None
        bm = m if v.startswith(("b)", "c)")) else "MV(BL eq)"
        return f"{SHORT['a) Σ window']} | {bm} | {p}"

    labels_all = strat + list(BENCH)
    # Benchmarks first, so a duplicate cluster is represented by its plain name (e.g. w_eq (static)).
    dup = duplicate_clusters({lab: com.res[lab].returns(C) for lab in [*BENCH, *strat]}, DUP_TE_TOL)
    tests: list[dict[str, Any]] = []
    for lab in strat:  # ≈ 22 comparisons (discrete)
        b = base_of(lab)
        if b is None:
            continue
        x, y = com.excess(lab), com.excess(b)
        dup_base = dup[lab] == dup[b]
        t = sharpe_diff_test(x, y, reps=args.reps)
        act = {k: v for k, v in _active(com.res[lab].returns(C), com.res[b].returns(C)).items()}
        g = [sharpe(com.res[lab].returns(c), rf[com.idx(com.res[lab])]) - sharpe(com.res[b].returns(c),
             rf[com.idx(com.res[b])]) for c in COST_GRID_BPS]
        tests.append({"strategy": lab, "baseline": b, "preset": keymap[lab][2], "delta_sr": t.delta_sr,
                      "ci_low": t.ci_low, "ci_high": t.ci_high, "p_value": t.p_value, "block": t.block,
                      "duplicate_of_baseline": dup_base, "te": act["te"], "ir": act["ir"],
                      "delta_sr_gross": g[0],
                      "break_even_bps": float("nan") if dup_base else break_even_cost(COST_GRID_BPS, g)})
    for preset in ("long_only", "policy"):  # two Holm families
        fam = [r for r in tests if r["preset"] == preset and not r["duplicate_of_baseline"]]
        for r, p in zip(fam, holm([r["p_value"] for r in fam]), strict=True):
            r["p_holm"] = float(p)
            r["significant_holm"] = bool(p < 0.05)
        for r in tests:
            if r["preset"] == preset and r["duplicate_of_baseline"]:
                r["p_holm"], r["significant_holm"] = float("nan"), False
    # Block-length sensitivity (Spec 10 Rev 2 R3): Rev 1 selector (max over levels and squares) capped /
    # uncapped, headline b on ψ, prewhitened QS HAC. Holm per preset on the same families.
    sens: dict[str, dict[str, float]] = {}
    for r in tests:  # ≈ 18 non-duplicate pairs (discrete)
        if r["duplicate_of_baseline"]:
            continue
        x, y = com.excess(r["strategy"]), com.excess(r["baseline"])
        b_old = max(block_length(x), block_length(y), block_length(x**2), block_length(y**2))
        b_cap = int(np.clip(round(b_old), BOOT_BLOCK_MIN, BOOT_BLOCK_MAX))
        b_raw = max(int(round(b_old)), BOOT_BLOCK_MIN)
        sens[r["strategy"]] = {
            "b cap 63": b_cap, "p cap 63": sharpe_diff_test(x, y, reps=args.reps, block=b_cap).p_value,
            "b uncapped": b_raw, "p uncapped": sharpe_diff_test(x, y, reps=args.reps, block=b_raw).p_value,
            "b ψ": r["block"], "p ψ": r["p_value"], "p QS": sharpe_diff_hac(x, y)[1]}
    for preset in ("long_only", "policy"):  # two Holm families
        fam = [r["strategy"] for r in tests if r["preset"] == preset and not r["duplicate_of_baseline"]]
        for col in ("cap 63", "uncapped", "ψ", "QS"):  # four selectors
            for lab, ph in zip(fam, holm([sens[f]["p " + col] for f in fam]), strict=True):
                sens[lab]["Holm " + col] = float(ph)
    sens_tab = pl.DataFrame([{"strategy": lab, **v} for lab, v in sens.items() if lab.startswith("(d)")])
    reps_ = sorted(set(dup.values()), key=labels_all.index)  # table order
    trial_sr = [float(np.mean(com.excess(r)) / np.std(com.excess(r), ddof=1)) for r in reps_]
    print(f"tests done in {time.perf_counter() - t0:.0f}s; {len(reps_)} distinct trials of {len(labels_all)}")

    # ---------------------------------------------------------------- summary tables
    tmap = {r["strategy"]: r for r in tests}

    def headline(book: Book, labs: list[str], with_tests: bool) -> pl.DataFrame:
        rows = []
        for lab in labs:  # strategies (discrete)
            s = book.summary(lab)
            row = {"strategy": lab, "CAGR net": s["cagr"], "excess CAGR vs SHY": s["excess_cagr_shy"],
                   "Vol": s["vol"], "Sharpe gross": s["sharpe_gross"], "Sharpe net": s["sharpe"],
                   "Sortino": s["sortino"], "Calmar": s["calmar"], "MDD net": s["mdd"],
                   "MDD underwater (m)": s["longest_underwater"] / 21.0, "CVaR95 m": s["cvar95_m"],
                   "skew m": s["skew_m"], "Turnover m": s["turnover_m"]}
            if with_tests:
                t = tmap.get(lab)
                row.update({"ΔSR vs base": t["delta_sr"] if t else float("nan"),
                            "CI95": f"[{t['ci_low']:+.2f}, {t['ci_high']:+.2f}]" if t else "",
                            "p Holm": t["p_holm"] if t else float("nan"),
                            "PSR(0)": psr(book.excess(lab)), "DSR": dsr(book.excess(lab), trial_sr),
                            "dup of": "" if dup[lab] == lab else dup[lab]})
            rows.append(row)
        return pl.DataFrame(rows)

    head_com = headline(com, labels_all, True)
    full_labs = [lab for lab in strat if keymap[lab][0].startswith("a)")] + list(BENCH)
    head_full = headline(full, full_labs, False)
    detail = pl.DataFrame([{"strategy": lab, "sample": smp, **{k: v for k, v in bk.summary(lab).items()}}
                           for smp, bk, labs in (("common", com, labels_all), ("full", full, full_labs))
                           for lab in labs])
    lag = pl.DataFrame([{"strategy": lab, "Sharpe net (t+1 fill)": com.summary(lab)["sharpe"],
                         "Sharpe net (close t, no lag)": lagfree.summary(lab)["sharpe"],
                         "lag cost (ΔSR)": lagfree.summary(lab)["sharpe"] - com.summary(lab)["sharpe"]}
                        for lab in labels_all])
    cost_tab = pl.DataFrame([{"strategy": lab, **{f"SR net {int(c)}bp": com.summary(lab, c)["sharpe"]
                                                  for c in COST_GRID_BPS}} for lab in labels_all])

    # ---------------------------------------------------------------- regimes
    rdates, rp, rq = regs["monthly"]
    reg_rows, regq_rows = [], []
    for lab in labels_all:  # strategies (discrete)
        res = com.res[lab]
        lab_p = regime_labels(res.decision_dates, rdates, rp)
        lab_q = regime_labels(res.decision_dates, rdates, rq)
        reg_rows += [{"strategy": lab, **r} for r in regime_table(res, rf[com.idx(res)], lab_p, names, C)]
        regq_rows += [{"strategy": lab, **r} for r in regime_table(res, rf[com.idx(res)], lab_q, names, C)]
    reg_df = pl.DataFrame(reg_rows, infer_schema_length=None)
    regq_df = pl.DataFrame(regq_rows, infer_schema_length=None)
    lab_p0 = regime_labels(common_dates, rdates, rp)
    lab_q0 = regime_labels(common_dates, rdates, rq)
    regime_months = pl.DataFrame({"regime": names,
                                  "months (argmax p_t|t)": [int((lab_p0 == k).sum()) for k in range(len(names))],
                                  "months (argmax q_t+1|t)": [int((lab_q0 == k).sum()) for k in range(len(names))]})
    mom_path = args.out / "regime_moments_asof.csv"
    mom = pl.read_csv(mom_path) if mom_path.exists() else None

    # ---------------------------------------------------------------- episodes
    ep_rows = []
    for lab in labels_all:  # strategies (discrete)
        bk = full if lab in full.res else com
        res = bk.res[lab]
        ep_rows += [{"strategy": lab, **r} for r in episode_table(res.dates, res.returns(C), EPISODES)]
    ep_df = pl.DataFrame(ep_rows, infer_schema_length=None)

    # ---------------------------------------------------------------- refit sensitivity
    ref_rows = []
    ad, ap, _ = regs["annual"]
    for lab_a, res_a in annual.res.items():  # refit runs (discrete)
        lab_m = lab_a.removesuffix(" | annual")
        sm, sa = com.summary(lab_m), annual.summary(lab_a)
        t = sharpe_diff_test(annual.excess(lab_a), com.excess(lab_m), reps=args.reps)
        wm, wa = com.sched[lab_m], annual.sched[lab_a]
        common, i1, i2 = np.intersect1d(wm.dates, wa.dates, return_indices=True)
        ref_rows.append({
            "strategy": lab_m, "Sharpe net monthly": sm["sharpe"], "Sharpe net annual": sa["sharpe"],
            "ΔSR annual−monthly": t.delta_sr, "p": t.p_value, "CAGR monthly": sm["cagr"], "CAGR annual": sa["cagr"],
            "MDD monthly": sm["mdd"], "MDD annual": sa["mdd"], "vol monthly": sm["vol"], "vol annual": sa["vol"],
            "active_weight": float(0.5 * np.abs(wm.weights[i1] - wa.weights[i2]).sum(1).mean()),
            "label_disagreement": regime_label_agreement(regime_labels(common, rdates, rp),
                                                         regime_labels(common, ad, ap)),
        })
    ref_df = pl.DataFrame(ref_rows)
    for c in ("CAGR monthly", "CAGR annual", "MDD monthly", "MDD annual", "vol monthly", "vol annual"):
        PCT.add(c)

    # ---------------------------------------------------------------- calibration
    cal_rows, cal_pts = [], {}
    for lab in strat:  # strategies with ex-ante forecasts (discrete)
        for smp, bk in (("common", com), ("full", full)):
            if lab not in bk.res or (smp == "full" and not keymap[lab][0].startswith("a)")):
                continue
            res, s = bk.res[lab], bk.sched[lab]
            pos = np.searchsorted(s.dates, res.decision_dates)
            vt = keymap[lab][0].startswith(("d)", "f)"))
            out = calibration(res, s.ex_ante_vol[pos], s.vt_scale[pos] if vt else None,
                              VT_TARGET_VOL if vt else None)
            cal_rows.append({"strategy": lab, "sample": smp, **out})
            if smp == "common" and keymap[lab][2] == "policy" and keymap[lab][1] in ("ERC", "MV(BL eq)", "MV(BL tilt)"):
                ok = res.complete
                seg = res.segment
                cnt = np.bincount(seg, minlength=ok.size)
                s1 = np.bincount(seg, weights=res.gross, minlength=ok.size)
                s2 = np.bincount(seg, weights=res.gross**2, minlength=ok.size)
                real = np.sqrt(np.maximum((s2 - s1**2 / np.maximum(cnt, 1)) / np.maximum(cnt - 1, 1), 0) * TRADING_DAYS)
                cal_pts[lab] = (s.ex_ante_vol[pos][ok], real[ok])
    cal_df = pl.DataFrame(cal_rows, infer_schema_length=None)

    # ---------------------------------------------------------------- figures
    figs: list[tuple[str, Any]] = []
    key_vis = {"(a) Σ window | ERC | {p}", "(b) Σ_mix | ERC | {p}", "(a) Σ window | MV(BL eq) | {p}",
               "(d) Σ_mix+VT | MV(BL eq) | {p}", "(e) BL tilt | MV(BL tilt) | {p}", "(f) BL tilt+VT | MV(BL tilt) | {p}",
               "60/40", "EW"}
    for preset in ("policy", "long_only"):  # two presets
        labs = [lab for lab in strat if keymap[lab][2] == preset] + list(BENCH)
        vis = {v.format(p=preset) for v in key_vis}
        wealth = {lab: _weekly(com.res[lab].dates, com.res[lab].wealth(C)) for lab in labs}
        dds = {lab: _weekly(com.res[lab].dates, drawdown(com.res[lab].returns(C)), "max") for lab in labs}
        figs.append((f"Wealth and drawdowns — common sample, {preset} preset (net {C:g} bp)",
                     wealth_drawdown_figure(wealth, dds, vis, f"Common sample 2011–2026 · {preset}", EPISODES)))
        rs, rv = {}, {}
        for lab in labs:  # strategies (discrete)
            res = com.res[lab]
            s_, v_ = rolling_sharpe_vol(res.returns(C), rf[com.idx(res)])
            rs[lab], rv[lab] = _weekly(res.dates, s_), _weekly(res.dates, v_)
        figs.append((f"Rolling 36-month Sharpe and volatility — {preset}", rolling_figure(rs, rv, vis, preset)))
        figs.append((f"Cost sensitivity — {preset}", cost_sensitivity_figure(
            COST_GRID_BPS, {lab: [com.summary(lab, c)["sharpe"] for c in COST_GRID_BPS] for lab in labs},
            {lab: com.summary(lab)["turnover_m"] for lab in labs}, vis, preset)))
    fl = full_labs
    figs.insert(2, ("Wealth and drawdowns — full sample 2008–2026, (a) and benchmarks", wealth_drawdown_figure(
        {lab: _weekly(full.res[lab].dates, full.res[lab].wealth(C)) for lab in fl},
        {lab: _weekly(full.res[lab].dates, drawdown(full.res[lab].returns(C)), "max") for lab in fl},
        {"(a) Σ window | ERC | policy", "(a) Σ window | HRP | policy", "(a) Σ window | MV(BL eq) | policy",
         "60/40", "EW"}, "Full sample incl. GFC", EPISODES)))
    figs.append(("ΔSharpe vs baseline (Ledoit–Wolf, 95 % CI)", forest_figure(tests, "ΔSharpe vs baseline")))
    sel = [v.format(p="policy") for v in ("(a) Σ window | ERC | {p}", "(b) Σ_mix | ERC | {p}",
                                          "(a) Σ window | MV(BL eq) | {p}", "(d) Σ_mix+VT | MV(BL eq) | {p}",
                                          "(e) BL tilt | MV(BL tilt) | {p}", "(f) BL tilt+VT | MV(BL tilt) | {p}")]
    sel += ["60/40", "EW"]
    figs.append(("Performance by PIT regime — policy preset", regime_performance_figure(
        reg_rows, sel, names, "By PIT regime at the decision date (net 10 bp)")))
    figs.append(("Historical episodes", episode_figure(ep_rows, sel, list(EPISODES), "Episodes (net 10 bp)")))
    figs.append(("Ex-ante vs realized volatility — policy preset", calibration_figure(
        cal_pts, VT_TARGET_VOL, "Calibration (complete months only)")))

    # ---------------------------------------------------------------- CSV outputs
    daily = []
    for smp, bk in (("common", com), ("full", full)):
        for lab, res in bk.res.items():  # strategies (discrete)
            daily.append(pl.DataFrame({"sample": smp, "strategy": lab, "date": res.dates, "gross": res.gross,
                                       **{f"net_{int(c)}": res.net[c] for c in COST_GRID_BPS if c},
                                       "wealth_net_10": res.wealth(C), "drawdown_net_10": drawdown(res.returns(C))}))
    pl.concat(daily).write_csv(args.out / "performance_daily.csv")
    detail.write_csv(args.out / "performance_summary.csv")
    pl.DataFrame(tests).write_csv(args.out / "performance_tests.csv")
    reg_df.write_csv(args.out / "performance_regimes.csv")
    ep_df.write_csv(args.out / "performance_episodes.csv")
    cal_df.write_csv(args.out / "performance_calibration.csv")

    # ---------------------------------------------------------------- HTML
    last = com.res[strat[0]]
    partial_n = int((last.segment == last.segment.max()).sum())
    sig = [r for r in tests if r.get("significant_holm")]
    best = (head_com.filter(pl.col("dup of") == "")  # one row per distinct trial (A2)
            .sort("Sharpe net", descending=True).head(5))
    intro = (
        f"<h1>Phase 5 — Realized performance &amp; out-of-sample evaluation (Spec 10)</h1>"
        f"<p>As of {args.as_of}. Returns through {sessions[-1]}. Decisions at month-end closes are filled at the "
        f"close of the next session (Spec 00 §4.4); the first return of a decision is the session after the fill. "
        f"Buy-and-hold between fills; turnover and costs against weights drifted to the fill close; headline costs "
        f"{C:g} bp per side. Common sample: {common_dates.size} decisions {common_dates[0]} → {common_dates[-1]} "
        f"(first return {com.res['60/40'].dates[0]}); full sample: {full_dates.size} decisions for (a) and "
        f"benchmarks. Time-series figures are sampled weekly for size (drawdown = weekly maximum); every metric "
        f"uses daily returns. The final holding period is partial ({partial_n} sessions): it is in the wealth curves and "
        f"daily-return metrics, excluded from monthly statistics (A1). Excess returns over DTB3. "
        f"{len(reps_)} distinct trials among {len(labels_all)} series (TE ≤ 1 bp clustered, A2). "
        f"{len(sig)} of {sum(not r['duplicate_of_baseline'] for r in tests)} ΔSharpe tests significant after Holm "
        f"at 5 %.</p>")
    caveats = (
        "<h2>Caveats</h2><ol>"
        "<li>Not a clean out-of-sample test of the research process: the universe, REFERENCE_WEIGHTS, δ, τ, K = 3, "
        "the 8 % target and the 2005 history start were chosen with knowledge of the whole period. Weights are "
        "point-in-time given those choices; the choices are not. DSR covers the multiplicity of variants only.</li>"
        "<li><code>is_lag_assumed</code> macro cells embed later revisions in pre-archive history (Spec 03 Q4/R1).</li>"
        "<li>ETF total returns with dividends reinvested at the close; no withholding tax.</li>"
        "<li>One-session implementation lag and linear costs only; no market impact (Spec 11).</li>"
        "<li>Regime-conditional statistics rest on few months per regime and are descriptive, not tested.</li>"
        "<li>MV(BL eq) in (a), (b), (c) is the static w_eq portfolio (Spec 07 E1, Spec 08 C3); its rows are "
        "duplicates and are excluded from Holm and counted once in the DSR.</li></ol>")
    parts = [intro, "<h2>Headline — common sample (net 10 bp)</h2>", _table(head_com),
             "<h3>Top 5 by net Sharpe (distinct trials)</h3>", _table(best.select("strategy", "Sharpe net", "DSR", "CAGR net", "MDD net")),
             "<h2>Full sample 2008–2026 — (a) and benchmarks (net 10 bp)</h2>", _table(head_full),
             "<h2>ΔSharpe tests vs baseline (Ledoit–Wolf, net 10 bp)</h2>",
             _table(pl.DataFrame(tests).select("strategy", "baseline", "delta_sr", "ci_low", "ci_high", "p_value",
                                               "p_holm", "significant_holm", "duplicate_of_baseline", "block",
                                               "te", "ir", "delta_sr_gross", "break_even_bps")),
             "<h3>Block-length sensitivity of the borderline pairs (Spec 10 Rev 2)</h3>",
             "<p>The headline block length is Politis–White on the influence function ψ of the Sharpe difference "
             "(common volatility cancels). The Rev 1 selector took the maximum over both series and their squares and "
             "hit the 63-session cap through volatility clustering. Holm per preset on the same families. "
             "<b>(d) Σ_mix+VT vs w_eq is borderline</b>: its Holm p-value moves across 5 % with the block / HAC "
             "choice. QS = asymptotic test with a VAR(1)-prewhitened Quadratic-Spectral HAC (diagnostic).</p>",
             _table(sens_tab),
             "<h2>Net Sharpe by cost level</h2>", _table(cost_tab),
             "<h2>Execution-lag sensitivity</h2>", _table(lag),
             "<h2>Performance by PIT regime (argmax p<sub>t|t</sub> at the decision date, complete months)</h2>",
             _table(regime_months), _table(reg_df)]
    if mom is not None:
        parts += ["<h3>Ex-ante regime moments at the last month-end (Spec 08, in-sample estimates)</h3>",
                  _table(mom.select("asset", *[c for c in mom.columns if c.startswith(("mu_ex_", "vol_"))]))]
    parts += ["<h3>Appendix — conditioning on argmax q<sub>t+1|t</sub></h3>", _table(regq_df),
              "<h2>Historical episodes (net 10 bp)</h2>", _table(ep_df.drop("first", "last", "cagr", strict=False)),
              "<h2>Refit sensitivity — PIT monthly vs annual refit (net 10 bp)</h2>", _table(ref_df),
              "<h2>Ex-ante vs ex-post volatility (complete months)</h2>",
             "<p>Mincer–Zarnowitz is shown as — when the ex-ante variance is almost constant (CV < 0.15, the "
             "vol-target variants): the slope is not identified there (Spec 10 Rev 1 R6).</p>", _table(cal_df)]
    first = True
    for title, fig in figs:
        parts.append(f"<h2>{html_lib.escape(title)}</h2>")
        parts.append(pio.to_html(fig, include_plotlyjs=first, full_html=False, config={"displaylogo": False}))
        first = False
    parts.append(caveats)
    page = (f"<!doctype html><html><head><meta charset='utf-8'><title>Phase 5 performance</title>"
            f"<style>{CSS}</style></head><body>{''.join(parts)}</body></html>")
    (args.out / "performance_phase5.html").write_text(page, encoding="utf-8")
    with pl.Config(tbl_rows=80, tbl_cols=20, tbl_width_chars=260, float_precision=4):
        print(head_com.select("strategy", "CAGR net", "Vol", "Sharpe net", "MDD net", "Turnover m", "ΔSR vs base",
                              "p Holm", "DSR"))
        print(head_full.select("strategy", "CAGR net", "Vol", "Sharpe net", "MDD net"))
        print(ref_df)
        print(cal_df.filter(pl.col("sample") == "common").select("strategy", "ex_ante_median", "realized_median",
                                                                 "realized_full", "vfr_median", "mz_beta"))
    print(f"wrote {args.out / 'performance_phase5.html'} in {time.perf_counter() - t0:.0f}s")
    return 0


def _active(r: np.ndarray, b: np.ndarray) -> dict[str, float]:
    from quant_os.backtest.metrics import active_stats

    return active_stats(r, b)


if __name__ == "__main__":
    sys.exit(main())
