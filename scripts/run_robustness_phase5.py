"""Phase 5 robustness report: overfitting (CSCV/CPCV, PBO, DSR, MinTRL) and trading frictions (Spec 11 §11).

Usage
-----
    uv run python scripts/run_robustness_phase5.py --as-of 2026-12-09 --out reports/ --cache-only

Reuses the Spec 10 Phase 5 cache (PIT weight histories) and the local DuckDB (returns, DTB3, raw
OHLCV). No allocation is recomputed with --cache-only. Writes ``robustness_phase5.html`` and CSVs.
"""

from __future__ import annotations

import argparse
import datetime as dt
import html as html_lib
import time
import warnings
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import plotly.io as pio
import polars as pl
from run_performance_phase5 import BENCH, CSS, SHORT, _weekly

from quant_os.api.backtest import (
    ASSETS,
    DEFAULT_CACHE_DIR,
    evaluation_panel,
    load_regimes,
    load_schedules,
    phase4_cache,
    static_schedule,
)
from quant_os.backtest.conditional import regime_labels
from quant_os.backtest.cv import block_partition, cscv_splits, n_paths, split_sharpes
from quant_os.backtest.frictions import (
    CostModel,
    apply_fill_costs,
    break_even,
    compound_to_sessions,
    dollar_adv,
    ewma_vol,
    fill_costs,
    open_schedule,
    overnight_returns,
    rows_at,
    split_fill_days,
    trades,
)
from quant_os.backtest.inference import (
    duplicate_clusters,
    dsr,
    effective_trials,
    expected_max_sr,
    min_trl,
    psr,
    sharpe_diff_test,
)
from quant_os.backtest.metrics import cagr, performance_summary, sharpe
from quant_os.backtest.overfitting import PBOResult, cpcv_path_stats, pbo
from quant_os.backtest.replay import ReplayResult, WeightSchedule, replay
from quant_os.backtest.selection import walk_forward_selection
from quant_os.core.constants import (
    AUM_GRID,
    AUM_HEADLINE,
    BOOT_REPS,
    COST_GRID_BPS_S11,
    CSCV_BLOCKS,
    CSCV_SENS_BLOCKS,
    CSCV_SENS_EMBARGO,
    CSCV_TEST,
    CV_EMBARGO,
    DUP_TE_TOL,
    HEADLINE_COST_BPS,
    IMPACT_Y,
    MINTRL_ALPHA,
    REGIME_MULT_GRID,
    SLIP_KAPPA,
    SLIP_KAPPA_GRID,
    TIER_COSTS_BPS,
    TRADING_DAYS,
    WFS_LOOKBACK,
    WFS_SENS_LOOKBACK,
)
from quant_os.data import load_ohlcv
from quant_os.viz.robustness import (
    capacity_figure,
    degradation_figure,
    dominance_figure,
    erosion_figure,
    logit_figure,
    path_figure,
    rank_selection_figure,
    wfs_figure,
)

C = HEADLINE_COST_BPS
ANN = np.sqrt(TRADING_DAYS)
BENCH_ONLY = ("60/40", "EW", "SPY", "SHY")  # removed for the Phase 4-only family (w_eq stays: it is Phase 4 MV(BL eq))
PCT = {"CAGR", "CAGR net", "MDD", "vol", "p_oos_loss", "PBO", "share paths SR < 60/40", "turnover_m",
       "PSR(0)", "DSR N=29", "DSR N̂", "DSR N=35", "DSR N_PR", "DSR N_clust", "DSR N=30", "selected share",
       "cagr", "mdd", "share of splits", "share paths SR < w_eq", "CAGR 10 bp", "CAGR median",
       "MDD median", "MDD 95%"}
SIGNED = {"ΔSR", "ΔSR L", "ΔSR V", "ΔSR I", "delta_sr", "ci_low", "ci_high", "slope", "lag cost (ΔSR)",
          "ΔSR open vs fill", "ΔSR tier − uniform", "ΔSR vs 60/40"}


def _args(argv: list[str] | None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--as-of", type=dt.date.fromisoformat, default=dt.date(2026, 12, 9))
    p.add_argument("--out", type=Path, default=Path("reports"))
    p.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE_DIR)
    p.add_argument("--rebuild-cache", action="store_true")
    p.add_argument("--cache-only", action="store_true")
    p.add_argument("--blocks", type=int, default=CSCV_BLOCKS)
    p.add_argument("--test-blocks", type=int, default=CSCV_TEST)
    p.add_argument("--embargo", type=int, default=CV_EMBARGO)
    p.add_argument("--reps", type=int, default=BOOT_REPS, help="bootstrap replications (WFS tests)")
    return p.parse_args(argv)


def _fmt(c: str, v: Any, dec: int) -> str:
    if isinstance(v, bool) or v is None:
        return "" if v is None else str(v)
    if isinstance(v, (float, np.floating)):
        v = float(v)
        if not np.isfinite(v):
            return "—" if np.isnan(v) else ("∞" if v > 0 else "−∞")
        if c in PCT:
            return f"{v:.1%}"
        if c.startswith("MinTRL") or c.startswith("A* ") or c.startswith("A0"):
            return f"{v:,.1f}" if c.startswith("MinTRL") else f"{v:,.3g}"
        return f"{v:+.{dec}f}" if c in SIGNED else f"{v:.{dec}f}"
    return html_lib.escape(str(v))


def _table(df: pl.DataFrame, dec: int = 3) -> str:
    head = "".join(f"<th>{html_lib.escape(c)}</th>" for c in df.columns)
    body = ["<tr>" + "".join(f"<td>{_fmt(c, v, dec)}</td>" for c, v in zip(df.columns, row, strict=True)) + "</tr>"
            for row in df.iter_rows()]
    return f"<table><tr>{head}</tr>{''.join(body)}</table>"


def _sr(x: np.ndarray) -> float:
    return float(np.mean(x) / np.std(x, ddof=1))


def _week_ends(dates: np.ndarray) -> np.ndarray:
    d, _ = _weekly(dates, np.arange(dates.size, dtype=np.float64))
    return np.searchsorted(dates, d)


def main(argv: list[str] | None = None) -> int:  # noqa: PLR0915 - linear report script
    args = _args(argv)
    args.out.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    warnings.simplefilter("ignore")
    log = lambda m: print(f"[{time.perf_counter() - t0:6.1f}s] {m}", flush=True)  # noqa: E731
    path = phase4_cache(args.as_of, args.cache_dir, rebuild=args.rebuild_cache, cache_only=args.cache_only)
    sched = load_schedules(path)
    regs = load_regimes(path)
    start = dt.date(2007, 12, 1)
    ses, rets, rf = evaluation_panel(start, args.as_of)
    ohl = load_ohlcv(ASSETS, start, args.as_of, as_of=args.as_of)
    oi = rows_at(ohl.dates, ses)
    opn, cls, div, spl, vol = (ohl.field(f)[oi] for f in ("open", "close", "dividend", "split_factor", "volume"))
    overnight = overnight_returns(opn, cls, div, spl)
    sig_all, adv_all = ewma_vol(rets), dollar_adv(cls, vol)
    log(f"panel {ses[0]} → {ses[-1]} ({ses.size} sessions), OHLCV aligned; cache {path.name}")

    # ---------------------------------------------------------------- trials (Spec 10 universe)
    def label(k: tuple[str, str, str, str]) -> str:
        return f"{SHORT[k[0]]} | {k[1]} | {k[2]}"

    morder = ("ERC", "HRP", "GMV", "MV(BL eq)", "MV(BL tilt)")
    main_keys = sorted((k for k in sched if k[3] in ("none", "monthly")),
                       key=lambda k: (k[2] != "policy", k[0], morder.index(k[1])))
    keymap = {label(k): k for k in main_keys}
    common_dates = sched[("b) Σ_mix", "ERC", "long_only", "monthly")].dates
    full_dates = sched[("a) Σ window", "ERC", "long_only", "none")].dates
    strat = list(keymap)
    labels_all = strat + list(BENCH)
    scheds: dict[str, WeightSchedule] = {lab: sched[keymap[lab]].restrict(start=common_dates[0]) for lab in strat}
    for b, tgt in BENCH.items():  # five benchmarks
        scheds[b] = static_schedule(b, common_dates, ses, rets, tgt)
    res: dict[str, ReplayResult] = {lab: replay(scheds[lab], ses, rets, keep_drift=True) for lab in labels_all}
    d = res[strat[0]].dates
    assert all(np.array_equal(res[lab].dates, d) for lab in labels_all)
    rfi = rf[rows_at(ses, d)]
    dup = duplicate_clusters({lab: res[lab].returns(C) for lab in [*BENCH, *strat]}, DUP_TE_TOL)
    reps = sorted(set(dup.values()), key=labels_all.index)
    reps_p4 = [lab for lab in reps if lab not in BENCH_ONLY]
    seg = res[strat[0]].segment
    complete = seg < res[strat[0]].decision_dates.size - 1
    log(f"{len(labels_all)} series → {len(reps)} distinct trials ({len(reps_p4)} Phase 4); "
        f"{int(complete.sum())} sessions in {int(seg[complete].max()) + 1} complete periods")

    def excess(lab: str, r: np.ndarray | None = None) -> np.ndarray:
        return (res[lab].returns(C) if r is None else r) - rfi

    x_ex = np.column_stack([excess(lab) for lab in reps])
    x_tot = np.column_stack([res[lab].returns(C) for lab in reps])
    x_gross = np.column_stack([res[lab].gross - rfi for lab in reps])
    xc_ex, xc_tot, xc_gross = x_ex[complete], x_tot[complete], x_gross[complete]
    dc = d[complete]

    # ---------------------------------------------------------------- CSCV / PBO (§5–§6)
    S, K, E = args.blocks, args.test_blocks, args.embargo
    part = block_partition(seg[complete], S)
    sp = cscv_splits(S, K)
    head = pbo(xc_ex, part, n_test=K, embargo=E, splits=sp)
    ip4 = [reps.index(lab) for lab in reps_p4]
    head_p4 = pbo(xc_ex[:, ip4], part, n_test=K, embargo=E, splits=sp)
    # Full-sample family: (a) × 4 methods × 2 presets + benchmarks (Spec 10 §4.3).
    fl = [lab for lab in strat if keymap[lab][0].startswith("a)")]
    fsch = {lab: sched[keymap[lab]] for lab in fl} | {b: static_schedule(b, full_dates, ses, rets, t)
                                                         for b, t in BENCH.items()}
    fres = {lab: replay(s, ses, rets) for lab, s in fsch.items()}
    fd = fres[fl[0]].dates
    frf = rf[rows_at(ses, fd)]
    fdup = duplicate_clusters({lab: fres[lab].returns(C) for lab in [*BENCH, *fl]}, DUP_TE_TOL)
    freps = sorted(set(fdup.values()), key=[*fl, *BENCH].index)
    fseg = fres[fl[0]].segment
    fcomp = fseg < fres[fl[0]].decision_dates.size - 1
    fx = np.column_stack([fres[lab].returns(C) - frf for lab in freps])[fcomp]
    head_full = pbo(fx, block_partition(fseg[fcomp], S), n_test=K, embargo=E)
    log(f"CSCV S={S} k={K} e={E}: {head.n_splits} splits; PBO all={head.pbo:.3f} "
        f"P4={head_p4.pbo:.3f} full={head_full.pbo:.3f}")

    def pbo_row(fam: str, r: PBOResult, m: int) -> dict[str, Any]:
        return {"family": fam, "trials": m, "splits": r.n_splits, "PBO": r.pbo,
                "median logit": float(np.median(r.logits)), "slope": r.degradation[0], "R²": r.degradation[2],
                "p_oos_loss": r.p_oos_loss, "mean Spearman": float(np.nanmean(r.spearman)),
                "SR IS sel (median)": float(np.median(r.sr_train_sel)) * ANN,
                "SR OOS sel (median)": float(np.median(r.sr_test_sel)) * ANN,
                "dominance gap": r.dominance_gap}

    pbo_tab = pl.DataFrame([pbo_row("all distinct (common)", head, len(reps)),
                            pbo_row("Phase 4 only (common)", head_p4, len(reps_p4)),
                            pbo_row("full sample: (a) + benchmarks", head_full, len(freps))])
    sens_rows = []
    for s_ in CSCV_SENS_BLOCKS:  # sensitivity grid (non-temporal)
        p_ = block_partition(seg[complete], s_)
        sp_ = cscv_splits(s_, s_ // 2)
        for e_ in CSCV_SENS_EMBARGO:
            for metric, xm in (("net 10 bp", xc_ex), ("gross", xc_gross)):
                r_ = pbo(xm, p_, n_test=s_ // 2, embargo=e_, splits=sp_)
                sens_rows.append({"S": s_, "k": s_ // 2, "embargo": e_, "metric": metric, "splits": r_.n_splits,
                                  "PBO": r_.pbo, "median logit": float(np.median(r_.logits)),
                                  "slope": r_.degradation[0], "p_oos_loss": r_.p_oos_loss})
    sens_tab = pl.DataFrame(sens_rows)
    log(f"sensitivity grid done ({len(sens_rows)} runs)")
    freq_tab = pl.DataFrame({"trial": reps, "share of splits": head.selection_freq}).filter(
        pl.col("share of splits") > 0).sort("share of splits", descending=True)

    # ---------------------------------------------------------------- CPCV paths
    widx = _week_ends(dc)
    ps = cpcv_path_stats(xc_ex, xc_tot, part, sp, head.selected, widx)
    i6040, iweq = reps.index("60/40"), reps.index("w_eq (static)")
    sr_bench = {"60/40": _sr(xc_ex[:, i6040]) * ANN, "w_eq": _sr(xc_ex[:, iweq]) * ANN}
    bench_w = {"60/40": np.cumprod(1 + xc_tot[:, i6040])[widx], "w_eq": np.cumprod(1 + xc_tot[:, iweq])[widx]}
    path_tab = pl.DataFrame([{
        "paths": ps.n_paths, "SR median": float(np.median(ps.sharpe)), "SR 5%": float(np.quantile(ps.sharpe, .05)),
        "SR 95%": float(np.quantile(ps.sharpe, .95)), "CAGR median": float(np.median(ps.cagr)),
        "MDD median": float(np.median(ps.mdd)), "MDD 95%": float(np.quantile(ps.mdd, .95)),
        "share paths SR < 60/40": float(np.mean(ps.sharpe < sr_bench["60/40"])),
        "share paths SR < w_eq": float(np.mean(ps.sharpe < sr_bench["w_eq"])),
        "SR 60/40": sr_bench["60/40"], "SR w_eq": sr_bench["w_eq"]}])
    log(f"CPCV paths: {ps.n_paths} (= C({S - 1},{K - 1}) = {n_paths(S, K)})")

    # ---------------------------------------------------------------- DSR / MinTRL (§9)
    trial_sr = [_sr(x_ex[:, j]) for j in range(len(reps))]
    n_opts = {"N=29": float(len(reps)), "N̂": effective_trials(x_ex, "bailey_ldp"),
              "N=35": float(len(labels_all)), "N_PR": effective_trials(x_ex, "participation"),
              "N_clust": effective_trials(x_ex, "clusters")}
    sr0 = expected_max_sr(trial_sr)
    sr6040_d = trial_sr[i6040]
    dsr_rows = []
    for j, lab in enumerate(reps):  # distinct trials
        x = x_ex[:, j]
        row = {"trial": lab, "SR": trial_sr[j] * ANN, "PSR(0)": psr(x)}
        for k_, n_ in n_opts.items():
            row[f"DSR {k_}"] = dsr(x, trial_sr, n_)
        row["MinTRL y (SR*=0)"] = min_trl(x, 0.0, MINTRL_ALPHA) / TRADING_DAYS
        row["MinTRL y (SR*=SR0*)"] = min_trl(x, sr0, MINTRL_ALPHA) / TRADING_DAYS
        row["MinTRL y (vs 60/40)"] = min_trl(x, sr6040_d, MINTRL_ALPHA) / TRADING_DAYS if lab != "60/40" else np.nan
        dsr_rows.append(row)
    dsr_tab = pl.DataFrame(dsr_rows).sort("SR", descending=True)
    years = x_ex.shape[0] / TRADING_DAYS
    log(f"DSR: N options {', '.join(f'{k}={v:.2f}' for k, v in n_opts.items())}; SR0* = {sr0 * ANN:.3f} ann.")

    # ---------------------------------------------------------------- walk-forward selection (§7)
    def wfs_run(lookback: int, xm: np.ndarray, lab: str) -> tuple[Any, ReplayResult]:
        w = walk_forward_selection(reps, [scheds[r] for r in reps], xm, d, lookback=lookback, label=lab)
        return w, replay(w.schedule, ses, rets, keep_drift=True)

    wfs, wres = wfs_run(WFS_LOOKBACK, x_ex, "WFS 36m")
    t36 = wfs.schedule.dates[0]
    sub: dict[str, ReplayResult] = {"WFS 36m": wres}
    for lab in reps:  # the 29 trials restricted to the t_36 subsample (B3)
        sub[lab] = replay(scheds[lab].restrict(start=t36), ses, rets)
    sd = wres.dates
    assert all(np.array_equal(r.dates, sd) for r in sub.values())
    srf = rf[rows_at(ses, sd)]
    shy = rets[rows_at(ses, sd), ASSETS.index("SHY")]
    sub_ex = {lab: r.returns(C) - srf for lab, r in sub.items()}
    srs30 = [_sr(sub_ex[lab]) for lab in [*reps, "WFS 36m"]]
    wfs_rows = []
    for lab in ["WFS 36m", "60/40", "w_eq (static)", "EW", *[r for r in reps if r not in ("60/40", "w_eq (static)", "EW")]]:
        r = sub[lab]
        s_ = performance_summary(r.returns(C), srf, shy, r.segment, r.complete, r.turnover_realized)
        wfs_rows.append({"strategy": lab, "Sharpe net": s_["sharpe"], "CAGR net": s_["cagr"], "vol": s_["vol"],
                         "MDD": s_["mdd"], "turnover_m": s_["turnover_m"], "PSR(0)": psr(sub_ex[lab])})
    wfs_tab = pl.DataFrame(wfs_rows)
    rank = int((np.array(srs30[:-1]) > srs30[-1]).sum()) + 1
    wfs_tests = []
    for b in ("60/40", "w_eq (static)"):
        t = sharpe_diff_test(sub_ex["WFS 36m"], sub_ex[b], reps=args.reps)
        wfs_tests.append({"vs": b, "ΔSR": t.delta_sr, "ci_low": t.ci_low, "ci_high": t.ci_high,
                          "p_value": t.p_value, "block": t.block})
    wfs_dsr = dsr(sub_ex["WFS 36m"], srs30)
    choice_lab = [reps[j] for j in wfs.chosen]
    switches = int((np.diff(wfs.chosen) != 0).sum())
    wfs_sens = []
    for lb in WFS_SENS_LOOKBACK:  # three lookbacks × two ranking metrics
        for metric, xm in (("net 10 bp", x_ex), ("gross", x_gross)):
            w_, r_ = wfs_run(lb, xm, f"WFS {lb // 21}m {metric}")
            wfs_sens.append({"lookback (m)": lb // 21, "metric": metric, "first decision": str(w_.schedule.dates[0]),
                             "Sharpe net": sharpe(r_.returns(C), rf[rows_at(ses, r_.dates)]),
                             "switches": int((np.diff(w_.chosen) != 0).sum())})
    wfs_sens_tab = pl.DataFrame(wfs_sens)
    log(f"WFS: first decision {t36}, SR {srs30[-1] * ANN:.3f}, rank {rank}/30, DSR(N=30) {wfs_dsr:.3f}, "
        f"{switches} switches")

    # ---------------------------------------------------------------- frictions (§8)
    kd = rows_at(ses, res[strat[0]].decision_dates)
    sig_k, adv_k = sig_all[kd], adv_all[kd]
    reg_k = regime_labels(res[strat[0]].decision_dates, regs["monthly"][0], regs["monthly"][1])
    dws = {lab: trades(res[lab], scheds[lab]) for lab in labels_all}

    def net(lab: str, m: CostModel, r: ReplayResult | None = None, dw: np.ndarray | None = None) -> np.ndarray:
        rr = res[lab] if r is None else r
        cost = fill_costs(dws[lab] if dw is None else dw, m, ASSETS, sigma=sig_k, adv=adv_k, regime=reg_k)
        return apply_fill_costs(rr, cost)

    def srn(r: np.ndarray) -> float:
        return sharpe(r, rfi)

    unit = {lab: fill_costs(dws[lab], CostModel(linear_bps=1.0), ASSETS)[:, 0] for lab in labels_all}

    def sr_lin(lab: str, c: float) -> float:
        return srn(apply_fill_costs(res[lab], c * unit[lab]))

    m_l = CostModel(linear_bps=C)
    m_lv = CostModel(linear_bps=C, kappa=SLIP_KAPPA)
    m_lvi = CostModel(linear_bps=C, kappa=SLIP_KAPPA, impact_y=IMPACT_Y, aum=AUM_HEADLINE)
    ero_rows, grid_rows, kap_rows, tier_rows, reg_rows, cap_rows, be_rows = [], [], [], [], [], [], []

    def base_of(lab: str) -> str | None:
        if lab not in keymap:
            return None
        v, mth, p, _ = keymap[lab]
        if v.startswith("a)"):
            return None
        return f"{SHORT['a) Σ window']} | {mth if v.startswith(('b)', 'c)')) else 'MV(BL eq)'} | {p}"

    sr6040_cap = {a: srn(net("60/40", CostModel(linear_bps=C, kappa=SLIP_KAPPA, impact_y=IMPACT_Y, aum=a)))
                  for a in AUM_GRID}
    for lab in reps:  # distinct trials (non-temporal)
        g, rl, rlv, rlvi = res[lab].gross, net(lab, m_l), net(lab, m_lv), net(lab, m_lvi)
        s_g, s_l, s_lv, s_lvi = srn(g), srn(rl), srn(rlv), srn(rlvi)
        drag = lambda a, b: float(np.mean(a - b) * TRADING_DAYS * 1e4)  # noqa: E731 - bp/year
        ero_rows.append({"strategy": lab, "SR gross": s_g, "SR +L": s_l, "SR +L+V": s_lv, "SR +L+V+I": s_lvi,
                         "ΔSR L": s_l - s_g, "ΔSR V": s_lv - s_l, "ΔSR I": s_lvi - s_lv,
                         "drag L bp/y": drag(g, rl), "drag V bp/y": drag(rl, rlv), "drag I bp/y": drag(rlv, rlvi),
                         "turnover_m": float(np.nanmean(res[lab].turnover_realized[1:]))})
        row = {"strategy": lab}
        for c in COST_GRID_BPS_S11:
            row[f"SR {c:g} bp"] = sr_lin(lab, c)
        row["CAGR 10 bp"] = cagr(apply_fill_costs(res[lab], C * unit[lab]))
        grid_rows.append(row)
        row = {"strategy": lab}
        for kap in SLIP_KAPPA_GRID:
            row[f"SR κ={kap:g}"] = srn(net(lab, CostModel(linear_bps=C, kappa=kap)))
        kap_rows.append(row)
        s_t = srn(net(lab, CostModel(linear_bps=dict(TIER_COSTS_BPS))))
        tier_rows.append({"strategy": lab, "SR uniform 10 bp": s_l, "SR tiers": s_t, "ΔSR tier − uniform": s_t - s_l,
                          "avg tier bp (traded)": float((np.abs(dws[lab][1:]) @ np.array(
                              [TIER_COSTS_BPS[a] for a in ASSETS])).sum() / max(np.abs(dws[lab][1:]).sum(), 1e-12))})
        row = {"strategy": lab, "SR m=1": s_l}
        for mlt in REGIME_MULT_GRID:
            row[f"SR m={mlt}"] = srn(net(lab, CostModel(linear_bps=C, regime_mult=mlt)))
        reg_rows.append(row)
        row = {"strategy": lab}
        cap = {}
        for a in AUM_GRID:
            cap[a] = srn(net(lab, CostModel(linear_bps=C, kappa=SLIP_KAPPA, impact_y=IMPACT_Y, aum=a)))
            row[f"SR A={a:.0e}"] = cap[a]

        def cap_gap(la: float, lab_: str = lab, ref: float | None = None) -> float:
            m_ = CostModel(linear_bps=C, kappa=SLIP_KAPPA, impact_y=IMPACT_Y, aum=10.0**la)
            v = srn(net(lab_, m_))
            return v - (srn(net("60/40", m_)) if ref is None else ref)

        row["A* vs 60/40 (USD)"] = (10.0 ** break_even(cap_gap, 6.0, 12.0)) if lab != "60/40" else np.nan
        row["A0 SR=0 (USD)"] = 10.0 ** break_even(lambda la: cap_gap(la, ref=0.0), 6.0, 12.0)
        cap_rows.append(row)
        b = base_of(lab)
        dup_b = b is not None and dup[lab] == dup[b]

        def lin_gap(c: float, ref: str, lab_: str = lab) -> float:
            return sr_lin(lab_, c) - sr_lin(ref, c)

        be_rows.append({
            "strategy": lab, "baseline": b or "",
            "c* vs baseline (bp)": float("nan") if (b is None or dup_b) else break_even(lambda c: lin_gap(c, b)),
            "c* vs 60/40 (bp)": float("nan") if lab == "60/40" else break_even(lambda c: lin_gap(c, "60/40")),
            "c* vs EW (bp)": float("nan") if lab == "EW" else break_even(lambda c: lin_gap(c, "EW")),
            "c0 SR=0 (bp)": break_even(lambda c: sr_lin(lab, c)),
            "κ* vs 60/40 (c=10)": float("nan") if lab == "60/40" else break_even(
                lambda kap: srn(net(lab, CostModel(linear_bps=C, kappa=kap)))
                - srn(net("60/40", CostModel(linear_bps=C, kappa=kap))), 0.0, 2.0)})
    ero_tab = pl.DataFrame(ero_rows)
    log("frictions: erosion, grids, tiers, regimes, capacity, break-even done")

    # Execution sensitivity: fill_t1 / close_t / open_t1 (§8.6).
    fill_rows = rows_at(ses, common_dates) + 1
    grid = split_fill_days(ses, rets, overnight, fill_rows[fill_rows < ses.size])
    ex_rows = []
    for lab in reps:  # distinct trials
        rc = replay(scheds[lab], ses, rets, execution="close_t", keep_drift=True)
        osch = open_schedule(scheds[lab], ses, grid)
        ro = replay(osch, grid.dates, grid.returns, execution="close_t", keep_drift=True)
        dwo, dwc = trades(ro, osch), trades(rc, scheds[lab])
        row = {"strategy": lab}
        for name, m_ in (("L", m_l), ("L+V", m_lv)):
            f1 = srn(net(lab, m_))
            ct = net(lab, m_, rc, dwc)
            c_sr = sharpe(ct, rf[rows_at(ses, rc.dates)])
            od, orr = compound_to_sessions(grid, ro.dates, net(lab, m_, ro, dwo), ses)
            o_sr = sharpe(orr, rf[rows_at(ses, od)])
            row |= {f"SR fill_t1 ({name})": f1, f"SR close_t ({name})": c_sr, f"SR open_t1 ({name})": o_sr}
        row["lag cost (ΔSR)"] = row["SR close_t (L)"] - row["SR fill_t1 (L)"]
        row["ΔSR open vs fill"] = row["SR open_t1 (L)"] - row["SR fill_t1 (L)"]
        ex_rows.append(row)
    ex_tab = pl.DataFrame(ex_rows)
    log("execution sensitivity done")

    # ---------------------------------------------------------------- figures
    figs = {
        "logit": logit_figure(head.logits, head.pbo, f"CSCV logits — {len(reps)} distinct trials, S={S}, k={K}, e={E}"),
        "degr": degradation_figure(head.sr_train_sel * ANN, head.sr_test_sel * ANN, head.degradation[0],
                                   head.degradation[1] * ANN, "IS → OOS degradation of the in-sample winner"),
        "rank": rank_selection_figure(head.spearman, reps, head.selection_freq),
        "paths": path_figure(dc[widx], ps.wealth_q, ps.quantiles, bench_w, ps.sharpe, sr_bench),
        "wfs": wfs_figure(sd, {lab: np.cumprod(1 + sub[lab].returns(C)) for lab in
                               ("WFS 36m", "60/40", "w_eq (static)", "EW")}, wfs.schedule.dates, choice_lab),
        "ero": erosion_figure([r["strategy"] for r in ero_rows],
                              {"L (10 bp)": -ero_tab["ΔSR L"].to_numpy(), "V (κ=0.05)": -ero_tab["ΔSR V"].to_numpy(),
                               f"I (A={AUM_HEADLINE:.0e})": -ero_tab["ΔSR I"].to_numpy()}),
        "cap": capacity_figure(np.array(AUM_GRID), {r["strategy"]: np.array([r[f"SR A={a:.0e}"] for a in AUM_GRID])
                                                    for r in cap_rows},
                               ["60/40", "w_eq (static)", "(a) Σ window | ERC | policy", "(b) Σ_mix | ERC | policy",
                                "(e) BL tilt | MV(BL tilt) | policy", "(a) Σ window | HRP | long_only"]),
    }
    _, all_te = split_sharpes(xc_ex, part, sp, E)  # OOS Sharpe of every trial in every split
    figs["dom"] = dominance_figure(head.sr_test_sel * ANN, all_te.ravel() * ANN)

    def fig_html(f: Any) -> str:
        return pio.to_html(f, full_html=False, include_plotlyjs=False)

    # ---------------------------------------------------------------- CSVs
    pl.DataFrame({"split": np.arange(head.n_splits), "selected": [reps[j] for j in head.selected],
                  "sr_is_ann": head.sr_train_sel * ANN, "sr_oos_ann": head.sr_test_sel * ANN,
                  "logit": head.logits}).write_csv(args.out / "robustness_cscv.csv")
    pl.DataFrame({"path": np.arange(ps.n_paths), "sharpe": ps.sharpe, "cagr": ps.cagr, "mdd": ps.mdd}).write_csv(
        args.out / "robustness_paths.csv")
    dsr_tab.write_csv(args.out / "robustness_dsr.csv")
    costs_long = pl.concat([
        ero_tab.unpivot(index="strategy").with_columns(pl.lit("erosion").alias("table")),
        pl.DataFrame(grid_rows).unpivot(index="strategy").with_columns(pl.lit("cost grid").alias("table")),
        pl.DataFrame(kap_rows).unpivot(index="strategy").with_columns(pl.lit("kappa").alias("table")),
        pl.DataFrame(cap_rows).unpivot(index="strategy").with_columns(pl.lit("capacity").alias("table")),
        pl.DataFrame(be_rows).drop("baseline").unpivot(index="strategy").with_columns(pl.lit("break-even").alias("table")),
        ex_tab.unpivot(index="strategy").with_columns(pl.lit("execution").alias("table")),
    ], how="vertical_relaxed")
    costs_long.write_csv(args.out / "robustness_costs.csv")
    per = wres.segment
    pl.DataFrame({"date": wres.dates.astype(str), "wfs_net_10": wres.returns(C),
                  "selected": [choice_lab[k] for k in per]}).write_csv(args.out / "robustness_wfs_daily.csv")

    # ---------------------------------------------------------------- HTML
    best_dsr = dsr_tab.filter(~pl.col("trial").is_in(list(BENCH_ONLY)))
    top = best_dsr.row(0, named=True)
    summary = [
        f"<li><b>PBO</b> (selecting the best net-Sharpe trial among {len(reps)} distinct, CSCV S={S}, k={K}, "
        f"embargo {E} sessions): <b>{head.pbo:.1%}</b>; Phase 4 only ({len(reps_p4)}): {head_p4.pbo:.1%}; "
        f"full sample ((a) + benchmarks, {len(freps)}): {head_full.pbo:.1%}. Median logit {np.median(head.logits):+.2f}.</li>",
        f"<li><b>Degradation</b>: OOS Sharpe of the IS winner = {head.degradation[1] * ANN:+.2f} "
        f"{head.degradation[0]:+.2f} × IS Sharpe (R² {head.degradation[2]:.2f}); P[OOS Sharpe &lt; 0] = "
        f"{head.p_oos_loss:.1%}; mean IS/OOS rank correlation {np.nanmean(head.spearman):+.2f}. A slope near −1 "
        f"partly reflects complementary partitions: when one winner dominates IS, its IS and OOS halves sum to "
        f"its full-sample Sharpe, so a high IS Sharpe mechanically implies a low OOS one.</li>",
        f"<li><b>CPCV</b>: {ps.n_paths} paths of the selection rule; median path Sharpe {np.median(ps.sharpe):.2f} "
        f"(5–95 %: {np.quantile(ps.sharpe, .05):.2f}–{np.quantile(ps.sharpe, .95):.2f}) vs 60/40 "
        f"{sr_bench['60/40']:.2f} and w_eq {sr_bench['w_eq']:.2f}.</li>",
        f"<li><b>DSR</b> (N = {len(reps)}, identical to Spec 10): best Phase 4 trial {html_lib.escape(top['trial'])} "
        f"SR {top['SR']:.2f}, DSR {top['DSR N=29']:.1%} (N̂ = {n_opts['N̂']:.1f}: {top['DSR N̂']:.1%}). "
        f"MinTRL vs 60/40 is “never” for every Phase 4 trial whose Sharpe is below 60/40's.</li>",
        f"<li><b>Walk-forward selection</b> (36 m, from {t36}): SR {srs30[-1] * ANN:.2f}, rank {rank}/30 on the "
        f"t₃₆ subsample, DSR (N = 30) {wfs_dsr:.1%}, {switches} switches.</li>",
    ]
    caveats = [
        "PBO measures the overfitting of choosing among these trials, not of the research process that produced "
        "them: Phases 2–4 explored more configurations than the 35 kept.",
        "Trials are highly correlated (ρ̄ ≈ {:.2f}); near-duplicates make PBO less informative, hence the two "
        "families.".format((n_opts["N=29"] - n_opts["N̂"]) / (n_opts["N=29"] - 1)),
        "Blocks of about one year; the 2008 crisis is outside the common sample (it is in the full-sample family).",
        "Frictions are modelled, not measured: no quote data; tier costs and κ are assumptions; ETF impact (I) is "
        "an upper bound (creation/redemption liquidity), constant capital base.",
        "CPCV paths switch trials at block boundaries without cost (diagnostic); WFS pays its switching turnover.",
    ]
    body = [
        f"<h1>Phase 5 — Robustness: overfitting and trading frictions (Spec 11)</h1>",
        f"<p>As of {args.as_of}. Common sample {d[0]} → {d[-1]} ({d.size} sessions, {years:.1f} years); CSCV on the "
        f"{int(complete.sum())} sessions of complete holding periods. Net figures at {C:g} bp per side unless stated; "
        f"Sharpe ratios annualized, excess over DTB3.</p>",
        "<h2>Summary</h2><ul>" + "".join(summary) + "</ul>",
        "<h2>Probability of backtest overfitting (CSCV)</h2>", _table(pbo_tab),
        fig_html(figs["logit"]), fig_html(figs["degr"]), fig_html(figs["rank"]), fig_html(figs["dom"]),
        "<h3>In-sample winners</h3>", _table(freq_tab),
        "<h3>Sensitivity (S, embargo, ranking metric)</h3>", _table(sens_tab),
        "<h2>CPCV paths of the selection rule</h2>", _table(path_tab, 2), fig_html(figs["paths"]),
        "<h2>Walk-forward selection (re-optimizing, PIT)</h2>",
        f"<p>At each month-end from {t36} the trial with the best trailing 36-month net Sharpe is held for the next "
        f"month; switching pays turnover. All rows below are replayed from {t36}.</p>",
        _table(wfs_tab.head(8)), "<h3>Ledoit–Wolf ΔSharpe (net)</h3>", _table(pl.DataFrame(wfs_tests)),
        f"<p>DSR of WFS with N = 30 (29 distinct + WFS, t₃₆ subsample): <b>{wfs_dsr:.1%}</b>.</p>",
        fig_html(figs["wfs"]), "<h3>Lookback and ranking-metric sensitivity</h3>", _table(wfs_sens_tab),
        "<h2>Deflated Sharpe ratio and minimum track record length</h2>",
        "<p>Main column DSR N=29 is identical to Spec 10. N̂ = ρ̄ + (1−ρ̄)M (Bailey &amp; López de Prado 2014); "
        "N_PR participation ratio and N_clust clusters are diagnostics. MinTRL in years at α = 5 %.</p>",
        _table(pl.DataFrame([{k: v for k, v in n_opts.items()}])), _table(dsr_tab),
        "<h2>Trading frictions</h2>", "<h3>Erosion (headline: L 10 bp, V κ = 0.05, I Y = 0.5 at A = 1 bn USD)</h3>",
        _table(ero_tab), fig_html(figs["ero"]),
        "<h3>Uniform linear cost grid (bp per side)</h3>", _table(pl.DataFrame(grid_rows)),
        "<h3>Break-even costs (uniform linear; κ with c = 10 bp)</h3>",
        "<p>c* solves SR_net(strategy, c) = SR_net(reference, c) on [0, 500] bp. “—”: already behind at zero "
        "cost (or the baseline is a duplicate); “∞”: still ahead at 500 bp (lower turnover than the reference). "
        "A* / A0 in the capacity table are solved the same way on AUM in [1e6, 1e12] USD.</p>",
        _table(pl.DataFrame(be_rows), 1),
        "<h3>Volatility slippage κ (with L 10 bp)</h3>", _table(pl.DataFrame(kap_rows)),
        "<h3>Per-asset tiers (2/4/8 bp) vs uniform 10 bp</h3>", _table(pl.DataFrame(tier_rows)),
        "<h3>Regime multiplier on L (calm, neutral, stress)</h3>", _table(pl.DataFrame(reg_rows)),
        "<h3>Capacity (L + V + I)</h3>", _table(pl.DataFrame(cap_rows)), fig_html(figs["cap"]),
        "<h3>Execution: fill at close t+1 (default), close t, open t+1</h3>", _table(ex_tab),
        "<h2>Caveats</h2><ol>" + "".join(f"<li>{html_lib.escape(c)}</li>" for c in caveats) + "</ol>",
    ]
    plotly_js = pio.to_html(figs["logit"], full_html=True, include_plotlyjs=True).split("<body>")[0]
    js = plotly_js[plotly_js.find("<script"):plotly_js.rfind("</script>") + 9] if "<script" in plotly_js else ""
    page = (f"<!DOCTYPE html><html><head><meta charset='utf-8'><title>Phase 5 robustness</title>"
            f"<style>{CSS}</style>{js}</head><body>{''.join(body)}</body></html>")
    (args.out / "robustness_phase5.html").write_text(page, encoding="utf-8")
    log(f"wrote {args.out / 'robustness_phase5.html'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
