"""Phase 4 stress report: historical episodes, hypothetical shocks, reverse stress, GJR-GARCH,
regime-switching Monte Carlo (FHS / Gaussian / t copula), multi-horizon VaR/ES and their PIT
backtest (Spec 09 §13).

Usage
-----
    uv run python scripts/run_stress_phase4.py --as-of 2026-12-09 --out reports/ --cache-only

Reuses the Phase 5 cache (PIT weights, PIT regime history) and the local DuckDB. The monthly
backtest is cached under ``reports/cache/phase4_stress/``; ``--cache-only`` requires both caches.
Writes ``stress_phase4.html`` and CSVs.
"""

from __future__ import annotations

import argparse
import datetime as dt
import html as html_lib
import time
import warnings
from pathlib import Path
from typing import Any

import numpy as np
import plotly.io as pio
import polars as pl
from run_performance_phase5 import CSS

from quant_os.api.backtest import DEFAULT_CACHE_DIR, phase4_cache
from quant_os.api.stress import (
    HEADLINE,
    STRESS_CACHE_DIR,
    backtest_cache,
    backtest_summary,
    regime_mc_scenarios,
    simulate_all,
    stress_cache_path,
    stress_inputs,
    write_dashboard_cache,
)
from quant_os.core.constants import (
    HIST_VAR_WINDOW,
    MC_ALPHAS,
    MC_HORIZONS,
    MC_PATHS,
    REVERSE_LOSSES,
    STRESSED_WINDOW,
    TRADING_DAYS,
)
from quant_os.risk.tail import gaussian_var_es, historical_var_es
from quant_os.simulation.episodes import STRESS_EPISODES, resolve_episode
from quant_os.simulation.garch import PI_MAX
from quant_os.simulation.horizon_risk import horizon_risk, overlapping_horizon_losses, stressed_window
from quant_os.simulation.regime_mc import effective_persistence
from quant_os.simulation.shocks import SHOCKS, apply_shock, reverse_stress
from quant_os.simulation.stress import stress_replay
from quant_os.viz.stress import (
    contribution_bars,
    episode_heatmap,
    episode_paths,
    exceedance_figure,
    fan_chart,
    persistence_figure,
    regime_mix_figure,
    shock_heatmap,
    term_structure,
)

REGIME_NAMES = ("calm", "intermediate", "stress")
PCT = {"cum_return", "max_drawdown", "worst_day", "worst_5d", "realized_vol", "coverage", "cm_cum_return",
       "cm_max_drawdown", "pnl", "pnl_lo", "pnl_hi", "loss", "realized_loss", "var", "es", "es_se", "rate",
       "ref_drawdown", "vol_next", "vol_long_run", "mu_ann", "ex_ante_vol", "stress_vol", "rel_60_40", "rel_SPY",
       "ES99 21d", "VaR95 21d", "ES99 1d", "worst episode return", "weight", "historical", "regime_mc"}


def _args(argv: list[str] | None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--as-of", type=dt.date.fromisoformat, default=dt.date(2026, 12, 9))
    p.add_argument("--out", type=Path, default=Path("reports"))
    p.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE_DIR)
    p.add_argument("--stress-cache-dir", type=Path, default=STRESS_CACHE_DIR)
    p.add_argument("--cache-only", action="store_true")
    p.add_argument("--rebuild-cache", action="store_true", help="rebuild the Spec 09 backtest cache")
    p.add_argument("--paths", type=int, default=MC_PATHS)
    p.add_argument("--no-backtest", action="store_true")
    p.add_argument("--dashboard-cache", action=argparse.BooleanOptionalAction, default=True,
                   help="write sigmas_t.npz and paths_fhs.npz for the Spec 12 dashboard (default on)")
    return p.parse_args(argv)


def _fmt(c: str, v: Any) -> str:
    if v is None:
        return ""
    if isinstance(v, (bool, np.bool_)):
        return "yes" if v else ""
    if isinstance(v, (float, np.floating)):
        v = float(v)
        if not np.isfinite(v):
            return "—"
        if c in PCT or c.startswith(("ES", "VaR", "Σ_", "21·Σ")):
            return f"{v:.2%}"
        if c.endswith("_p") or c.startswith("p_") or c.endswith("power_2x"):
            return f"{v:.3f}"
        return f"{v:.4g}"
    return html_lib.escape(str(v))


def _table(df: pl.DataFrame) -> str:
    head = "".join(f"<th>{html_lib.escape(c)}</th>" for c in df.columns)
    body = ["<tr>" + "".join(f"<td>{_fmt(c, v)}</td>" for c, v in zip(df.columns, row, strict=True)) + "</tr>"
            for row in df.iter_rows()]
    return f"<table><tr>{head}</tr>{''.join(body)}</table>"


def main(argv: list[str] | None = None) -> int:  # noqa: PLR0915 - linear report script
    args = _args(argv)
    args.out.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    warnings.simplefilter("ignore")
    log = lambda m: print(f"[{time.perf_counter() - t0:6.1f}s] {m}", flush=True)  # noqa: E731
    phase4_cache(args.as_of, args.cache_dir, cache_only=args.cache_only, log=log)
    inp = stress_inputs(args.as_of, cache_dir=args.cache_dir)
    assets = inp.assets
    n = len(assets)
    ports, head = inp.portfolios, inp.headline
    allp = {**head, **{k: v for k, v in ports.items() if k not in ("60/40", "EW", "w_eq")}}
    log(f"inputs at t = {inp.t}: {len(ports)} distinct portfolios, pools {inp.pools.counts().tolist()}")
    s, r = inp.sessions, inp.simple
    figs: dict[str, Any] = {}

    def fig_html(f: Any) -> str:
        return pio.to_html(f, full_html=False, include_plotlyjs=False)

    # ------------------------------------------------------------------ episodes (§4)
    res_eps = [resolve_episode(e, s, r[:, assets.index(e.reference)]) for e in STRESS_EPISODES]
    ep_rows, ep_tab = [], []
    sig_t = inp.sigma_t
    sig_s = np.asarray(inp.moments.cov[-1])
    for ep in res_eps:  # 8 episodes (non-temporal)
        ep_tab.append({"episode": ep.key, "reference": ep.reference, "peak": ep.peak, "trough": ep.trough,
                       "sessions": ep.n_sessions, "ref_drawdown": ep.reference_drawdown, "story": ep.story})
        base = {k: stress_replay(allp[k], assets, ep, s, r).cum_return for k in ("60/40",)}
        spy = stress_replay(np.eye(n)[assets.index("SPY")], assets, ep, s, r).cum_return
        for name, w in allp.items():  # ≤ 40 portfolios (non-temporal)
            x = stress_replay(w, assets, ep, s, r, label=name)
            ep_rows.append({"episode": ep.key, "portfolio": name, "headline": name in head,
                            "cum_return": x.cum_return, "max_drawdown": x.max_drawdown, "worst_day": x.worst_day,
                            "worst_5d": x.worst_5d, "days_to_trough": x.days_to_trough,
                            "realized_vol": x.realized_vol, "ex_ante_vol": float(np.sqrt(w @ sig_t @ w * TRADING_DAYS)),
                            "stress_vol": float(np.sqrt(w @ sig_s @ w * TRADING_DAYS)),
                            "rel_60_40": x.cum_return - base["60/40"], "rel_SPY": x.cum_return - spy,
                            "cm_cum_return": x.cm_cum_return, "cm_max_drawdown": x.cm_max_drawdown,
                            "coverage": x.coverage, "uncovered": ",".join(x.uncovered),
                            **{f"c_{a}": float(c) for a, c in zip(assets, x.contributions, strict=True)}})
    eps = pl.DataFrame(ep_rows)
    eps.write_csv(args.out / "stress_episodes.csv")
    keys = [e.key for e in res_eps]
    hm = np.array([[eps.filter((pl.col("episode") == k) & (pl.col("portfolio") == p))["cum_return"][0]
                    for k in keys] for p in head])
    figs["ep_heat"] = episode_heatmap(hm, list(head), keys, "Buy-and-hold return of today's weights through each "
                                      "episode (peak → trough)")
    for k in ("gfc", "rates_2022"):
        ep = res_eps[keys.index(k)]
        figs[f"ep_path_{k}"] = episode_paths({p: stress_replay(w, assets, ep, s, r).path for p, w in head.items()},
                                             f"{k}: {ep.peak} → {ep.trough}")
    ep22 = res_eps[keys.index("rates_2022")]
    figs["ep_contrib"] = contribution_bars({p: stress_replay(w, assets, ep22, s, r).contributions
                                            for p, w in head.items()}, assets,
                                           "rates_2022: asset contributions (sum = episode return)")
    log("episodes done")

    # ------------------------------------------------------------------ shocks and reverse stress (§5)
    covs = {"Σ_stress": sig_s, "Σ_t": sig_t, "Σ_calm": np.asarray(inp.moments.cov[0]),
            "Σ_mix": np.asarray(inp.moments.cov_mix)}
    sh_rows, mv_rows = [], []
    for sh in SHOCKS:  # 8 shocks (non-temporal)
        for cs, c in covs.items():  # 4 covariance sources
            for name, w in allp.items():
                x = apply_shock(w, assets, sh, c, cov_source=cs, label=name)
                sh_rows.append({"shock": sh.key, "cov": cs, "portfolio": name, "headline": name in head, "pnl": x.pnl,
                                "pnl_lo": x.pnl_band[0], "pnl_hi": x.pnl_band[1], "cond_ff": x.cond_ff})
            mv_rows.append({"shock": sh.key, "cov": cs, **{a: float(v) for a, v in zip(
                assets, apply_shock(head["w_eq"], assets, sh, c).asset_returns, strict=True)}})
    shocks = pl.DataFrame(sh_rows)
    shocks.write_csv(args.out / "stress_shocks.csv")
    sk = [x.key for x in SHOCKS]
    shm = np.array([[shocks.filter((pl.col("shock") == k) & (pl.col("portfolio") == p)
                                   & (pl.col("cov") == "Σ_stress"))["pnl"][0] for k in sk] for p in head])
    figs["sh_heat"] = shock_heatmap(shm, list(head), sk, "Shock P&L (21 sessions), propagated with Σ_stress")
    shock_cmp = (shocks.filter(pl.col("portfolio").is_in(["60/40", "w_eq", "(d) Σ_mix+VT MV(BL eq) policy"]))
                 .pivot(on="cov", index=["shock", "portfolio"], values="pnl"))
    moves = pl.DataFrame(mv_rows).filter(pl.col("cov") == "Σ_stress").drop("cov")
    rv_rows, rv_moves = [], []
    for name, w in allp.items():  # portfolios × thresholds × covariances (non-temporal)
        for lstar in REVERSE_LOSSES:
            for cs in ("Σ_stress", "Σ_t", "Σ_calm"):
                x = reverse_stress(w, covs[cs], lstar, cov_source=cs, label=name)
                rv_rows.append({"portfolio": name, "headline": name in head, "loss": lstar, "cov": cs,
                                "distance": x.distance, "p_chi2_1": x.p_chi2_1, "p_chi2_n": x.p_chi2_n,
                                "realized_loss": x.realized_loss})
                if name in ("60/40", "w_eq") and cs == "Σ_stress":
                    rv_moves.append({"portfolio": name, "loss": lstar, **{a: float(v) for a, v in zip(
                        assets, x.asset_returns, strict=True)}})
    rev = pl.DataFrame(rv_rows)
    rev.write_csv(args.out / "stress_reverse.csv")
    log("shocks and reverse stress done")

    # ------------------------------------------------------------------ GARCH (§7)
    pe_raw, pe = effective_persistence(inp.garch, inp.pools)
    g_rows = [{"asset": g.asset, "kind": g.kind, "mu_ann": g.mu * TRADING_DAYS, "omega": g.omega, "alpha": g.alpha,
               "gamma": g.gamma, "beta": g.beta, "nu": g.nu, "persistence": g.persistence, "at_bound": g.at_bound,
               "half_life": g.half_life, "vol_next": float(np.sqrt(inp.sigma2_next[i] * TRADING_DAYS)),
               "vol_long_run": float(np.sqrt(g.long_run_variance * TRADING_DAYS)),
               **{f"π_eff raw {REGIME_NAMES[k]}": float(pe_raw[k, i]) for k in range(pe.shape[0])},
               "π_sim": float(pe[:, i].max())}
              for i, g in enumerate(inp.garch)]
    garch_df = pl.DataFrame(g_rows)
    garch_df.write_csv(args.out / "garch_params.csv")
    from quant_os.risk.copulas import CopulaSpec, fit_copula
    from quant_os.risk.covariance import EstimationWindow
    from quant_os.risk.dependence import pseudo_observations
    from scipy import stats

    raw = inp.logret[: inp.t_idx + 1]
    raw = raw[np.isfinite(raw).all(axis=1)]
    td_rows = []
    for lab, x in (("raw log returns", raw), ("GARCH z", inp.pools.z)):  # raw vs filtered (Spec 05 Q9)
        win = EstimationWindow(values=np.ascontiguousarray(x), dates=np.arange(x.shape[0]).astype("datetime64[D]"),
                               assets=assets, universe=assets, excluded={}, end=inp.t, length=x.shape[0], kind="log")
        f = fit_copula(pseudo_observations(win), CopulaSpec())
        row: dict[str, Any] = {"input": lab, "t copula ν": f.nu}
        for a1, a2 in (("SPY", "EFA"), ("SPY", "HYG"), ("SPY", "EEM"), ("IEF", "TLT")):  # four pairs
            rho = f.corr[assets.index(a1), assets.index(a2)]
            row[f"λ {a1}-{a2}"] = float(2 * stats.t.cdf(-np.sqrt((f.nu + 1) * (1 - rho) / (1 + rho)), f.nu + 1))
        td_rows.append(row)
    log("GARCH table done")

    # ------------------------------------------------------------------ Monte Carlo (§6, §8.1)
    sims = simulate_all(inp, n_paths=args.paths)
    log(f"simulated {len(sims)} path sets × {args.paths} paths")
    hr_rows: list[dict[str, Any]] = []
    for kname, paths in sims.items():  # ≤ 8 simulations (non-temporal)
        targets = allp if kname == "fhs" else head
        for name, w in targets.items():
            for x in horizon_risk(paths, w, label=name):
                hr_rows.append({"portfolio": name, "model": kname, "h": x.h, "alpha": x.alpha, "var": x.var,
                                "es": x.es, "es_se": x.es_se,
                                **({f"ces_{a}": float(c) for a, c in zip(assets, x.component_es, strict=True)}
                                   if kname == "fhs" else {})})
    cc = r[: inp.t_idx + 1]
    cc = cc[np.isfinite(cc).all(axis=1)]
    for name, w in head.items():  # references (§8.1)
        st0 = stressed_window(cc, w, STRESSED_WINDOW, 0.975)
        for h in MC_HORIZONS:
            for a in MC_ALPHAS:
                ho = historical_var_es(overlapping_horizon_losses(cc[-HIST_VAR_WINDOW:], w, h), a, kind="losses")
                ga = gaussian_var_es(0.0, float(np.sqrt(h * w @ sig_t @ w)), a)
                hr_rows += [{"portfolio": name, "model": "ref: historical 756 overlapping", "h": h, "alpha": a,
                             "var": ho.var, "es": ho.es, "es_se": None},
                            {"portfolio": name, "model": "ref: Gaussian √h on Σ_t", "h": h, "alpha": a,
                             "var": ga.var, "es": ga.es, "es_se": None}]
                if h == 10:
                    sw = historical_var_es(overlapping_horizon_losses(cc[st0: st0 + STRESSED_WINDOW], w, h), a,
                                           kind="losses")
                    hr_rows.append({"portfolio": name, "model": "ref: stressed 250d window", "h": h, "alpha": a,
                                    "var": sw.var, "es": sw.es, "es_se": None})
    hr = pl.DataFrame(hr_rows, infer_schema_length=None)
    hr.write_csv(args.out / "stress_horizon_risk.csv")
    hr_list = hr.select("portfolio", "model", "h", "alpha", "es", "es_se").to_dicts()
    term_models = {"fhs", "gaussian", "copula", "fhs_none", "ref: historical 756 overlapping", "ref: Gaussian √h on Σ_t"}
    hr_term = [x for x in hr_list if x["model"] in term_models]
    for p_ in ("60/40", "(d) Σ_mix+VT MV(BL eq) policy"):
        figs[f"term_{p_}"] = term_structure(hr_term, p_, 0.99, f"ES 99 % term structure — {p_}")
    w64 = head["60/40"]
    figs["fan"] = fan_chart(np.exp(np.cumsum(sims["fhs"].log_returns, axis=1)) @ w64 - 1.0,
                            "60/40 buy-and-hold, FHS regime-switching paths")
    figs["mix"] = regime_mix_figure(sims["fhs"].states, REGIME_NAMES, "Simulated regime per month (from q_{t+1|t}, A)")
    kern_tab = (hr.filter((pl.col("h") == 21) & (pl.col("alpha") == 0.99) & pl.col("portfolio").is_in(list(head))
                          & ~pl.col("model").str.starts_with("ref"))
                .pivot(on="model", index="portfolio", values="es"))
    ref_tab = (hr.filter((pl.col("alpha") == 0.99) & (pl.col("portfolio") == "60/40")
                         & pl.col("model").is_in(["fhs", "ref: historical 756 overlapping", "ref: Gaussian √h on Σ_t",
                                                  "ref: stressed 250d window"]))
               .pivot(on="h", index="model", values="es"))
    ces = (hr.filter((pl.col("model") == "fhs") & (pl.col("h") == 21) & (pl.col("alpha") == 0.99)
                     & pl.col("portfolio").is_in(["60/40", "w_eq", "(d) Σ_mix+VT MV(BL eq) policy"]))
           .select(["portfolio", "es"] + [f"ces_{a}" for a in assets]))
    log("horizon risk done")

    # ------------------------------------------------------------------ optimizer hook (§10.3)
    from quant_os.api.allocation import optimization_inputs
    from quant_os.optimizers import CVaRSpec, RiskBudgetSpec, constraint_preset
    from quant_os.optimizers.engine import allocate

    oi = optimization_inputs(list(assets), inp.t, scenarios="historical")
    sc_mc = regime_mc_scenarios(inp.t, assets, n_paths=args.paths, inputs=inp)
    oi_mc = oi.model_copy(update={"scenarios": sc_mc})
    opt_rows = []
    for spec_name, spec in (("Min-CVaR 95", CVaRSpec()), ("RB-ES 95", RiskBudgetSpec(risk_measure="es"))):
        for preset in ("long_only", "policy"):  # two presets (non-temporal)
            wh = allocate(oi, spec, constraint_preset(preset)).weights
            wm = allocate(oi_mc, spec, constraint_preset(preset)).weights
            for a, x, y in zip(assets, wh, wm, strict=True):
                opt_rows.append({"allocator": spec_name, "preset": preset, "asset": a, "historical": float(x),
                                 "regime_mc": float(y)})
    opt = pl.DataFrame(opt_rows).pivot(on=["allocator", "preset"], index="asset",
                                       values=["historical", "regime_mc"])
    log("optimizer hook done")
    if args.dashboard_cache:  # Spec 12 §7: fast-lane inputs; does not touch the CSV / HTML outputs
        dpath = stress_cache_path(inp.as_of, args.stress_cache_dir, n_paths=args.paths)
        for f in write_dashboard_cache(dpath, inp, sims["fhs"], oi):
            log(f"  dashboard cache {f} ({f.stat().st_size / 2**20:.1f} MB)")

    # ------------------------------------------------------------------ backtest (§8.2)
    bt_html = "<p>Backtest skipped (--no-backtest).</p>"
    bt = None
    if not args.no_backtest:
        bpath = backtest_cache(inp, args.stress_cache_dir, n_paths=args.paths, rebuild=args.rebuild_cache,
                               cache_only=args.cache_only, log=log)
        bt = backtest_summary(bpath)
        bt.write_csv(args.out / "stress_backtest.csv")
        daily = pl.read_parquet(bpath / "daily.parquet")
        monthly = pl.read_parquet(bpath / "monthly.parquet")
        gh = pl.read_parquet(bpath / "garch_history.parquet")
        pools = pl.read_parquet(bpath / "pools.parquet")
        sel = daily.filter((pl.col("portfolio") == "60/40") & (pl.col("model") == "fhs_regime")
                           & (pl.col("alpha") == 0.99)).sort("date")
        figs["exc_d"] = exceedance_figure(sel["date"].to_numpy(), sel["loss"].to_numpy(), sel["var"].to_numpy(),
                                          sel["es"].to_numpy(), "60/40: 1-day loss vs FHS-regime VaR/ES 99 %")
        selm = monthly.filter((pl.col("portfolio") == "60/40") & (pl.col("model") == "fhs_regime")
                              & (pl.col("alpha") == 0.95)).sort("t_k")
        figs["exc_m"] = exceedance_figure(selm["t_k"].to_numpy(), selm["loss"].to_numpy(), selm["var"].to_numpy(),
                                          selm["es"].to_numpy(), "60/40: next-month loss vs FHS-regime VaR/ES 95 %")
        pers = {a: gh.filter(pl.col("asset") == a).sort("t_k")["persistence"].to_numpy()
                for a in ("SPY", "IEF", "TLT", "HYG", "SHY", "GLD")}
        figs["pers"] = persistence_figure(gh.filter(pl.col("asset") == "SPY").sort("t_k")["t_k"].to_numpy(), pers,
                                          PI_MAX, "GJR persistence at each monthly refit (P3 bound dashed)")
        agg = (bt.group_by(["scheme", "model", "alpha"], maintain_order=True)
               .agg(pl.len().alias("portfolios"), pl.col("n").first(), pl.col("rate").mean().alias("mean rate"),
                    (pl.col("kupiec_p") < 0.05).sum().alias("Kupiec rej."), (pl.col("ind_p") < 0.05).sum()
                    .alias("Ind. rej."), (pl.col("cc_p") < 0.05).sum().alias("CC rej."),
                    pl.col("z2").mean().alias("mean Z2"), (pl.col("z2_p") < 0.05).sum().alias("Z2 rej."),
                    pl.col("kupiec_power_2x").first()))
        cols = ["scheme", "portfolio", "model", "alpha", "n", "n_exceed", "expected", "kupiec_p", "ind_p", "cc_p",
                "z2", "z2_p", "kupiec_power_2x"]
        manifest = (bpath / "manifest.json").read_text(encoding="utf-8")
        pool_last = pools.tail(1).to_dicts()[0]
        bt_html = "".join([
            f"<p>{pools.height} decision months {pools['t_k'][0]} → {pools['t_k'][-1]}; refit per month: GJR-GARCH "
            "(warm start), residual pools with real-time PIT labels, q from the PIT history. Pool sizes (calm, "
            f"intermediate, stress) at the first month: {pools.row(0)[1:4]}, at the last: "
            f"{(pool_last['pool0'], pool_last['pool1'], pool_last['pool2'])}. "
            "A regime pool under 252 days falls back to the unconditional pool (E9), which is why fhs_regime and "
            "fhs_none coincide in the early years.</p>",
            "<h3>Aggregate over the 8 headline portfolios (rejections at 5 %)</h3>", _table(agg),
            "<h3>Per portfolio</h3>", _table(bt.select(cols).sort(["scheme", "model", "alpha", "portfolio"])),
            fig_html(figs["exc_d"]), fig_html(figs["exc_m"]), fig_html(figs["pers"]),
            f"<details><summary>Backtest manifest</summary><pre>{html_lib.escape(manifest)}</pre></details>"])
        log("backtest done")

    # ------------------------------------------------------------------ page
    summ = []
    for name in head:  # 8 headline portfolios
        e21 = hr.filter((pl.col("portfolio") == name) & (pl.col("model") == "fhs") & (pl.col("h") == 21))
        e1 = hr.filter((pl.col("portfolio") == name) & (pl.col("model") == "fhs") & (pl.col("h") == 1)
                       & (pl.col("alpha") == 0.99))
        pe_ = eps.filter(pl.col("portfolio") == name).sort("cum_return")
        summ.append({"portfolio": name, "ex_ante_vol": pe_["ex_ante_vol"][0],
                     "ES99 1d": e1["es"][0], "VaR95 21d": e21.filter(pl.col("alpha") == 0.95)["var"][0],
                     "ES99 21d": e21.filter(pl.col("alpha") == 0.99)["es"][0],
                     "worst episode": pe_["episode"][0], "worst episode return": pe_["cum_return"][0]})
    p_t, q_t = inp.filtered[inp.month_j], inp.predicted[inp.month_j]

    caveats = [
        "Historical episodes are few and of related kinds; replaying today's weights assumes today's assets behave "
        "as they did then (ETF composition, rate levels).",
        "Shock propagation is linear-Gaussian in log returns: a consistency device, not a forecast; it ignores tail "
        "dependence and non-linear effects.",
        "Regime pools use real-time PIT labels; early in the backtest the calm and intermediate pools are below 252 "
        "days and fall back to the unconditional pool.",
        "The stress pool is dominated by 2008–09, 2020 and 2022; the simulated stress regime inherits their shape.",
        "FHS cannot create cross-sections never seen in the pool; GARCH extends magnitudes, not joint patterns. Pools "
        "are rescaled to unit second moment, so regimes change dependence and tail shape, while volatility comes "
        "from the GARCH path.",
        f"ES 99 % with {args.paths:,} paths has Monte Carlo error of a few percent (s.e. in the CSV).",
        "The 63-session horizon is buy-and-hold: the risk of not trading, not of the strategy.",
        "21-day 99 % backtests have ≈ 1.9 expected exceedances in 191 months: uninformative by construction.",
    ]
    body = [
        f"<h1>Phase 4 — stress testing and regime-switching Monte Carlo (Spec 09)</h1>"
        f"<p>Decision date t = <b>{inp.t}</b> (last PIT regime date ≤ as_of {inp.as_of}); "
        f"p<sub>t|t</sub> = {np.round(p_t, 3).tolist()}, q<sub>t+1|t</sub> = {np.round(q_t, 3).tolist()} "
        f"(calm, intermediate, stress); A diagonal = {np.round(np.diag(inp.transmat), 3).tolist()} "
        f"(Spec 08 fit at t; max |q − p·A| = {inp.q_check:.1e}). Residual pools (complete-case days with real-time "
        f"PIT labels): {inp.pools.counts().tolist()}. {len(ports)} distinct portfolios in the CSVs, 8 headline "
        f"portfolios below. Monte Carlo: {args.paths:,} paths, seed fixed.</p>",
        "<h2>Summary (headline portfolios)</h2>", _table(pl.DataFrame(summ)),
        "<h2>Historical episodes (§4)</h2>", _table(pl.DataFrame(ep_tab)), fig_html(figs["ep_heat"]),
        fig_html(figs["ep_path_gfc"]), fig_html(figs["ep_path_rates_2022"]), fig_html(figs["ep_contrib"]),
        "<h3>GFC detail: drawdown, worst day / week, constant-mix sensitivity and coverage</h3>",
        _table(eps.filter((pl.col("episode") == "gfc") & pl.col("headline")).select(
            "portfolio", "cum_return", "max_drawdown", "worst_day", "worst_5d", "days_to_trough", "realized_vol",
            "ex_ante_vol", "stress_vol", "cm_cum_return", "coverage", "uncovered")),
        "<h2>Hypothetical shocks (§5.2)</h2>", fig_html(figs["sh_heat"]),
        "<h3>P&L by covariance source</h3>", _table(shock_cmp),
        "<h3>Propagated asset moves (21 sessions, Σ_stress, shocked assets fixed)</h3>", _table(moves),
        "<h2>Reverse stress (§5.3)</h2>",
        "<p>Smallest Mahalanobis move with portfolio log loss L*; distance d* in standard deviations of "
        "21·Σ (headline Σ_stress).</p>",
        _table(rev.filter(pl.col("headline")).pivot(on="cov", index=["portfolio", "loss"], values="distance")),
        "<h3>Most plausible scenario (Σ_stress)</h3>", _table(pl.DataFrame(rv_moves)),
        "<h2>GJR-GARCH(1,1)-t at t (§7)</h2>", _table(garch_df),
        "<h3>Tail dependence: t copula on raw returns vs GARCH residuals (Spec 05 Q9)</h3>",
        _table(pl.DataFrame(td_rows)),
        "<h2>Regime-switching Monte Carlo (§6, §8.1)</h2>", fig_html(figs["mix"]), fig_html(figs["fan"]),
        "<h3>ES 99 %, 21 sessions, by kernel and regime mode</h3>", _table(kern_tab),
        fig_html(figs["term_60/40"]), fig_html(figs["term_(d) Σ_mix+VT MV(BL eq) policy"]),
        "<h3>60/40: ES 99 % by horizon — FHS vs references</h3>", _table(ref_tab),
        "<h3>Component ES 99 %, 21 sessions (FHS)</h3>", _table(ces),
        "<h2>PIT backtest of the forecasts (§8.2)</h2>", bt_html,
        "<h2>Optimizer hook (Spec 06 Rev 4): historical vs regime_mc scenarios at t</h2>", _table(opt),
        "<h2>Caveats</h2><ol>" + "".join(f"<li>{html_lib.escape(c)}</li>" for c in caveats) + "</ol>",
    ]
    plotly_js = pio.to_html(figs["ep_heat"], full_html=True, include_plotlyjs=True).split("<body>")[0]
    js = plotly_js[plotly_js.find("<script"):plotly_js.rfind("</script>") + 9] if "<script" in plotly_js else ""
    page = (f"<!DOCTYPE html><html><head><meta charset='utf-8'><title>Phase 4 stress</title>"
            f"<style>{CSS}</style>{js}</head><body>{''.join(body)}</body></html>")
    (args.out / "stress_phase4.html").write_text(page, encoding="utf-8")
    log(f"wrote {args.out / 'stress_phase4.html'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
