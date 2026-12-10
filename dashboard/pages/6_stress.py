"""Page 6 — stress testing and regime-switching Monte Carlo (Spec 09) with the fast lane (§6.2)."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import polars as pl  # noqa: E402
import streamlit as st  # noqa: E402

from _common import backtest, download, fast_lane, require, source, tables, weights_editor  # noqa: E402
from quant_os.viz.stress import episode_heatmap, shock_heatmap, term_structure  # noqa: E402
from quant_os.viz.summary import (  # noqa: E402
    bars_figure,
    custom_episodes,
    custom_horizon_risk,
    custom_reverse,
    custom_shock,
    subperiod_backtest,
)

COVS = ["Σ_stress", "Σ_t", "Σ_calm", "Σ_mix"]
st.title("Stress & Monte Carlo")
if not require(6):
    st.stop()
t = tables(6)
port = st.session_state.get("portfolio", "60/40")
st.caption(f"Headline portfolio (sidebar): **{port}**")

e = t["stress_episodes"].filter(pl.col("headline"))
eps = e["episode"].unique(maintain_order=True).to_list()
heads = e["portfolio"].unique(maintain_order=True).to_list()
grid = e.pivot(on="episode", index="portfolio", values="cum_return")
st.plotly_chart(episode_heatmap(grid.select(eps).to_numpy(), grid["portfolio"].to_list(), eps,
                                "Buy-and-hold return of today's weights through each episode"),
                width="stretch")
ep_tab = t["stress_episodes"].filter(pl.col("portfolio") == port).select(
    "episode", "cum_return", "max_drawdown", "worst_day", "worst_5d", "days_to_trough", "coverage")
st.dataframe(ep_tab, hide_index=True)
download(ep_tab, "episodes", "stress_episodes.csv", portfolio=port)

cs = st.radio("Covariance used to propagate shocks", COVS, horizontal=True, key="sh_cov")
sh = t["stress_shocks"].filter(pl.col("headline") & (pl.col("cov") == cs))
shocks = sh["shock"].unique(maintain_order=True).to_list()
g = sh.pivot(on="shock", index="portfolio", values="pnl")
st.plotly_chart(shock_heatmap(g.select(shocks).to_numpy(), g["portfolio"].to_list(), shocks,
                              f"Shock P&L over 21 sessions ({cs})"), width="stretch")
rv = t["stress_reverse"].filter(pl.col("headline")).pivot(on="cov", index=["portfolio", "loss"], values="distance")
st.subheader("Reverse stress: Mahalanobis distance (σ) of the most plausible loss scenario")
st.dataframe(rv, hide_index=True)

st.subheader("GJR-GARCH(1,1)-t at t")
st.dataframe(t["garch_params"], hide_index=True)
alpha = st.radio("ES level", [0.95, 0.99], index=1, horizontal=True, key="es_alpha")
hr = t["stress_horizon_risk"].select("portfolio", "model", "h", "alpha", "es", "es_se").to_dicts()
st.plotly_chart(term_structure(hr, port, alpha, f"ES {alpha:.0%} term structure — {port}"), width="stretch")
bt = t["stress_backtest"]
st.subheader("PIT backtest of the forecasts (Kupiec, Christoffersen, Acerbi–Székely Z₂)")
st.dataframe(bt.filter(pl.col("portfolio") == port), hide_index=True)
download(bt, "stress_backtest", "stress_backtest.csv")

st.header("Fast lane")
fl = fast_lane()
if fl is not None:
    tab1, tab2, tab3, tab4 = st.tabs(["Shock calculator", "Reverse stress", "Custom VaR / ES", "Backtest sub-period"])
    with tab1:
        w = weights_editor(fl, "sk")
        assets = st.multiselect("Shocked assets", list(fl.assets), default=["SPY"], key="sk_assets")
        sizes = {a: st.slider(f"{a} cumulative return over 21 sessions", -0.6, 0.6, -0.2, 0.01, key=f"sk_{a}")
                 for a in assets}  # ≤ 14 assets (non-temporal)
        cov = st.radio("Σ source", COVS, horizontal=True, key="sk_cov")
        if w is not None:
            try:
                res = custom_shock(fl, w, sizes, cov)
            except ValueError as exc:
                st.error(str(exc))
            else:
                st.metric("Portfolio P&L", f"{res.pnl:.2%}", f"5–95 %: {res.pnl_band[0]:.1%} … {res.pnl_band[1]:.1%}",
                          delta_color="off")
                st.plotly_chart(bars_figure(list(fl.assets), {"asset move": [float(x) for x in res.asset_returns]},
                                            "Propagated 21-session asset returns"), width="stretch")
    with tab2:
        w = weights_editor(fl, "rv")
        loss = st.slider("Loss threshold", 0.02, 0.5, 0.10, 0.01, key="rv_loss")
        cov = st.radio("Σ source", COVS[:3], horizontal=True, key="rv_cov")
        if w is not None:
            res = custom_reverse(fl, w, loss, cov)
            st.metric("Distance (σ)", f"{res.distance:.2f}", f"p(χ²₁) = {res.p_chi2_1:.3f}", delta_color="off")
            st.plotly_chart(bars_figure(list(fl.assets), {"scenario": [float(x) for x in res.asset_returns]},
                                        "Most plausible scenario (21-session asset returns)"), width="stretch")
            rep = custom_episodes(fl, w)
            st.dataframe(pl.DataFrame({"episode": [r.episode for r in rep], "return": [r.cum_return for r in rep],
                                       "max drawdown": [r.max_drawdown for r in rep]}), hide_index=True)
    with tab3:
        w = weights_editor(fl, "es")
        if w is not None:
            rows = [{"h": x.h, "alpha": x.alpha, "VaR": x.var, "ES": x.es, "ES s.e.": x.es_se}
                    for x in custom_horizon_risk(fl, w)]
            st.dataframe(pl.DataFrame(rows), hide_index=True)
            st.caption(f"{fl.paths.n_paths if fl.paths else 0:,} cached GJR-GARCH FHS regime-switching paths at {fl.t}.")
    with tab4:
        daily = backtest("daily")
        if daily is not None:
            b1, b2, b3 = st.columns(3)
            pp = b1.selectbox("Portfolio", heads, key="bs_port")
            mm = b2.selectbox("Model", daily["model"].unique().sort().to_list(), key="bs_model")
            aa = b3.selectbox("α", [0.95, 0.99], key="bs_alpha")
            ds = daily["date"].unique().sort().to_list()
            lo, hi = st.select_slider("Sub-period", ds, value=(ds[0], ds[-1]), key="bs_range")
            try:
                st.json(subperiod_backtest(daily, pp, mm, aa, lo, hi))
            except ValueError as exc:
                st.error(str(exc))
source("stress_episodes.csv", "stress_shocks.csv", "stress_reverse.csv", "garch_params.csv",
       "stress_horizon_risk.csv", "stress_backtest.csv", "sigmas_t.npz", "paths_fhs.npz", "daily.parquet")
