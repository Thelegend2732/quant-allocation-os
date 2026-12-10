"""Page 5 — realized performance, overfitting and frictions (Specs 10, 11); custom replay (fast lane)."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import polars as pl  # noqa: E402
import streamlit as st  # noqa: E402

from _common import download, fast_lane, require, source, tables, weights_editor  # noqa: E402
from quant_os.viz.summary import custom_replay, lines_figure  # noqa: E402

st.title("Backtest & robustness")
if not require(5):
    st.stop()
t = tables(5)
s = t["performance_summary"]
sample = st.radio("Sample", ["common", "full"], horizontal=True, key="bt_sample")
strats = s.filter(pl.col("sample") == sample)["strategy"].to_list()
sel = st.multiselect("Strategies", strats, default=[x for x in ("60/40", "w_eq (static)", "(a) Σ window | ERC | policy",
                                                                 "(d) Σ_mix+VT | MV(BL eq) | policy") if x in strats],
                     key="bt_strats")
d = t["performance_daily"].filter((pl.col("sample") == sample) & pl.col("strategy").is_in(sel))
weekly = d.filter(pl.col("date").dt.weekday() == 5)  # weekly sampling for plots (Spec 10 R6)
st.plotly_chart(lines_figure(weekly, "date", "wealth_net_10", "strategy", "Wealth, net of 10 bp", pct=False),
                width="stretch")
st.plotly_chart(lines_figure(weekly, "date", "drawdown_net_10", "strategy", "Drawdown"), width="stretch")
tab = s.filter((pl.col("sample") == sample) & pl.col("strategy").is_in(sel)).select(
    "strategy", "start", "end", "cagr", "vol", "sharpe", "sortino", "mdd", "calmar", "turnover_ann")
st.dataframe(tab, hide_index=True)
download(tab, "performance", "performance_summary.csv", sample=sample)

st.subheader("Sharpe-difference tests vs baseline (Ledoit–Wolf, Holm)")
st.dataframe(t["performance_tests"].select("strategy", "baseline", "delta_sr", "ci_low", "ci_high", "p_value",
                                           "p_holm", "significant_holm"), hide_index=True)
st.subheader("Overfitting (CSCV / PBO, DSR)")
c = t["robustness_cscv"]
pbo = c["logit"].le(0).mean()
st.metric("PBO (share of splits with OOS rank below median)", f"{pbo:.1%}")
st.bar_chart(c["selected"].value_counts().sort("count", descending=True).head(10).to_pandas(), x="selected",
             y="count")
st.dataframe(t["robustness_dsr"], hide_index=True)
st.subheader("Frictions: Sharpe erosion at 1 bn USD")
ero = t["robustness_costs"].filter(pl.col("table") == "erosion").pivot(on="variable", index="strategy",
                                                                       values="value")
st.dataframe(ero.select("strategy", "SR gross", "SR +L", "SR +L+V", "SR +L+V+I", "turnover_m"), hide_index=True)

st.subheader("Fast lane: replay your own static weights")
fl = fast_lane()
if fl is not None:
    w = weights_editor(fl, "rp")
    r1, r2 = st.columns(2)
    start = r1.date_input("Start", value=fl.t.replace(year=2011, month=1, day=1), key="rp_start")
    reb = r2.radio("Rebalancing", ["monthly", "buy_and_hold"], horizontal=True, key="rp_reb")
    if w is not None:
        try:
            df, stats = custom_replay(fl, w, start, fl.t, rebalance=reb,  # type: ignore[arg-type]
                                      cost_bps=float(st.session_state.get("cost_bps", 10)))
        except ValueError as exc:
            st.error(str(exc))
        else:
            cols = st.columns(len(stats))
            for col, (k, v) in zip(cols, stats.items(), strict=True):  # six statistics
                col.metric(k, f"{v:.2f}" if k in ("sharpe", "calmar") else f"{v:.1%}")
            st.plotly_chart(lines_figure(df.with_columns(pl.lit("custom").alias("s")), "date", "wealth", "s",
                                         "Wealth of the custom weights (fill at t+1 close, linear costs)", pct=False),
                            width="stretch")
            download(df, "custom_replay", "sigmas_t.npz (evaluation panel)", rebalance=reb)
source("performance_summary.csv", "performance_daily.csv", "performance_tests.csv", "robustness_cscv.csv",
       "robustness_dsr.csv", "robustness_costs.csv")
