"""Page 3 — HMM regimes: PIT filtered probabilities, regime moments, allocations (Spec 08)."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import polars as pl  # noqa: E402
import streamlit as st  # noqa: E402

from _common import download, require, source, tables  # noqa: E402
from quant_os.viz.summary import bars_figure, lines_figure, pit_view  # noqa: E402

LABELS = {0: "calm", 1: "neutral", 2: "stress"}
st.title("HMM regimes (point-in-time)")
if not require(3):
    st.stop()
t = tables(3)
h = t["regime_history"].with_columns(pl.col("state").replace_strict(LABELS, default="other").alias("regime"))
dates = h["date"].unique().sort().to_list()
t_sel = st.select_slider("Decision month-end t (only information ≤ t is shown)", dates, value=dates[-1],
                         key="reg_t")
pit = pit_view(h, t_sel)
st.plotly_chart(lines_figure(pit, "date", "filtered", "regime", "Filtered probabilities p(t|t), real-time"),
                width="stretch")
now = pit.filter(pl.col("date") == t_sel).sort("state")
st.plotly_chart(bars_figure(now["regime"].to_list(), {"filtered p(t|t)": now["filtered"].to_list(),
                                                      "predicted q(t+1|t)": now["predicted"].to_list()},
                            f"Regime probabilities at {t_sel}"), width="stretch")
m = t["regime_moments_asof"]
st.subheader("Regime moments at the last date (annualized volatility, excess mean)")
st.dataframe(m, hide_index=True)
download(m, "regime_moments", "regime_moments_asof.csv")
if "regime_allocation_summary" in t:
    st.subheader("Regime-aware allocation variants")
    st.dataframe(t["regime_allocation_summary"], hide_index=True)
source("regime_history.csv", "regime_moments_asof.csv", "regime_allocation_summary.csv")
