"""Page 1 — universe and point-in-time data quality (Specs 01, 03)."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import polars as pl  # noqa: E402
import streamlit as st  # noqa: E402

from _common import download, require, source, tables  # noqa: E402
from quant_os.viz.summary import heatmap_figure  # noqa: E402

st.title("Universe & data quality")
if not require(1):
    st.stop()
t = tables(1)
prices = t["data_quality_prices"]
st.subheader("Assets (Tiingo, adjusted total return)")
st.dataframe(prices, hide_index=True)
download(prices, "dq_prices", "data_quality_prices.csv")

cov = t["data_quality_coverage"]
kind = st.radio("Coverage of", sorted(cov["kind"].unique().to_list()), horizontal=True, key="cov_kind")
wide = cov.filter(pl.col("kind") == kind).pivot(on="year", index="entity_id", values="share").sort("entity_id")
years = [c for c in wide.columns if c != "entity_id"]
st.plotly_chart(heatmap_figure(wide.select(years).to_numpy(), years, wide["entity_id"].to_list(),
                               f"Share of sessions with data by year ({kind})", fmt=".0%"), width="stretch")

st.subheader("Macro series (FRED / ALFRED, aligned on release dates)")
st.dataframe(t["data_quality_macro"], hide_index=True)
download(t["data_quality_macro"], "dq_macro", "data_quality_macro.csv")
if "data_quality_issues" in t:
    sev = st.multiselect("Issue severity", sorted(t["data_quality_issues"]["severity"].unique().to_list()),
                         key="dq_sev")
    iss = t["data_quality_issues"]
    st.dataframe(iss.filter(pl.col("severity").is_in(sev)) if sev else iss, hide_index=True)
source("data_quality_prices.csv", "data_quality_coverage.csv", "data_quality_macro.csv", "data_quality_issues.csv")
