"""Page 2 — robust risk: shrinkage, random-matrix denoising, tail dependence (Specs 04, 05)."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import polars as pl  # noqa: E402
import streamlit as st  # noqa: E402

from _common import download, require, source, tables  # noqa: E402
from quant_os.viz.summary import lines_figure  # noqa: E402

st.title("Robust risk")
if not require(2):
    st.stop()
r = tables(2)["risk_estimators_history"]
ests = r["estimator"].unique(maintain_order=True).to_list()
sel = st.multiselect("Estimators", ests, default=[e for e in ("Sample", "LW const-corr", "LW-CC + denoise") if e in ests],
                     key="risk_est")
metric = st.selectbox("Metric", ["condition", "frobenius_loss", "hrp_turnover", "shrinkage", "n_factors",
                                 "effective_rank"], key="risk_metric")
sub = r.filter(pl.col("estimator").is_in(sel)).select("date", "estimator", metric).drop_nulls()
st.plotly_chart(lines_figure(sub, "date", metric, "estimator", f"{metric} at each month-end (PIT window)",
                             pct=metric in ("hrp_turnover", "shrinkage")), width="stretch")
med = r.group_by("estimator", maintain_order=True).agg(
    [pl.col(c).median().alias(f"median {c}") for c in ("condition", "frobenius_loss", "hrp_turnover", "vfr_gmv")])
st.subheader("Medians over 251 month-ends")
st.dataframe(med, hide_index=True)
download(med, "risk_estimators_medians", "risk_estimators_history.csv")

t = tables(2)
if "tail_dependence_history" in t:
    td = t["tail_dependence_history"].with_columns((pl.col("asset_a") + "–" + pl.col("asset_b")).alias("pair"))
    pairs = td["pair"].unique(maintain_order=True).to_list()
    ps = st.multiselect("Pairs (lower tail dependence λ_L, empirical)", pairs, default=pairs[:3], key="td_pairs")
    st.plotly_chart(lines_figure(td.filter(pl.col("pair").is_in(ps)).select("date", "pair", "lambda_l").drop_nulls(),
                                 "date", "lambda_l", "pair", "Lower tail dependence", pct=False),
                    width="stretch")
source("risk_estimators_history.csv", "tail_dependence_history.csv")
