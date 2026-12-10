"""Page 4 — allocation comparator (Specs 06, 07) and single-date allocation at the cached t (Q8)."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import polars as pl  # noqa: E402
import streamlit as st  # noqa: E402

from _common import download, fast_lane, require, source, tables  # noqa: E402
from quant_os.viz.summary import ALLOCATORS, bars_figure, lines_figure, pit_view, single_date_allocation  # noqa: E402

st.title("Allocation comparator")
if not require(4):
    st.stop()
t = tables(4)
h = t["optimizers_history"]
dates = h["date"].unique().sort().to_list()
c1, c2 = st.columns(2)
d = c1.select_slider("Month-end", dates, value=dates[-1], key="alloc_date")
preset = c2.radio("Constraint preset", ["long_only", "policy"], horizontal=True, key="alloc_preset")
methods = h["method"].unique(maintain_order=True).to_list()
sel = st.multiselect("Allocators (up to 6)", methods, default=[m for m in ("ERC", "HRP", "GMV", "Min-CVaR")
                                                                 if m in methods], max_selections=6, key="alloc_m")
snap = h.filter((pl.col("date") == d) & (pl.col("preset") == preset) & pl.col("method").is_in(sel))
assets = snap["asset"].unique(maintain_order=True).to_list()
wide = snap.pivot(on="method", index="asset", values="weight")
st.plotly_chart(bars_figure(wide["asset"].to_list(), {m: wide[m].to_list() for m in sel if m in wide.columns},
                            f"Weights at {d} ({preset})"), width="stretch")
rc = snap.select("method", "asset", "weight", "rc_var", "ces_share").sort("method", "asset")
st.subheader("Variance vs ES risk contributions")
st.dataframe(rc, hide_index=True)
download(rc, "allocation_snapshot", "optimizers_history.csv", date=d, preset=preset)
asset = st.selectbox("Weight history of", assets or ["SPY"], key="alloc_asset")
hist = pit_view(h, d).filter((pl.col("preset") == preset) & pl.col("method").is_in(sel) & (pl.col("asset") == asset))
st.plotly_chart(lines_figure(hist, "date", "weight", "method", f"{asset} weight up to {d} ({preset})"),
                width="stretch")
st.subheader("Allocator summary (251 month-ends)")
st.dataframe(t["optimizers_summary"], hide_index=True)

st.subheader("Fast lane: allocate at the cached decision date")
fl = fast_lane()
if fl is not None:
    a1, a2 = st.columns(2)
    m = a1.selectbox("Allocator", ALLOCATORS, key="fl_alloc_m")
    pr = a2.radio("Preset", ["long_only", "policy"], horizontal=True, key="fl_alloc_p")
    with st.spinner("Optimizing…"):
        res = single_date_allocation(fl, m, pr)  # type: ignore[arg-type]
    out = pl.DataFrame({"asset": list(res.assets), "weight": [float(x) for x in res.weights],
                        "risk contribution": [float(x) for x in res.risk_contributions]})
    st.caption(f"t = {fl.t}: same inputs as the Phase 5 PIT weights (historical-scenario window, Σ window).")
    st.plotly_chart(bars_figure(out["asset"].to_list(), {"weight": out["weight"].to_list(),
                                                          "risk contribution": out["risk contribution"].to_list()},
                                f"{m} ({pr}) at {fl.t}"), width="stretch")
    st.dataframe(out, hide_index=True)
    download(out, "allocation_at_t", "sigmas_t.npz", method=m, preset=pr)
source("optimizers_history.csv", "optimizers_summary.csv", "sigmas_t.npz")
