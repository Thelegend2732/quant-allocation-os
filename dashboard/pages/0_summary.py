"""Page 0 — executive summary (Spec 12 §5): thesis, dynamic claims, limitations, navigation, export."""

from __future__ import annotations

import datetime as dt
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import streamlit as st  # noqa: E402

from _common import index, source, tables  # noqa: E402
from quant_os.api.dashboard import BUILD_ORDER  # noqa: E402
from quant_os.viz.summary import (  # noqa: E402
    LIMITATIONS,
    THESIS,
    executive_claims,
    export_summary,
    status_badge,
    summary_figures,
)

st.title("Quant Allocation OS — executive summary")
idx = index()
if idx.is_empty:
    st.error("No artifacts under `reports/` yet. Build them in this order:")
    st.code("\n".join(BUILD_ORDER), language="bash")
    st.stop()

tabs = tables(0)
claims = executive_claims(tabs, idx.stale())
st.caption(f"Artifacts as of {st.session_state.get('as_of') or (idx.as_of_options or ['—'])[0]} · "
           f"{sum(c.status == 'confirmed' for c in claims)} of {len(claims)} findings confirmed on the current data")
st.subheader("Thesis")
st.write(THESIS)

st.subheader("Key findings")
for c in claims:  # 8 claims (non-temporal)
    with st.container(border=True):
        st.markdown(f"**{c.key} — {c.title}** &nbsp; {status_badge(c.status)}")
        st.write(c.text)
        st.caption(f"Source: {', '.join(c.sources)} · details on page {c.page}")

st.subheader("At a glance")
cols = st.columns(4)
vals = {c.key: c.values for c in claims}
tiles = [("Max drawdown ERC vs 60/40", "C1", "mdd_erc", "mdd_6040"), ("Sharpe ERC vs 60/40", "C2", "sharpe_erc_max",
                                                                         "sharpe_6040"),
         ("Reverse-stress distance (σ)", "C3", "d_erc", "d_6040"), ("60/40 ES 99 % 21d", "C7", "es_fhs", "es_hist")]
for col, (label, k, a, b) in zip(cols, tiles, strict=True):  # four tiles
    v = vals.get(k, {})
    if a in v and b in v:
        pct = k in ("C1", "C7")
        col.metric(label, f"{v[a]:.1%}" if pct else f"{v[a]:.2f}",
                   f"{v[a] - v[b]:+.1%}" if pct else f"{v[a] - v[b]:+.2f}", delta_color="off")

st.subheader("Limitations")
st.markdown("\n".join(f"- {x}" for x in LIMITATIONS))

st.subheader("Export")
figs = summary_figures(claims)
for f in figs.values():  # ≤ 3 figures
    st.plotly_chart(f, width="stretch")
html = export_summary(claims, figs, as_of=str(st.session_state.get("as_of", "")), generated=str(dt.date.today()))
st.download_button("Download one-page synthesis (HTML)", html.encode("utf-8"), file_name="synthesis.html",
                   mime="text/html", key="dl_synthesis")
for label, p in idx.html_reports():  # ≤ 10 reports (non-temporal)
    st.download_button(f"Report: {label}", p.read_bytes(), file_name=p.name, mime="text/html", key=f"dl_{p.name}")

with st.expander("Artifact status"):
    st.dataframe(idx.status(), hide_index=True)
source(*sorted({s for c in claims for s in c.sources}))
