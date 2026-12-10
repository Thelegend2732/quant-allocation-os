"""Quant Allocation OS dashboard (Spec 12): ``uv run streamlit run dashboard/app.py``.

Requires the optional extra: ``uv sync --extra dashboard``. Reads ``reports/`` only.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import streamlit as st  # noqa: E402

from _common import sidebar  # noqa: E402

st.set_page_config(page_title="Quant Allocation OS", layout="wide")
PAGES = [
    st.Page("pages/0_summary.py", title="Executive summary", default=True),
    st.Page("pages/1_universe.py", title="Universe & data quality"),
    st.Page("pages/2_risk.py", title="Robust risk"),
    st.Page("pages/3_regimes.py", title="HMM regimes"),
    st.Page("pages/4_allocation.py", title="Allocation comparator"),
    st.Page("pages/5_backtest.py", title="Backtest & robustness"),
    st.Page("pages/6_stress.py", title="Stress & Monte Carlo"),
]
nav = st.navigation(PAGES)
sidebar()
nav.run()
