"""Shared Streamlit helpers of the dashboard: cached loaders, sidebar, weights editor, banners.

Layout and widgets only (Spec 12 §2): every number comes from ``quant_os.api.dashboard``
(artifacts) or ``quant_os.viz.summary`` (pure functions). Set ``QOS_REPORTS_DIR`` to point the
app at another ``reports/`` tree (used by the tests); the app never reads ``.env``.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import polars as pl
import streamlit as st

from quant_os.api.dashboard import (
    BUILD_ORDER,
    REGISTRY,
    ArtifactIndex,
    CacheVersionError,
    load_backtest,
    load_fast_lane,
    load_tables,
)
from quant_os.viz.summary import FastLaneInputs, csv_bytes, validate_weights

COST_TIERS = (5, 10, 20)


def reports_dir() -> Path:
    return Path(os.environ.get("QOS_REPORTS_DIR", "reports"))


def index() -> ArtifactIndex:
    return ArtifactIndex.scan(reports_dir())


def _signature(idx: ArtifactIndex) -> str:
    return "|".join(f"{a.key}:{a.mtime}:{a.size}" for a in idx.artifacts.values()) + "|" + ",".join(
        f"{k}:{p}" for k, p in sorted(idx.stress_caches.items()))


@st.cache_data(show_spinner=False)
def _tables(rdir: str, keys: tuple[str, ...], sig: str) -> dict[str, pl.DataFrame]:  # noqa: ARG001 - sig keys the cache
    return load_tables(ArtifactIndex.scan(Path(rdir)), keys)


@st.cache_resource(show_spinner="Loading the fast-lane cache…")
def _fast_lane(rdir: str, as_of: str, sig: str) -> FastLaneInputs:  # noqa: ARG001
    return load_fast_lane(ArtifactIndex.scan(Path(rdir)), as_of)


@st.cache_data(show_spinner=False)
def _backtest(rdir: str, as_of: str, kind: str, sig: str) -> pl.DataFrame:  # noqa: ARG001
    return load_backtest(ArtifactIndex.scan(Path(rdir)), as_of, kind)  # type: ignore[arg-type]


def tables(page: int) -> dict[str, pl.DataFrame]:
    """The registered tables used by ``page`` (present and schema-valid ones)."""
    idx = index()
    keys = tuple(s.key for s in REGISTRY if page in s.pages)
    return _tables(str(idx.reports_dir), keys, _signature(idx))


def fast_lane() -> FastLaneInputs | None:
    """Fast-lane inputs for the sidebar ``as_of`` (None with a banner if unavailable, E3)."""
    idx = index()
    as_of = st.session_state.get("as_of") or (idx.as_of_options[0] if idx.as_of_options else None)
    if as_of is None:
        st.info("Fast lane unavailable: no dashboard cache. Run `" + BUILD_ORDER[-1] + "`.")
        return None
    try:
        return _fast_lane(str(idx.reports_dir), as_of, _signature(idx))
    except (CacheVersionError, FileNotFoundError, KeyError) as exc:
        st.warning(f"Fast lane disabled: {exc}")
        return None


def backtest(kind: str = "daily") -> pl.DataFrame | None:
    idx = index()
    as_of = st.session_state.get("as_of") or (idx.as_of_options[0] if idx.as_of_options else None)
    if as_of is None:
        return None
    try:
        return _backtest(str(idx.reports_dir), as_of, kind, _signature(idx))
    except FileNotFoundError as exc:
        st.warning(str(exc))
        return None


def sidebar() -> None:
    """Global controls (Spec 12 §3): ``as_of``, portfolio, cost tier."""
    idx = index()
    with st.sidebar:
        st.markdown("### Quant Allocation OS")
        opts = idx.as_of_options or ["—"]
        st.selectbox("Artifacts as of", opts, key="as_of")
        heads = ["60/40", "w_eq", "EW", "(a) ERC policy", "(b) Σ_mix ERC policy", "(c) blend ERC policy",
                 "(d) Σ_mix+VT MV(BL eq) policy", "(e) BL tilt MV(BL tilt) policy"]
        st.selectbox("Headline portfolio", heads, key="portfolio")
        st.selectbox("Cost level (bp per side)", COST_TIERS, index=1, key="cost_bps")
        stale = idx.stale()
        if stale:
            st.warning("Stale artifacts: " + ", ".join(sorted(stale)))


def require(page: int) -> bool:
    """Banner and False when a required artifact of ``page`` is missing (E1)."""
    idx = index()
    miss = idx.missing_for(page)
    if not miss:
        return True
    st.error("This page needs artifacts that are not on disk.")
    for a in miss:  # registered artifacts (non-temporal)
        st.code(f"# {a.path.name}\n{a.producer}", language="bash")
    return False


def download(df: pl.DataFrame, name: str, source: str, **filters: Any) -> None:
    meta = {"as_of": str(st.session_state.get("as_of", "")), "source": source,
            **{k: str(v) for k, v in filters.items()}}
    st.download_button(f"Download CSV ({name})", csv_bytes(df, meta), file_name=f"{name}.csv", mime="text/csv",
                       key=f"dl_{name}")


def source(*artifacts: str) -> None:
    with st.expander("Source"):
        st.markdown("Artifacts: " + ", ".join(f"`{a}`" for a in artifacts))


def weights_editor(fl: FastLaneInputs, key: str) -> Any:
    """Start from a cached portfolio, optionally edit; returns validated weights or None (E5)."""
    names = list(fl.portfolios)
    base = st.selectbox("Start from portfolio", names, index=names.index("60/40") if "60/40" in names else 0,
                        key=f"{key}_base")
    df = pl.DataFrame({"asset": list(fl.assets), "weight": [float(x) for x in fl.portfolios[base]]})
    edit = st.checkbox("Edit weights", key=f"{key}_edit")
    norm = False
    if edit:
        edited = st.data_editor(df.to_pandas(), key=f"{key}_editor", hide_index=True, disabled=["asset"])
        df = pl.from_pandas(edited)
        norm = st.checkbox("Normalize to sum 1", value=True, key=f"{key}_norm")
    try:
        return validate_weights(df["weight"].to_list(), len(fl.assets), normalize=norm)
    except ValueError as exc:
        st.error(f"Invalid weights: {exc}")
        return None


def fmt_pct(df: pl.DataFrame, cols: list[str]) -> pl.DataFrame:
    return df.with_columns([(pl.col(c) * 100).round(2).alias(f"{c} %") for c in cols if c in df.columns]).drop(
        [c for c in cols if c in df.columns])
