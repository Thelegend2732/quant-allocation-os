"""Plotly figures for the data-quality report (Spec 03 §8). Pure: frames in, ``Figure`` out."""

from __future__ import annotations

import polars as pl
import plotly.graph_objects as go

from quant_os.viz.hrp import FONT, GRID, SURFACE, TEXT, TEXT_MUTED

# Sequential single-hue scale for coverage shares: light (low) -> dark (high).
COVERAGE_SCALE = [[0.0, "#f2f2f2"], [0.5, "#8cb8ec"], [1.0, "#1f5fae"]]
HEADER_FILL = "#f2f2f2"
MAX_TABLE_ROWS = 500


def _layout(fig: go.Figure, title: str, height: int) -> go.Figure:
    fig.update_layout(
        title={"text": title, "x": 0, "font": {"size": 16, "color": TEXT}},
        font={"family": FONT, "size": 12, "color": TEXT},
        paper_bgcolor=SURFACE,
        plot_bgcolor=SURFACE,
        margin={"l": 16, "r": 16, "t": 48, "b": 16},
        height=height,
    )
    return fig


def _fmt(series: pl.Series) -> list[str]:
    if series.dtype.is_float():
        return [("" if v is None else f"{v:.4g}") for v in series.to_list()]
    return ["" if v is None else str(v) for v in series.to_list()]


def table_figure(frame: pl.DataFrame, title: str, *, max_rows: int = MAX_TABLE_ROWS) -> go.Figure:
    """Plain table of ``frame`` (first ``max_rows`` rows; the CSV holds the rest)."""
    shown = frame.head(max_rows)
    if frame.width == 0:
        fig = go.Figure()
        fig.add_annotation(text="No data", showarrow=False, font={"color": TEXT_MUTED})
        fig.update_xaxes(visible=False)
        fig.update_yaxes(visible=False)
        return _layout(fig, title, 160)
    fig = go.Figure(
        go.Table(
            header={"values": list(shown.columns), "fill_color": HEADER_FILL, "align": "left",
                    "font": {"color": TEXT, "size": 12}, "line_color": GRID},
            cells={"values": [_fmt(shown[c]) for c in shown.columns], "align": "left",
                   "fill_color": SURFACE, "line_color": GRID, "font": {"color": TEXT, "size": 11}},
        )
    )
    suffix = f" (first {max_rows} of {frame.height})" if frame.height > max_rows else ""
    return _layout(fig, title + suffix, min(120 + 24 * max(shown.height, 1), 900))


def issues_summary_figure(issues: pl.DataFrame) -> go.Figure:
    """Issue counts by entity, check and severity."""
    if issues.height == 0:
        return table_figure(pl.DataFrame({"result": ["no data-quality issues logged"]}), "Data-quality issues")
    summary = (
        issues.group_by("entity_id", "check", "severity")
        .agg(pl.len().alias("count"), pl.col("date").min().alias("first_date"), pl.col("date").max().alias("last_date"))
        .sort("severity", "count", descending=[False, True])
    )
    return table_figure(summary, "Data-quality issues by entity and check")


def coverage_heatmap_figure(coverage: pl.DataFrame) -> go.Figure:
    """Entity x year share of NYSE sessions with a usable value (0-1)."""
    if coverage.height == 0:
        return table_figure(pl.DataFrame(), "Coverage by year")
    wide = (
        coverage.with_columns(pl.format("{} ({})", "entity_id", "kind").alias("label"))
        .pivot(on="year", index="label", values="share", sort_columns=True)
        .sort("label")
    )
    years = [c for c in wide.columns if c != "label"]
    z = wide.select(years).to_numpy()
    fig = go.Figure(
        go.Heatmap(
            z=z, x=years, y=wide["label"].to_list(), zmin=0, zmax=1, colorscale=COVERAGE_SCALE,
            colorbar={"title": "share", "tickformat": ".0%"},
            hovertemplate="%{y}<br>%{x}: %{z:.1%}<extra></extra>", xgap=1, ygap=1,
        )
    )
    fig.update_xaxes(type="category", showgrid=False)
    fig.update_yaxes(showgrid=False, autorange="reversed")
    return _layout(fig, "Coverage by year (share of NYSE sessions with a usable value)", 140 + 22 * wide.height)
