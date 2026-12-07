"""Plotly figures for HRP (Spec 02 §8.1). Pure: data in, ``Figure`` out, no I/O.

Colors follow the entity, never its rank: each asset keeps one categorical hue
across every figure, assigned in the fixed order of the result's universe.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from scipy.cluster.hierarchy import dendrogram

from quant_os.core.constants import TRADING_DAYS
from quant_os.optimizers.hrp import HRPResult

# Validated categorical order (adjacent-pair CVD-safe on a light surface).
SERIES_COLORS: tuple[str, ...] = (
    "#257de0",  # blue
    "#f47230",  # orange
    "#00b894",  # aqua
    "#f2a600",  # yellow
    "#ee7fac",  # magenta
    "#008a17",  # green
    "#6a4ce2",  # violet
    "#ec4647",  # red
)
OTHER_COLOR = "#9c9c9c"
TEXT = "#191919"
TEXT_MUTED = "#666666"
GRID = "#e6e6e6"
SURFACE = "#ffffff"
FONT = "Inter, -apple-system, Segoe UI, Roboto, sans-serif"
# Diverging scale for correlations: cool pole, neutral gray midpoint, warm pole.
CORR_SCALE = [[0.0, "#1f5fae"], [0.5, "#f2f2f2"], [1.0, "#c23b3c"]]


def asset_colors(assets: Sequence[str]) -> dict[str, str]:
    """Fixed hue per asset by its position in ``assets``; beyond 8 assets -> gray."""
    return {
        a: SERIES_COLORS[i] if i < len(SERIES_COLORS) else OTHER_COLOR
        for i, a in enumerate(assets)
    }


def _layout(fig: go.Figure, title: str, height: int) -> go.Figure:
    fig.update_layout(
        title={
            "text": title,
            "x": 0.0,
            "xref": "paper",
            "xanchor": "left",
            "font": {"size": 16, "color": TEXT},
        },
        font={"family": FONT, "color": TEXT, "size": 12},
        paper_bgcolor=SURFACE,
        plot_bgcolor=SURFACE,
        height=height,
        margin={"l": 60, "r": 24, "t": 84, "b": 48},
        hoverlabel={"bgcolor": SURFACE, "font": {"family": FONT, "color": TEXT}},
    )
    fig.update_xaxes(showgrid=False, linecolor=GRID, tickfont={"color": TEXT_MUTED})
    fig.update_yaxes(gridcolor=GRID, zeroline=False, linecolor=GRID, tickfont={"color": TEXT_MUTED})
    return fig


def allocation_figure(result: HRPResult) -> go.Figure:
    """Dendrogram (quasi-diagonal leaf order) aligned over the HRP weight bars.

    Hover shows weight (4 decimals), annualized volatility and risk contribution.
    With a single eligible asset the dendrogram panel is left empty.
    """
    colors = asset_colors(result.assets)
    order = list(result.order)
    n = len(order)
    fig = make_subplots(
        rows=2, cols=1, shared_xaxes=True, row_heights=[0.38, 0.62], vertical_spacing=0.04
    )
    # Leaf i sits at x = 5 + 10 i in scipy's dendrogram coordinates.
    xs = [5.0 + 10.0 * i for i in range(n)]
    if n > 1:
        dn = dendrogram(result.linkage, no_plot=True, labels=list(result.eligible))
        # One trace per merge: N-1 small fixed items, not a time series.
        for icoord, dcoord in zip(dn["icoord"], dn["dcoord"], strict=True):
            fig.add_trace(
                go.Scatter(
                    x=icoord,
                    y=dcoord,
                    mode="lines",
                    line={"color": TEXT_MUTED, "width": 2},
                    hoverinfo="skip",
                    showlegend=False,
                ),
                row=1,
                col=1,
            )
        assert list(dn["ivl"]) == order  # same leaf order as the bisection used

    w = result.weight_map()
    rc = dict(zip(result.assets, result.risk_contributions.tolist(), strict=True))
    pos = {a: i for i, a in enumerate(result.eligible)}
    vol = {a: float(np.sqrt(TRADING_DAYS * result.covariance[pos[a], pos[a]])) for a in order}
    fig.add_trace(
        go.Bar(
            x=xs,
            y=[w[a] for a in order],
            width=6.0,
            marker={"color": [colors[a] for a in order], "line": {"width": 0}, "cornerradius": 4},
            text=[f"{w[a]:.2%}" for a in order],
            textposition="outside",
            textfont={"color": TEXT},
            customdata=[[a, vol[a], rc[a]] for a in order],
            hovertemplate=(
                "<b>%{customdata[0]}</b><br>Weight %{y:.4f}<br>"
                "Ann. vol %{customdata[1]:.2%}<br>Risk contribution %{customdata[2]:.2%}"
                "<extra></extra>"
            ),
            showlegend=False,
        ),
        row=2,
        col=1,
    )
    fig.update_xaxes(tickvals=xs, ticktext=order, row=2, col=1)
    fig.update_xaxes(showticklabels=False, row=1, col=1)
    fig.update_yaxes(title_text="Linkage distance", row=1, col=1, gridcolor=GRID)
    top = max(w.values()) if w else 1.0
    fig.update_yaxes(
        title_text="Weight", tickformat=".0%", range=[0, top * 1.18], row=2, col=1
    )
    params = result.params
    excluded = (
        "  ·  excluded: " + ", ".join(f"{a} ({r})" for a, r in result.excluded.items())
        if result.excluded
        else ""
    )
    title = (
        f"HRP allocation as of {result.as_of} "
        f"<span style='font-size:12px;color:{TEXT_MUTED}'>"
        f"{params['linkage_method']} linkage on {params['linkage_input']}, "
        f"{result.n_obs} obs{excluded}</span>"
    )
    return _layout(fig, title, 560)


def weights_history_figure(history: object) -> go.Figure:
    """Stacked area (sums to 100%) of HRP decision weights per rebalance date.

    ``history`` is an ``quant_os.api.HRPHistory`` (typed loosely to keep ``viz``
    free of the I/O layer).
    """
    dates = np.asarray(history.dates).astype("datetime64[D]").astype(str)  # type: ignore[attr-defined]
    assets: tuple[str, ...] = history.assets  # type: ignore[attr-defined]
    weights = np.asarray(history.weights)  # type: ignore[attr-defined]
    colors = asset_colors(assets)
    fig = go.Figure()
    # One trace per asset: a handful of series, not a loop over dates.
    for j, a in enumerate(assets):
        fig.add_trace(
            go.Scatter(
                x=dates,
                y=weights[:, j],
                name=a,
                mode="lines",
                stackgroup="w",
                line={"width": 0.5, "color": SURFACE},
                fillcolor=colors[a],
                hovertemplate=f"{a} %{{y:.2%}}<extra></extra>",
            )
        )
    fig.update_layout(
        hovermode="x unified",
        legend={"orientation": "h", "y": 1.02, "yanchor": "bottom", "x": 0, "traceorder": "normal"},
    )
    fig.update_yaxes(title_text="Weight", tickformat=".0%", range=[0, 1])
    fig.update_xaxes(title_text="Decision date (month-end; executed next session)")
    title = (
        f"HRP weights through time "
        f"<span style='font-size:12px;color:{TEXT_MUTED}'>{len(dates)} monthly rebalances</span>"
    )
    return _layout(fig, title, 480)


def correlation_figure(result: HRPResult) -> go.Figure:
    """Correlation heatmap in original vs quasi-diagonal order (what stage 2 does)."""
    original = [a for a in result.assets if a in result.eligible]
    pos = {a: i for i, a in enumerate(result.eligible)}
    fig = make_subplots(
        rows=1,
        cols=2,
        subplot_titles=("Original order", "Quasi-diagonal (HRP) order"),
        horizontal_spacing=0.12,
    )
    for col, labels in ((1, original), (2, list(result.order))):
        idx = [pos[a] for a in labels]
        z = result.correlation[np.ix_(idx, idx)]
        fig.add_trace(
            go.Heatmap(
                z=z,
                x=labels,
                y=labels,
                zmin=-1,
                zmax=1,
                zmid=0,
                colorscale=CORR_SCALE,
                xgap=2,
                ygap=2,
                text=np.round(z, 2),
                texttemplate="%{text:.2f}",
                textfont={"color": TEXT, "size": 11},
                hovertemplate="%{y} / %{x}: ρ = %{z:.4f}<extra></extra>",
                showscale=col == 2,
                colorbar={"title": "ρ", "thickness": 12},
            ),
            row=1,
            col=col,
        )
        fig.update_yaxes(autorange="reversed", row=1, col=col, showgrid=False)
    title = (
        f"Correlation of daily simple returns "
        f"<span style='font-size:12px;color:{TEXT_MUTED}'>{result.n_obs} obs to {result.as_of}</span>"
    )
    return _layout(fig, title, 440)
