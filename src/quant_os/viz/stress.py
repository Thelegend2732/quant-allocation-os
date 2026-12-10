"""Plotly figures for the Spec 09 stress / Monte Carlo report (§13). Pure: data in, ``go.Figure`` out."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from quant_os.viz.hrp import OTHER_COLOR, SERIES_COLORS, TEXT_MUTED, _layout

NEG, POS = "#c23b3c", SERIES_COLORS[0]


def _x(d: np.ndarray) -> list[Any]:
    return np.asarray(d).astype("datetime64[D]").astype(object).tolist()


def _color(i: int) -> str:
    return SERIES_COLORS[i] if i < len(SERIES_COLORS) else OTHER_COLOR


def episode_heatmap(values: np.ndarray, portfolios: Sequence[str], episodes: Sequence[str], title: str
                    ) -> go.Figure:
    """Portfolio × episode heatmap of buy-and-hold cumulative returns (diverging around 0)."""
    v = np.asarray(values, dtype=np.float64)
    lim = float(np.nanmax(np.abs(v))) or 1.0
    fig = go.Figure(go.Heatmap(z=v, x=list(episodes), y=list(portfolios), zmin=-lim, zmax=lim, zmid=0.0,
                               colorscale=[[0, NEG], [0.5, "#f5f5f5"], [1, POS]],
                               text=[[f"{x:.1%}" for x in row] for row in v], texttemplate="%{text}",
                               hovertemplate="%{y}<br>%{x}: %{z:.2%}<extra></extra>", colorbar={"tickformat": ".0%"}))
    fig.update_yaxes(autorange="reversed")
    return _layout(fig, title, 120 + 34 * len(portfolios))


def episode_paths(paths: Mapping[str, np.ndarray], title: str) -> go.Figure:
    """Buy-and-hold value paths of the headline portfolios through one episode."""
    fig = go.Figure()
    for i, (name, v) in enumerate(paths.items()):  # ≤ 8 portfolios (non-temporal)
        fig.add_trace(go.Scatter(x=np.arange(v.shape[0]), y=v - 1.0, name=name, mode="lines",
                                 line={"color": _color(i), "width": 1.6}))
    fig.update_layout(xaxis_title="sessions after the peak", yaxis_title="cumulative return", yaxis_tickformat=".0%")
    return _layout(fig, title, 380)


def contribution_bars(contrib: Mapping[str, np.ndarray], assets: Sequence[str], title: str) -> go.Figure:
    """Stacked asset contributions to the episode return, per portfolio."""
    names = list(contrib)
    c = np.vstack([contrib[n] for n in names])
    fig = go.Figure()
    for j, a in enumerate(assets):  # ≤ 14 assets (non-temporal)
        if np.allclose(c[:, j], 0.0):
            continue
        fig.add_trace(go.Bar(x=names, y=c[:, j], name=a, marker_color=_color(j)))
    fig.update_layout(barmode="relative", yaxis_tickformat=".0%", yaxis_title="contribution")
    return _layout(fig, title, 420)


def shock_heatmap(values: np.ndarray, portfolios: Sequence[str], shocks: Sequence[str], title: str) -> go.Figure:
    return episode_heatmap(values, portfolios, shocks, title)


def term_structure(rows: Sequence[Mapping[str, Any]], portfolio: str, alpha: float, title: str) -> go.Figure:
    """ES term structure ``h ∈ H`` by kernel / reference for one portfolio (± 2 MC s.e.)."""
    fig = go.Figure()
    sel = [r for r in rows if r["portfolio"] == portfolio and r["alpha"] == alpha]
    models = list(dict.fromkeys(r["model"] for r in sel))
    for i, m in enumerate(models):  # ≤ 12 models (non-temporal)
        pts = sorted((r for r in sel if r["model"] == m), key=lambda r: r["h"])
        se = [2 * (r.get("es_se") or 0.0) for r in pts]
        fig.add_trace(go.Scatter(x=[r["h"] for r in pts], y=[r["es"] for r in pts], name=m, mode="lines+markers",
                                 error_y={"type": "data", "array": se, "visible": any(se)},
                                 line={"color": _color(i), "dash": "dot" if m.startswith("ref") else "solid"}))
    fig.update_layout(xaxis_title="horizon (sessions)", yaxis_title=f"ES {alpha:.0%}", yaxis_tickformat=".1%",
                      xaxis={"type": "log", "tickvals": [1, 10, 21, 63]})
    return _layout(fig, title, 420)


def fan_chart(sim_simple: np.ndarray, title: str) -> go.Figure:
    """Quantile fan of buy-and-hold portfolio cumulative return over the simulated horizon."""
    q = np.quantile(np.asarray(sim_simple), [0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99], axis=0)
    x = np.arange(1, q.shape[1] + 1)
    fig = go.Figure()
    for lo, hi, op in ((0, 6, 0.15), (1, 5, 0.25), (2, 4, 0.4)):  # three bands (non-temporal)
        fig.add_trace(go.Scatter(x=np.r_[x, x[::-1]], y=np.r_[q[hi], q[lo][::-1]], fill="toself", line={"width": 0},
                                 fillcolor=f"rgba(42,111,151,{op})", showlegend=False, hoverinfo="skip"))
    fig.add_trace(go.Scatter(x=x, y=q[3], name="median", line={"color": POS}))
    fig.update_layout(xaxis_title="sessions", yaxis_title="cumulative return (1–99 %, 5–95 %, 25–75 %)",
                      yaxis_tickformat=".0%")
    return _layout(fig, title, 380)


def regime_mix_figure(states: np.ndarray, labels: Sequence[str], title: str) -> go.Figure:
    """Share of paths in each regime per simulated month."""
    s = np.asarray(states)
    k = len(labels)
    share = np.stack([(s == j).mean(axis=0) for j in range(k)])  # K regimes (non-temporal)
    fig = go.Figure([go.Bar(x=[f"month {m + 1}" for m in range(s.shape[1])], y=share[j], name=labels[j],
                            marker_color=_color(j)) for j in range(k)])
    fig.update_layout(barmode="stack", yaxis_tickformat=".0%", yaxis_title="share of paths")
    return _layout(fig, title, 320)


def exceedance_figure(dates: np.ndarray, loss: np.ndarray, var: np.ndarray, es: np.ndarray, title: str) -> go.Figure:
    """Realized losses vs forecast VaR / ES, exceedances marked."""
    exc = loss > var
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=_x(dates), y=loss, mode="markers", name="realized loss",
                             marker={"size": 3, "color": OTHER_COLOR}))
    fig.add_trace(go.Scatter(x=_x(dates), y=var, mode="lines", name="VaR", line={"color": POS, "width": 1}))
    fig.add_trace(go.Scatter(x=_x(dates), y=es, mode="lines", name="ES", line={"color": SERIES_COLORS[1], "width": 1}))
    fig.add_trace(go.Scatter(x=_x(dates[exc]), y=loss[exc], mode="markers", name="exceedance",
                             marker={"size": 5, "color": NEG}))
    fig.update_layout(yaxis_tickformat=".1%", yaxis_title="loss")
    return _layout(fig, title, 380)


def persistence_figure(dates: np.ndarray, pers: Mapping[str, np.ndarray], bound: float, title: str) -> go.Figure:
    fig = make_subplots(rows=1, cols=1)
    for i, (a, v) in enumerate(pers.items()):  # ≤ 14 assets (non-temporal)
        fig.add_trace(go.Scatter(x=_x(dates), y=v, name=a, line={"color": _color(i), "width": 1.2}))
    fig.add_hline(y=bound, line_dash="dash", line_color=TEXT_MUTED, annotation_text="π_max")
    fig.update_layout(yaxis_title="π = α + γ/2 + β")
    return _layout(fig, title, 340)
