"""Plotly figures for the Phase 5 robustness report (Spec 11 §11). Pure: data in, ``go.Figure`` out.

Sharpe ratios are passed annualized. Large point clouds (12 870 splits) are subsampled
deterministically for display only; every statistic is computed on all splits upstream.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from quant_os.viz.hrp import OTHER_COLOR, SERIES_COLORS, TEXT_MUTED, _layout

MAX_POINTS = 3000
ACCENT, ACCENT2, NEG = SERIES_COLORS[0], SERIES_COLORS[1], "#c23b3c"


def _x(d: np.ndarray) -> list[Any]:
    return np.asarray(d).astype("datetime64[D]").astype(object).tolist()


def _thin(n: int) -> np.ndarray:
    return np.arange(n) if n <= MAX_POINTS else np.linspace(0, n - 1, MAX_POINTS).astype(np.int64)


def logit_figure(logits: np.ndarray, pbo: float, title: str) -> go.Figure:
    """Histogram of the CSCV logits ``λ_c``; mass at ``λ ≤ 0`` is the PBO."""
    fig = go.Figure()
    lo = np.asarray(logits)
    fig.add_trace(go.Histogram(x=lo[lo <= 0], name="λ ≤ 0 (overfit)", marker_color=NEG, opacity=0.8,
                               xbins={"size": 0.25}))
    fig.add_trace(go.Histogram(x=lo[lo > 0], name="λ > 0", marker_color=ACCENT, opacity=0.8, xbins={"size": 0.25}))
    fig.add_vline(x=0.0, line_dash="dash", line_color=TEXT_MUTED)
    fig.update_layout(barmode="overlay", xaxis_title="logit λ = ln(ω̄/(1−ω̄))", yaxis_title="splits")
    return _layout(fig, f"{title} — PBO = {pbo:.1%}", 360)


def degradation_figure(sr_is: np.ndarray, sr_oos: np.ndarray, slope: float, intercept: float,
                       title: str) -> go.Figure:
    """IS Sharpe of the selected trial vs its OOS Sharpe, with the OLS line (annualized)."""
    i = _thin(np.asarray(sr_is).size)
    fig = go.Figure(go.Scattergl(x=np.asarray(sr_is)[i], y=np.asarray(sr_oos)[i], mode="markers", name="split",
                                 marker={"size": 4, "color": ACCENT, "opacity": 0.35}))
    xs = np.linspace(float(np.min(sr_is)), float(np.max(sr_is)), 50)
    fig.add_trace(go.Scatter(x=xs, y=intercept + slope * xs, mode="lines", name=f"OLS slope {slope:+.2f}",
                             line={"color": NEG, "width": 2}))
    fig.add_hline(y=0.0, line_dash="dot", line_color=TEXT_MUTED)
    fig.update_layout(xaxis_title="Sharpe IS (selected)", yaxis_title="Sharpe OOS (selected)")
    return _layout(fig, title, 380)


def rank_selection_figure(spearman: np.ndarray, labels: Sequence[str], freq: np.ndarray) -> go.Figure:
    """Left: IS/OOS rank correlation across splits. Right: how often each trial wins in-sample."""
    fig = make_subplots(rows=1, cols=2, column_widths=[0.4, 0.6], horizontal_spacing=0.18,
                        subplot_titles=("Spearman IS vs OOS (all trials)", "IS winner frequency"))
    fig.add_trace(go.Histogram(x=spearman, marker_color=ACCENT, showlegend=False, nbinsx=40), row=1, col=1)
    order = np.argsort(freq)
    keep = order[np.asarray(freq)[order] > 0]
    fig.add_trace(go.Bar(x=np.asarray(freq)[keep], y=[labels[j] for j in keep], orientation="h",
                         marker_color=ACCENT2, showlegend=False), row=1, col=2)
    fig.update_xaxes(tickformat=".0%", row=1, col=2)
    return _layout(fig, "Rank stability and in-sample winners", 420)


def dominance_figure(sel_oos: np.ndarray, all_oos: np.ndarray) -> go.Figure:
    """ECDF of the OOS Sharpe of the IS winner vs a trial picked at random (Spec 11 §6.2)."""
    q = np.linspace(0, 1, 201)
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=np.quantile(sel_oos, q), y=q, mode="lines", name="IS winner",
                             line={"color": NEG, "width": 2}))
    fig.add_trace(go.Scatter(x=np.quantile(all_oos, q), y=q, mode="lines", name="random trial",
                             line={"color": ACCENT, "width": 2}))
    fig.update_layout(xaxis_title="OOS Sharpe (annualized)", yaxis_title="ECDF", yaxis_tickformat=".0%")
    return _layout(fig, "Stochastic dominance: does picking the IS winner beat picking at random?", 360)


def path_figure(dates: np.ndarray, log_wealth_q: np.ndarray, quantiles: Sequence[float],
                bench: Mapping[str, np.ndarray], path_sharpe: np.ndarray, bench_sr: Mapping[str, float]) -> go.Figure:
    """CPCV paths of the selection rule: wealth quantile fan and path Sharpe distribution."""
    fig = make_subplots(rows=1, cols=2, column_widths=[0.62, 0.38], horizontal_spacing=0.1,
                        subplot_titles=("Wealth of the selection rule across CPCV paths", "Path Sharpe"))
    x = _x(dates)
    w = np.exp(np.asarray(log_wealth_q))
    qs = list(quantiles)
    fig.add_trace(go.Scatter(x=x, y=w[0], line={"width": 0}, showlegend=False, hoverinfo="skip"), row=1, col=1)
    fig.add_trace(go.Scatter(x=x, y=w[-1], fill="tonexty", fillcolor="rgba(43,108,176,0.12)", line={"width": 0},
                             name=f"{qs[0]:.0%}–{qs[-1]:.0%}"), row=1, col=1)
    fig.add_trace(go.Scatter(x=x, y=w[1], line={"width": 0}, showlegend=False, hoverinfo="skip"), row=1, col=1)
    fig.add_trace(go.Scatter(x=x, y=w[-2], fill="tonexty", fillcolor="rgba(43,108,176,0.25)", line={"width": 0},
                             name=f"{qs[1]:.0%}–{qs[-2]:.0%}"), row=1, col=1)
    fig.add_trace(go.Scatter(x=x, y=w[len(qs) // 2], name="median path", line={"color": ACCENT, "width": 2}),
                  row=1, col=1)
    for i, (lab, v) in enumerate(bench.items()):  # a couple of benchmarks
        fig.add_trace(go.Scatter(x=x, y=v, name=lab, line={"color": SERIES_COLORS[(i + 2) % len(SERIES_COLORS)],
                                                             "width": 1.5, "dash": "dot"}), row=1, col=1)
    fig.add_trace(go.Histogram(x=path_sharpe, marker_color=ACCENT, showlegend=False, nbinsx=50), row=1, col=2)
    for i, (lab, v) in enumerate(bench_sr.items()):  # benchmarks
        fig.add_vline(x=v, line_dash="dash", line_color=SERIES_COLORS[(i + 2) % len(SERIES_COLORS)], row=1, col=2,
                      annotation_text=lab, annotation_font={"size": 10, "color": TEXT_MUTED})
    fig.update_yaxes(type="log", row=1, col=1)
    return _layout(fig, "CPCV paths (no switching cost)", 420)


def wfs_figure(dates: np.ndarray, wealth: Mapping[str, np.ndarray], choice_dates: np.ndarray,
               choice_labels: Sequence[str]) -> go.Figure:
    """Walk-forward selection: wealth vs benchmarks and the trial held at each decision."""
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, row_heights=[0.65, 0.35], vertical_spacing=0.06)
    x = _x(dates)
    for i, (lab, v) in enumerate(wealth.items()):  # a handful of series
        fig.add_trace(go.Scatter(x=x, y=v, name=lab, line={"color": SERIES_COLORS[i % len(SERIES_COLORS)],
                                                             "width": 2 if i == 0 else 1.3}), row=1, col=1)
    cats = list(dict.fromkeys(choice_labels))
    fig.add_trace(go.Scatter(x=_x(choice_dates), y=list(choice_labels), mode="markers", name="selected trial",
                             marker={"size": 6, "color": OTHER_COLOR}, showlegend=False), row=2, col=1)
    fig.update_yaxes(type="log", title_text="wealth (net)", row=1, col=1)
    fig.update_yaxes(categoryorder="array", categoryarray=cats, row=2, col=1)
    return _layout(fig, "Walk-forward selection (trailing 36 m net Sharpe)", 620)


def erosion_figure(labels: Sequence[str], components: Mapping[str, np.ndarray]) -> go.Figure:
    """Stacked Sharpe erosion per strategy: ``SR_gross − SR_net`` split into L, V, I."""
    fig = go.Figure()
    for i, (name, v) in enumerate(components.items()):  # three components
        fig.add_trace(go.Bar(y=list(labels), x=v, name=name, orientation="h",
                             marker_color=(ACCENT, ACCENT2, NEG)[i % 3]))
    fig.update_layout(barmode="stack", xaxis_title="Sharpe lost to the component (annualized)")
    return _layout(fig, "Cost erosion: gross → linear (L) → volatility slippage (V) → impact (I)",
                   max(360, 22 * len(labels) + 120))


def capacity_figure(aum: np.ndarray, sharpe: Mapping[str, np.ndarray], highlight: Sequence[str]) -> go.Figure:
    """Net Sharpe vs portfolio size under L + V + square-root impact."""
    fig = go.Figure()
    for i, (lab, v) in enumerate(sharpe.items()):  # strategies
        on = lab in highlight
        fig.add_trace(go.Scatter(x=aum, y=v, name=lab, mode="lines+markers",
                                 visible=True if on else "legendonly",
                                 line={"color": SERIES_COLORS[i % len(SERIES_COLORS)], "width": 2 if on else 1}))
    fig.update_xaxes(type="log", title_text="AUM (USD)")
    fig.update_yaxes(title_text="net Sharpe")
    return _layout(fig, "Capacity: net Sharpe vs AUM (L 10 bp + V κ=0.05 + I Y=0.5)", 420)


__all__ = [
    "capacity_figure",
    "degradation_figure",
    "dominance_figure",
    "erosion_figure",
    "logit_figure",
    "path_figure",
    "rank_selection_figure",
    "wfs_figure",
]
