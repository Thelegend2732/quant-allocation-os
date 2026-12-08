"""Plotly figures for the Black-Litterman / mean-variance report (Spec 07 §12.2).

Pure: data in, ``go.Figure`` out, no I/O. Assets keep the group shading of
``viz.optimizers``; return models keep one hue each across figures.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from quant_os.core.constants import TRADING_DAYS
from quant_os.optimizers.mean_variance import MVFrontier
from quant_os.optimizers.return_model import BLPosterior
from quant_os.viz.hrp import OTHER_COLOR, SERIES_COLORS, TEXT_MUTED, _layout

PRIOR_COLOR = OTHER_COLOR
POSTERIOR_COLOR = SERIES_COLORS[0]


def model_colors(names: Sequence[str]) -> dict[str, str]:
    """Fixed hue per return model / series name (order of first appearance)."""
    return {n: SERIES_COLORS[i % len(SERIES_COLORS)] for i, n in enumerate(names)}


def prior_posterior_figure(bl: BLPosterior) -> go.Figure:
    """Π vs μ_BL (annualized excess) with ±1.96·s.e.(μ_BL) error bars (Spec 07 §12.2)."""
    a = list(bl.assets)
    fig = go.Figure()
    fig.add_bar(x=a, y=bl.pi_ann, name="Equilibrium Π", marker_color=PRIOR_COLOR,
                hovertemplate="%{x}: %{y:.2%}<extra>Π</extra>")
    fig.add_bar(x=a, y=bl.mu_bl_ann, name="Posterior μ_BL", marker_color=POSTERIOR_COLOR,
                error_y={"type": "data", "array": 1.96 * bl.se_ann, "color": TEXT_MUTED,
                         "thickness": 1, "width": 3},
                hovertemplate="%{x}: %{y:.2%}<extra>μ_BL</extra>")
    fig.update_layout(barmode="group", legend={"orientation": "h", "y": 1.08, "x": 0})
    fig.update_yaxes(tickformat=".1%", title="annualized excess return")
    return _layout(fig, f"Prior vs posterior expected excess returns ({bl.as_of}, "
                        f"K = {bl.k} views, δ = {bl.delta:g}, τ = {bl.tau:g})", 460)


def view_impact_figure(bl: BLPosterior) -> go.Figure:
    """Exact per-view split of μ_BL − Π per asset (stacked, annualized)."""
    a = list(bl.assets)
    names = [r.name for r in bl.views]
    colors = model_colors(names)
    fig = go.Figure()
    for k, n in enumerate(names):  # K views (fixed, small)
        fig.add_bar(x=a, y=bl.contributions[k] * TRADING_DAYS, name=n, marker_color=colors[n],
                    hovertemplate="%{x}: %{y:.3%}<extra>" + n + "</extra>")
    fig.add_scatter(x=a, y=(bl.mu_bl - bl.pi) * TRADING_DAYS, mode="markers", name="total μ_BL − Π",
                    marker={"symbol": "diamond", "size": 9, "color": "#191919"})
    fig.update_layout(barmode="relative", legend={"orientation": "h", "y": 1.08, "x": 0})
    fig.update_yaxes(tickformat=".2%", title="contribution to μ_BL − Π (ann.)")
    return _layout(fig, f"Impact of each view on expected returns (χ² = {bl.chi2:.3f}, "
                        f"p = {bl.chi2_pvalue:.3f})", 460)


def confidence_sweep_figure(sweeps: Mapping[str, Mapping[str, tuple[np.ndarray, np.ndarray]]]) -> go.Figure:
    """For each view alone: fraction of the 100 %-confidence tilt achieved vs Idzorek C.

    ``sweeps[view][series] = (C grid, tilt fraction)``; series are e.g. "unconstrained",
    "long_only", "policy". The unconstrained line is the identity (Spec 07 §6.5).
    """
    views = list(sweeps)
    series = list(dict.fromkeys(s for v in views for s in sweeps[v]))
    colors = model_colors(series)
    fig = make_subplots(rows=1, cols=max(1, len(views)), subplot_titles=views, shared_yaxes=True,
                        horizontal_spacing=0.04)
    for c, v in enumerate(views, start=1):  # views × series (small, fixed)
        for s in series:
            if s not in sweeps[v]:
                continue
            x, y = sweeps[v][s]
            fig.add_scatter(x=x, y=y, mode="lines+markers", name=s, legendgroup=s,
                            showlegend=c == 1, line={"color": colors[s],
                                                     "dash": "dot" if s == "unconstrained" else "solid"},
                            row=1, col=c)
        fig.update_xaxes(title="confidence C", tickformat=".0%", row=1, col=c)
    fig.update_yaxes(title="share of full tilt", tickformat=".0%", row=1, col=1)
    fig.update_layout(legend={"orientation": "h", "y": 1.12, "x": 0})
    return _layout(fig, "Idzorek confidence vs achieved tilt (one view at a time)", 420)


def prior_comparison_figure(priors: Mapping[str, BLPosterior]) -> go.Figure:
    """Π and implied Sharpe per asset under each equilibrium-weights source."""
    names = list(priors)
    colors = model_colors(names)
    first = priors[names[0]]
    a = list(first.assets)
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.08,
                        subplot_titles=("Implied excess return Π (ann.)", "Implied Sharpe ratio Π/σ (ann.)"))
    for n in names:  # ≤ 4 sources
        bl = priors[n]
        vol = np.sqrt(np.diag(bl.sigma) * TRADING_DAYS)
        fig.add_bar(x=a, y=bl.pi_ann, name=n, marker_color=colors[n], legendgroup=n, row=1, col=1)
        fig.add_bar(x=a, y=bl.pi_ann / vol, name=n, marker_color=colors[n], legendgroup=n,
                    showlegend=False, row=2, col=1)
    fig.update_layout(barmode="group", legend={"orientation": "h", "y": 1.1, "x": 0})
    fig.update_yaxes(tickformat=".1%", row=1, col=1)
    fig.update_yaxes(tickformat=".2f", row=2, col=1)
    return _layout(fig, "Equilibrium prior under four choices of w_eq", 620)


def mv_frontier_figure(frontiers: Mapping[str, MVFrontier],
                       points: Mapping[str, tuple[float, float]] | None = None) -> go.Figure:
    """Mean-variance frontiers (vol, excess, annualized), tangency points and allocator dots."""
    names = list(frontiers)
    colors = model_colors(names)
    fig = go.Figure()
    for n in names:  # ≤ 4 frontiers
        f = frontiers[n]
        fig.add_scatter(x=f.vol_ann, y=f.excess_ann, mode="lines", name=n, line={"color": colors[n]},
                        hovertemplate="vol %{x:.2%}, excess %{y:.2%}<extra>" + n + "</extra>")
        if f.tangency_point is not None:
            v, e, s = f.tangency_point
            fig.add_scatter(x=[v], y=[e], mode="markers", name=f"{n}: max-Sharpe ({s:.2f})",
                            marker={"symbol": "star", "size": 13, "color": colors[n]}, showlegend=True)
    if points:
        fig.add_scatter(x=[p[0] for p in points.values()], y=[p[1] for p in points.values()],
                        mode="markers+text", text=list(points), textposition="top center",
                        name="allocations (BL view)", marker={"size": 8, "color": "#191919"})
    fig.update_xaxes(title="ex-ante volatility (ann.)", tickformat=".1%")
    fig.update_yaxes(title="expected excess return (ann.)", tickformat=".1%")
    fig.update_layout(legend={"orientation": "h", "y": -0.18, "x": 0})
    return _layout(fig, "Mean-variance frontiers (long_only)", 560)


def view_consistency_figure(dates: np.ndarray, pvalues: np.ndarray, n_views: np.ndarray) -> go.Figure:
    """χ² p-value of the active views over time (Theil / Fusai-Meucci) and active view count."""
    x = np.asarray(dates).astype("datetime64[D]").astype(str)
    fig = make_subplots(specs=[[{"secondary_y": True}]])
    fig.add_scatter(x=x, y=pvalues, mode="lines", name="χ² p-value", line={"color": POSTERIOR_COLOR})
    fig.add_scatter(x=x, y=n_views, mode="lines", name="active views", line={"color": PRIOR_COLOR,
                                                                              "shape": "hv"},
                    secondary_y=True)
    fig.add_hline(y=0.05, line_dash="dash", line_color=SERIES_COLORS[7])
    fig.update_yaxes(title="p-value", range=[0, 1.02], secondary_y=False)
    fig.update_yaxes(title="views", secondary_y=True, rangemode="tozero")
    return _layout(fig, "Consistency of the signal views with equilibrium (p < 0.05 below the line)", 380)


def stability_figure(stats: Mapping[str, Mapping[str, float]], metrics: Sequence[tuple[str, str, str]]) -> go.Figure:
    """Bar panels comparing stability metrics across model × preset (Michaud effect).

    ``stats[label][metric]``; ``metrics`` = (key, title, tickformat).
    """
    labels = list(stats)
    colors = model_colors(labels)
    fig = make_subplots(rows=1, cols=len(metrics), subplot_titles=[m[1] for m in metrics],
                        horizontal_spacing=0.06)
    for c, (key, _, fmt) in enumerate(metrics, start=1):  # a few metrics
        fig.add_bar(x=labels, y=[stats[lab][key] for lab in labels],
                    marker_color=[colors[lab] for lab in labels], showlegend=False, row=1, col=c)
        fig.update_yaxes(tickformat=fmt, row=1, col=c)
        fig.update_xaxes(tickangle=-35, row=1, col=c)
    return _layout(fig, "Stability of mean-variance allocations by return model", 460)
