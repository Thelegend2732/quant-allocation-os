"""Plotly figures for the Phase 5 performance report (Spec 10 §11). Pure: data in, ``go.Figure`` out.

Series are passed as ``label → (dates, values)``; labels in ``visible`` are drawn, the rest start
hidden (``legendonly``) and can be toggled from the legend.
"""

from __future__ import annotations

import datetime as dt
from collections.abc import Collection, Mapping, Sequence
from typing import Any

import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from quant_os.viz.hrp import OTHER_COLOR, SERIES_COLORS, TEXT_MUTED, _layout
from quant_os.viz.regimes import STATE_COLORS

Series = Mapping[str, tuple[np.ndarray, np.ndarray]]
EPISODE_FILL = "rgba(194,59,60,0.07)"


def _color(i: int) -> str:
    return SERIES_COLORS[i % len(SERIES_COLORS)] if i < 2 * len(SERIES_COLORS) else OTHER_COLOR


def _dash(i: int) -> str:
    return "solid" if i < len(SERIES_COLORS) else "dot"


def _x(d: np.ndarray) -> list[Any]:
    return np.asarray(d).astype("datetime64[D]").astype(object).tolist()


def _shade(fig: go.Figure, episodes: Mapping[str, tuple[dt.date, dt.date]] | None, rows: Sequence[int],
           span: tuple[dt.date, dt.date] | None = None) -> None:
    """Shade episode windows (clipped to ``span``); the label only on the first row."""
    for name, (lo, hi) in (episodes or {}).items():  # four fixed windows (non-temporal)
        if span is not None:
            if hi < span[0] or lo > span[1]:
                continue
            lo, hi = max(lo, span[0]), min(hi, span[1])
        for row in rows:
            label = {"annotation_text": name, "annotation_position": "top left",
                     "annotation_font": {"size": 10, "color": TEXT_MUTED}} if row == rows[0] else {}
            fig.add_vrect(x0=lo, x1=hi, fillcolor=EPISODE_FILL, line_width=0, row=row, col=1, **label)


def wealth_drawdown_figure(wealth: Series, drawdowns: Series, visible: Collection[str], title: str,
                           episodes: Mapping[str, tuple[dt.date, dt.date]] | None = None) -> go.Figure:
    """Cumulative wealth (log scale) over the underwater curve, same strategies and colours."""
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.05, row_heights=[0.62, 0.38],
                        subplot_titles=("Wealth (log scale, net of costs)", "Drawdown"))
    for i, (name, (d, v)) in enumerate(wealth.items()):  # strategies (≈ 40, non-temporal)
        vis = True if name in visible else "legendonly"
        line = {"color": _color(i), "width": 1.4, "dash": _dash(i)}
        fig.add_scatter(x=_x(d), y=v, name=name, legendgroup=name, visible=vis, line=line, row=1, col=1,
                        hovertemplate="%{x|%Y-%m-%d}<br>%{y:.3f}<extra>" + name + "</extra>")
        dd = drawdowns[name][1]
        fig.add_scatter(x=_x(d), y=-dd, name=name, legendgroup=name, showlegend=False, visible=vis, line=line,
                        row=2, col=1, hovertemplate="%{x|%Y-%m-%d}<br>%{y:.1%}<extra>" + name + "</extra>")
    fig.update_yaxes(type="log", row=1, col=1)
    fig.update_yaxes(tickformat=".0%", row=2, col=1)
    starts = [np.asarray(d).astype("datetime64[D]")[0] for d, _ in wealth.values()]
    ends = [np.asarray(d).astype("datetime64[D]")[-1] for d, _ in wealth.values()]
    span = (min(starts).astype(dt.date), max(ends).astype(dt.date)) if starts else None
    _shade(fig, episodes, (1, 2), span)
    return _layout(fig, title, 760)


def rolling_figure(sharpe: Series, vol: Series, visible: Collection[str], title: str) -> go.Figure:
    """36-month rolling Sharpe and annualized volatility."""
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.06,
                        subplot_titles=("Rolling 36-month Sharpe (vs DTB3)", "Rolling 36-month volatility"))
    for i, (name, (d, s)) in enumerate(sharpe.items()):  # strategies (non-temporal)
        vis = True if name in visible else "legendonly"
        line = {"color": _color(i), "width": 1.3, "dash": _dash(i)}
        fig.add_scatter(x=_x(d), y=s, name=name, legendgroup=name, visible=vis, line=line, row=1, col=1)
        fig.add_scatter(x=_x(d), y=vol[name][1], name=name, legendgroup=name, showlegend=False, visible=vis,
                        line=line, row=2, col=1)
    fig.add_hline(y=0, line={"color": TEXT_MUTED, "width": 0.6}, row=1, col=1)
    fig.update_yaxes(tickformat=".0%", row=2, col=1)
    return _layout(fig, title, 680)


def cost_sensitivity_figure(grid_bps: Sequence[float], net_sharpe: Mapping[str, Sequence[float]],
                            turnover: Mapping[str, float], visible: Collection[str], title: str) -> go.Figure:
    """Net Sharpe vs linear cost per side, and mean monthly turnover."""
    fig = make_subplots(rows=1, cols=2, column_widths=[0.6, 0.4], horizontal_spacing=0.12,
                        subplot_titles=("Net Sharpe vs cost (bp per side)", "Mean monthly one-way turnover"))
    names = list(net_sharpe)
    for i, name in enumerate(names):  # strategies (non-temporal)
        vis = True if name in visible else "legendonly"
        fig.add_scatter(x=list(grid_bps), y=list(net_sharpe[name]), name=name, legendgroup=name, visible=vis,
                        mode="lines+markers", line={"color": _color(i), "dash": _dash(i)}, row=1, col=1)
    order = sorted(names, key=lambda k: turnover[k])
    fig.add_bar(y=order, x=[turnover[k] for k in order], orientation="h", marker_color=SERIES_COLORS[0],
                showlegend=False, row=1, col=2, hovertemplate="%{y}: %{x:.2%}<extra></extra>")
    fig.update_xaxes(tickformat=".1%", row=1, col=2)
    fig.update_yaxes(tickfont={"size": 9}, row=1, col=2)
    return _layout(fig, title, max(520, 16 * len(names) + 160))


def forest_figure(rows: Sequence[Mapping[str, Any]], title: str) -> go.Figure:
    """ΔSharpe vs baseline with 95 % bootstrap CI; filled markers = significant after Holm."""
    names = [r["strategy"] for r in rows]
    fig = go.Figure()
    sig = [bool(r.get("significant_holm")) for r in rows]
    fig.add_scatter(
        x=[r["delta_sr"] for r in rows], y=names, mode="markers",
        error_x={"type": "data", "symmetric": False, "array": [r["ci_high"] - r["delta_sr"] for r in rows],
                 "arrayminus": [r["delta_sr"] - r["ci_low"] for r in rows], "color": TEXT_MUTED, "thickness": 1},
        marker={"color": [SERIES_COLORS[7] if s else SERIES_COLORS[0] for s in sig], "size": 8,
                "symbol": ["circle" if s else "circle-open" for s in sig]},
        customdata=np.column_stack([[r["p_value"] for r in rows], [r.get("p_holm", np.nan) for r in rows]]),
        hovertemplate="%{y}<br>ΔSR %{x:.3f}<br>p %{customdata[0]:.3f} · Holm %{customdata[1]:.3f}<extra></extra>",
        showlegend=False)
    fig.add_vline(x=0, line={"color": TEXT_MUTED, "width": 0.8})
    fig.update_xaxes(title_text="ΔSharpe (annualized, net 10 bp)")
    fig.update_yaxes(autorange="reversed", tickfont={"size": 10})
    return _layout(fig, title, max(420, 22 * len(rows) + 140))


def regime_performance_figure(table: Sequence[Mapping[str, Any]], strategies: Sequence[str],
                              names: Sequence[str], title: str) -> go.Figure:
    """Per PIT regime: arithmetic annualized return, volatility and MDD of chained regime months."""
    metrics = (("mean_ann_arith", "Return (ann., arithmetic)"), ("vol", "Volatility"),
               ("mdd_chained", "Max drawdown (chained months)"))
    fig = make_subplots(rows=1, cols=3, subplot_titles=[m[1] for m in metrics], horizontal_spacing=0.06)
    lookup = {(r["strategy"], r["regime"]): r for r in table}
    for k, reg in enumerate(names):  # K = 3 regimes (non-temporal)
        for c, (key, _) in enumerate(metrics, start=1):  # three panels
            y = [lookup.get((s, reg), {}).get(key, np.nan) for s in strategies]
            n = [lookup.get((s, reg), {}).get("months", 0) for s in strategies]
            fig.add_bar(x=list(strategies), y=y, name=reg, legendgroup=reg, showlegend=c == 1,
                        marker_color=STATE_COLORS[k], customdata=n, row=1, col=c,
                        hovertemplate="%{x}<br>%{y:.2%} (%{customdata} months)<extra>" + reg + "</extra>")
    fig.update_layout(barmode="group")
    fig.update_yaxes(tickformat=".0%")
    fig.update_xaxes(tickangle=-40, tickfont={"size": 9})
    return _layout(fig, title, 560)


def episode_figure(table: Sequence[Mapping[str, Any]], strategies: Sequence[str], episodes: Sequence[str],
                   title: str) -> go.Figure:
    """Cumulative return and max drawdown per historical episode."""
    fig = make_subplots(rows=1, cols=2, subplot_titles=("Cumulative return", "Max drawdown"),
                        horizontal_spacing=0.08)
    lookup = {(r["strategy"], r["episode"]): r for r in table}
    for i, s in enumerate(strategies):  # strategies (non-temporal)
        for c, key in enumerate(("cum_return", "mdd"), start=1):
            y = [lookup.get((s, e), {}).get(key, np.nan) for e in episodes]
            fig.add_bar(x=list(episodes), y=[-v if key == "mdd" else v for v in y], name=s, legendgroup=s,
                        showlegend=c == 1, marker_color=_color(i), row=1, col=c,
                        hovertemplate="%{x}<br>%{y:.1%}<extra>" + s + "</extra>")
    fig.update_layout(barmode="group")
    fig.update_yaxes(tickformat=".0%")
    return _layout(fig, title, 520)


def calibration_figure(points: Mapping[str, tuple[np.ndarray, np.ndarray]], target: float | None,
                       title: str) -> go.Figure:
    """Ex-ante vs realized monthly volatility (45° line) and the log variance-forecast ratio."""
    fig = make_subplots(rows=1, cols=2, column_widths=[0.55, 0.45], horizontal_spacing=0.1,
                        subplot_titles=("Ex-ante vs realized vol (complete months)", "log(realized² / ex-ante²)"))
    hi = 0.0
    for i, (name, (ex, real)) in enumerate(points.items()):  # a handful of strategies
        fig.add_scatter(x=ex, y=real, mode="markers", name=name, legendgroup=name, row=1, col=1,
                        marker={"color": _color(i), "size": 5, "opacity": 0.6})
        fig.add_box(y=np.log(real**2 / ex**2), name=name, legendgroup=name, showlegend=False, row=1, col=2,
                    marker_color=_color(i), boxpoints=False)
        hi = max(hi, float(np.nanmax(real)), float(np.nanmax(ex)))
    fig.add_scatter(x=[0, hi], y=[0, hi], mode="lines", line={"color": TEXT_MUTED, "dash": "dash", "width": 1},
                    showlegend=False, row=1, col=1, hoverinfo="skip")
    if target is not None:
        fig.add_hline(y=target, line={"color": SERIES_COLORS[7], "dash": "dot", "width": 1}, row=1, col=1,
                      annotation_text=f"target {target:.0%}", annotation_position="bottom right")
    fig.add_hline(y=0, line={"color": TEXT_MUTED, "width": 0.6}, row=1, col=2)
    fig.update_xaxes(tickformat=".0%", title_text="ex-ante (annualized)", row=1, col=1)
    fig.update_yaxes(tickformat=".0%", title_text="realized (annualized)", row=1, col=1)
    fig.update_xaxes(tickangle=-30, tickfont={"size": 9}, row=1, col=2)
    return _layout(fig, title, 540)
