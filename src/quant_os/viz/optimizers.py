"""Plotly figures for the optimizer comparison (Spec 06 §11.2). Pure: data in, Figure out.

Inputs are ``AllocationResult`` / ``AllocationHistory`` objects keyed by
``(allocator, preset)``. Colors follow the entity: allocators keep one hue in every
figure; assets are shaded by asset group (equity blues, govt greens, credit oranges,
real assets violets) so 14 assets stay legible in stacked charts.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from quant_os.core.constants import TRADING_DAYS
from quant_os.optimizers.base import AllocationHistory, AllocationResult
from quant_os.viz.hrp import FONT, GRID, OTHER_COLOR, SERIES_COLORS, SURFACE, TEXT, TEXT_MUTED, _layout

Key = tuple[str, str]

GROUP_SHADES: dict[str, tuple[str, ...]] = {
    "equity": ("#0b3d91", "#257de0", "#6aa9ec", "#a9cdf5"),
    "govt": ("#00563b", "#008a17", "#3fb950", "#8fd694"),
    "credit": ("#b34700", "#f47230", "#f8a676"),
    "real_assets": ("#4b2aa8", "#6a4ce2", "#a593ef"),
}
POLICY_DASH = "dash"


def asset_shades(assets: Sequence[str], groups: Mapping[str, str]) -> dict[str, str]:
    """Hue by asset group, shade by position inside the group; unknown group → gray."""
    used: dict[str, int] = {}
    out: dict[str, str] = {}
    for a in assets:
        g = groups.get(a)
        shades = GROUP_SHADES.get(g or "", ())
        i = used.get(g or "", 0)
        out[a] = shades[i] if i < len(shades) else OTHER_COLOR
        used[g or ""] = i + 1
    return out


def allocator_colors(names: Sequence[str]) -> dict[str, str]:
    """Fixed hue per allocator; ``equal_weight``/``EW`` is the gray baseline."""
    out: dict[str, str] = {}
    i = 0
    for n in names:
        if n.lower() in ("ew", "equal_weight"):
            out[n] = OTHER_COLOR
            continue
        out[n] = SERIES_COLORS[i % len(SERIES_COLORS)]
        i += 1
    return out


def _methods(keys: Sequence[Key]) -> list[str]:
    return list(dict.fromkeys(k[0] for k in keys))


def _presets(keys: Sequence[Key]) -> list[str]:
    return list(dict.fromkeys(k[1] for k in keys))


def _dates(h: AllocationHistory) -> np.ndarray:
    return np.asarray(h.dates).astype("datetime64[D]").astype(str)


def weights_comparison_figure(results: Mapping[Key, AllocationResult],
                              groups: Mapping[str, str]) -> go.Figure:
    """Stacked weights per allocator, one panel per preset."""
    keys = list(results)
    methods, presets = _methods(keys), _presets(keys)
    assets = results[keys[0]].assets
    colors = asset_shades(assets, groups)
    fig = make_subplots(rows=1, cols=len(presets), shared_yaxes=True,
                        subplot_titles=[f"Preset: {p}" for p in presets], horizontal_spacing=0.04)
    for j, a in enumerate(assets):  # 14 assets × ≤ 2 presets (fixed items)
        for c, p in enumerate(presets, start=1):
            ms = [m for m in methods if (m, p) in results]
            fig.add_trace(go.Bar(
                x=ms, y=[results[(m, p)].weights[j] for m in ms], name=a, legendgroup=a,
                showlegend=c == 1, marker={"color": colors[a], "line": {"color": SURFACE, "width": 0.5}},
                hovertemplate=f"<b>{a}</b> · %{{x}}<br>Weight %{{y:.4f}}<extra></extra>"),
                row=1, col=c)
    fig.update_layout(barmode="stack", legend={"orientation": "h", "y": -0.18, "x": 0})
    fig.update_yaxes(tickformat=".0%", range=[0, 1], title_text="Weight", col=1)
    d = results[keys[0]].as_of
    return _layout(fig, f"Current allocation by optimizer "
                        f"<span style='font-size:12px;color:{TEXT_MUTED}'>decision {d}</span>", 520)


def risk_decomposition_figure(results: Mapping[Key, AllocationResult], groups: Mapping[str, str],
                              preset: str) -> go.Figure:
    """Per allocator: weights, variance contributions and ES99 contributions (100% stacks)."""
    ms = [m for m in _methods(list(results)) if (m, preset) in results]
    first = results[(ms[0], preset)]
    assets = first.assets
    colors = asset_shades(assets, groups)
    panels = (("Weight", lambda r: r.weights),
              ("Variance contribution", lambda r: r.risk_contributions),
              ("ES99 contribution", lambda r: r.es99_contributions))
    fig = make_subplots(rows=1, cols=3, shared_yaxes=True, horizontal_spacing=0.03,
                        subplot_titles=[p[0] for p in panels])
    for j, a in enumerate(assets):
        for c, (_, get) in enumerate(panels, start=1):
            ys = []
            for m in ms:
                v = get(results[(m, preset)])
                ys.append(np.nan if v is None else float(v[j]))
            fig.add_trace(go.Bar(
                y=ms, x=ys, orientation="h", name=a, legendgroup=a, showlegend=c == 1,
                marker={"color": colors[a], "line": {"color": SURFACE, "width": 0.5}},
                hovertemplate=f"<b>{a}</b> · %{{y}}<br>%{{x:.2%}}<extra></extra>"), row=1, col=c)
    fig.update_layout(barmode="relative", legend={"orientation": "h", "y": -0.16, "x": 0})
    fig.update_xaxes(tickformat=".0%")
    fig.update_yaxes(autorange="reversed", col=1)
    return _layout(fig, f"Who carries the risk — weights vs variance vs ES99 "
                        f"<span style='font-size:12px;color:{TEXT_MUTED}'>preset {preset}; "
                        f"ES99 = Euler contributions on 756 historical sessions</span>", 560)


def weights_history_figure(histories: Mapping[Key, AllocationHistory], groups: Mapping[str, str],
                           preset: str) -> go.Figure:
    """Small multiples of stacked-area weights, one per allocator."""
    ms = [m for m in _methods(list(histories)) if (m, preset) in histories]
    cols = 3
    rows = int(np.ceil(len(ms) / cols))
    fig = make_subplots(rows=rows, cols=cols, shared_yaxes=True, subplot_titles=ms,
                        vertical_spacing=0.08, horizontal_spacing=0.03)
    assets = histories[(ms[0], preset)].assets
    colors = asset_shades(assets, groups)
    for i, m in enumerate(ms):  # ≤ 9 allocators × 14 assets
        h = histories[(m, preset)]
        x = _dates(h)
        r, c = i // cols + 1, i % cols + 1
        for j, a in enumerate(assets):
            fig.add_trace(go.Scatter(
                x=x, y=h.weights[:, j], name=a, legendgroup=a, showlegend=i == 0,
                mode="lines", stackgroup=f"s{i}", line={"width": 0, "color": colors[a]},
                fillcolor=colors[a], hovertemplate=f"{a} %{{y:.1%}}<extra>{m}</extra>"),
                row=r, col=c)
    fig.update_yaxes(tickformat=".0%", range=[0, 1])
    fig.update_layout(legend={"orientation": "h", "y": -0.06, "x": 0})
    return _layout(fig, f"Weights through time "
                        f"<span style='font-size:12px;color:{TEXT_MUTED}'>preset {preset}, "
                        f"monthly decisions</span>", 300 * rows + 120)


def _lines(fig: go.Figure, histories: Mapping[Key, AllocationHistory], metric, *, row: int = 1,
           col: int = 1, legend: bool = True, fmt: str = ".2%") -> None:
    keys = list(histories)
    colors = allocator_colors(_methods(keys))
    for (m, p), h in histories.items():  # allocators × presets (fixed items)
        fig.add_trace(go.Scatter(
            x=_dates(h), y=metric(h), name=f"{m} · {p}", legendgroup=m,
            showlegend=legend, mode="lines",
            line={"color": colors[m], "width": 1.6, "dash": POLICY_DASH if p == "policy" else "solid"},
            hovertemplate=f"{m} · {p}<br>%{{x}}: %{{y:{fmt}}}<extra></extra>"), row=row, col=col)


def turnover_figure(histories: Mapping[Key, AllocationHistory]) -> go.Figure:
    """Monthly one-way turnover and cumulative turnover; ✕ where the cap was relaxed."""
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.07,
                        subplot_titles=("One-way turnover per rebalance", "Cumulative one-way turnover"))
    _lines(fig, histories, lambda h: h.turnover, row=1)
    _lines(fig, histories, lambda h: np.nancumsum(h.turnover), row=2, legend=False, fmt=".2f")
    colors = allocator_colors(_methods(list(histories)))
    for (m, p), h in histories.items():
        flag = np.array([r.constraints.turnover_cap_relaxed for r in h.results])
        if flag.any():
            fig.add_trace(go.Scatter(x=_dates(h)[flag], y=h.turnover[flag], mode="markers",
                                     marker={"symbol": "x", "size": 8, "color": colors[m]},
                                     name=f"{m} · {p}: cap relaxed", showlegend=False,
                                     hovertemplate="cap relaxed %{x}<extra></extra>"), row=1, col=1)
    fig.update_yaxes(tickformat=".0%", row=1, col=1)
    fig.update_layout(legend={"font": {"size": 10}})
    return _layout(fig, "Turnover <span style='font-size:12px;color:#666'>solid = long_only, "
                        "dashed = policy (cap 20%/month)</span>", 720)


def concentration_figure(histories: Mapping[Key, AllocationHistory], cash_asset: str = "SHY") -> go.Figure:
    """SHY weight and effective number of risk bets through time."""
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.07,
                        subplot_titles=(f"{cash_asset} weight",
                                        "Effective number of risk bets  exp(entropy of %RC)"))
    first = next(iter(histories.values()))
    j = first.assets.index(cash_asset)
    _lines(fig, histories, lambda h: h.weights[:, j], row=1)
    _lines(fig, histories, lambda h: np.array([r.ex_ante.effective_bets for r in h.results]),
           row=2, legend=False, fmt=".2f")
    fig.update_yaxes(tickformat=".0%", range=[0, 1], row=1, col=1)
    fig.update_layout(legend={"font": {"size": 10}})
    return _layout(fig, "Concentration: is SHY dominance solved, and at what cost?", 720)


def ex_ante_risk_figure(histories: Mapping[Key, AllocationHistory]) -> go.Figure:
    """Ex-ante annualized volatility and 1-day ES99 (historical) through time."""
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.07,
                        subplot_titles=("Ex-ante volatility (annualized)",
                                        "Ex-ante 1-day ES99 (756 historical sessions)"))
    _lines(fig, histories, lambda h: np.array([r.ex_ante.vol_ann for r in h.results]), row=1)
    _lines(fig, histories, lambda h: np.array([np.nan if r.ex_ante.es_99 is None else r.ex_ante.es_99
                                               for r in h.results]), row=2, legend=False)
    fig.update_yaxes(tickformat=".1%")
    fig.update_layout(legend={"font": {"size": 10}})
    return _layout(fig, "Ex-ante risk level implied by each optimizer", 720)


def constraint_activity_figure(histories: Mapping[Key, AllocationHistory], preset: str = "policy") -> go.Figure:
    """Share of rebalance dates on which each constraint binds, per allocator."""
    ms = [m for m in _methods(list(histories)) if (m, preset) in histories]
    names: list[str] = []
    for m in ms:
        for r in histories[(m, preset)].results:
            names += [c.name for c in r.constraints.items if c.name not in names]
    z = np.zeros((len(ms), len(names)))
    for i, m in enumerate(ms):
        h = histories[(m, preset)]
        for r in h.results:
            for c in r.constraints.items:
                if c.binding:
                    z[i, names.index(c.name)] += 1.0
        z[i] /= len(h.results)
    fig = go.Figure(go.Heatmap(z=z, x=names, y=ms, zmin=0, zmax=1,
                               colorscale=[[0, "#f7f7f7"], [1, "#1f5fae"]],
                               colorbar={"title": "binding share", "tickformat": ".0%"},
                               hovertemplate="%{y} · %{x}<br>binding on %{z:.0%} of dates<extra></extra>"))
    fig.update_yaxes(autorange="reversed")
    return _layout(fig, f"Which limits drive the '{preset}' portfolios", 160 + 34 * len(ms))


def cvar_frontier_figure(frontier: object, points: Mapping[str, tuple[float, float]],
                         frontier_copula: object | None = None) -> go.Figure:
    """Mean-CVaR frontier (illustrative μ) with allocators as points (ES95, μ), annualized μ."""
    fig = go.Figure()
    f = frontier
    fig.add_trace(go.Scatter(x=np.asarray(f.cvar), y=np.asarray(f.returns_daily) * TRADING_DAYS,  # type: ignore[attr-defined]
                             mode="lines+markers", name="Frontier (historical scenarios)",
                             line={"color": TEXT, "width": 2}, marker={"size": 4},
                             hovertemplate="ES95 %{x:.3%}<br>μ %{y:.2%}<extra></extra>"))
    if frontier_copula is not None:
        g = frontier_copula
        fig.add_trace(go.Scatter(x=np.asarray(g.cvar), y=np.asarray(g.returns_daily) * TRADING_DAYS,  # type: ignore[attr-defined]
                                 mode="lines", name="Frontier (t-copula scenarios)",
                                 line={"color": TEXT_MUTED, "width": 1.5, "dash": "dot"}))
    colors = allocator_colors(list(points))
    for m, (es, mu) in points.items():
        fig.add_trace(go.Scatter(x=[es], y=[mu * TRADING_DAYS], mode="markers+text", text=[m],
                                 textposition="top center", name=m,
                                 marker={"size": 10, "color": colors[m], "line": {"color": SURFACE, "width": 1}},
                                 hovertemplate=f"{m}<br>ES95 %{{x:.3%}}<br>μ %{{y:.2%}}<extra></extra>"))
    fig.update_xaxes(title_text="1-day ES95 (historical)", tickformat=".2%")
    fig.update_yaxes(title_text="Historical mean return (annualized, illustrative)", tickformat=".1%")
    fig.update_layout(showlegend=False)
    return _layout(fig, "Mean-CVaR frontier (long_only) — <i>μ is the 3-year historical mean: "
                        "illustrative only</i>", 520)


__all__ = [
    "FONT", "GRID", "allocator_colors", "asset_shades", "concentration_figure",
    "constraint_activity_figure", "cvar_frontier_figure", "ex_ante_risk_figure",
    "risk_decomposition_figure", "turnover_figure", "weights_comparison_figure",
    "weights_history_figure", "TEXT",
]
