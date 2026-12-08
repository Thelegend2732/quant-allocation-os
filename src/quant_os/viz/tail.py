"""Plotly figures for copulas, tail dependence and tail risk (Spec 05 §12.2).

Pure: data in, ``go.Figure`` out, no I/O. Pair groups keep one hue across figures;
methods keep one hue across the ES figures.
"""

from __future__ import annotations

import datetime as dt
from collections.abc import Mapping, Sequence

import numpy as np
import plotly.graph_objects as go
import polars as pl
from plotly.subplots import make_subplots
from scipy.cluster.hierarchy import dendrogram, linkage
from scipy.spatial.distance import squareform

from quant_os.risk.copulas import simulate_copula, t_tail_dependence
from quant_os.risk.dependence import TailDependence, gaussian_tail_concentration
from quant_os.viz.hrp import (
    CORR_SCALE,
    GRID,
    OTHER_COLOR,
    SERIES_COLORS,
    TEXT_MUTED,
    _layout,
)

SEQ_SCALE = [[0.0, "#f2f2f2"], [1.0, "#c23b3c"]]
METHOD_COLORS: dict[str, str] = {
    "historical": SERIES_COLORS[0],
    "gaussian": SERIES_COLORS[1],
    "copula_gaussian": SERIES_COLORS[2],
    "copula_student_t": SERIES_COLORS[7],
}
METHOD_LABELS: dict[str, str] = {
    "historical": "Historical",
    "gaussian": "Gaussian parametric",
    "copula_gaussian": "Gaussian copula (sim.)",
    "copula_student_t": "t copula (sim.)",
}
CRISES: tuple[tuple[str, dt.date, dt.date], ...] = (
    ("GFC", dt.date(2007, 10, 9), dt.date(2009, 3, 9)),
    ("COVID", dt.date(2020, 2, 19), dt.date(2020, 3, 23)),
    ("2022", dt.date(2022, 1, 3), dt.date(2022, 10, 12)),
)


def pair_group(a: str, b: str, classes: Mapping[str, str]) -> str:
    """Coarse asset-class pair label, e.g. ``equity–credit`` (order-free)."""
    def coarse(x: str) -> str:
        c = classes.get(x, "other")
        for key in ("equity", "credit", "rates", "commodity", "real_estate", "inflation"):
            if c.startswith(key):
                return {"inflation": "rates", "real_estate": "equity"}.get(key, key)
        return "other"
    g = sorted((coarse(a), coarse(b)))
    return f"{g[0]}–{g[1]}"


def _full(td: TailDependence, mat: np.ndarray, order: Sequence[str]) -> np.ndarray:
    """Matrix in ``order`` with NaN rows/cols for assets absent from ``td``."""
    pos = {a: i for i, a in enumerate(td.assets)}
    n = len(order)
    out = np.full((n, n), np.nan)
    idx = [pos.get(a) for a in order]
    for r, i in enumerate(idx):  # ≤ 14 assets
        if i is None:
            continue
        for c, j in enumerate(idx):
            if j is not None:
                out[r, c] = mat[i, j]
    return out


def dependence_heatmaps_figure(
    windows: Mapping[str, TailDependence], order: Sequence[str], *, title: str | None = None,
) -> go.Figure:
    """Rows = windows, columns = Pearson ρ, empirical ``Λ̂_L(p)`` and excess ``Δ_L``."""
    names = list(windows)
    cols = ("Pearson ρ (log returns)", "Empirical λ_L(p)", "Excess Δ_L = λ̂_L − L_Gauss")
    fig = make_subplots(rows=len(names), cols=3, horizontal_spacing=0.06, vertical_spacing=0.08,
                        subplot_titles=[f"{n}: {c}" for n in names for c in cols])
    for r, name in enumerate(names, start=1):  # a handful of windows
        td = windows[name]
        mats = (td.pearson, td.empirical_lower, td.excess_lower)
        scales = ((CORR_SCALE, -1.0, 1.0), (SEQ_SCALE, 0.0, 1.0), (CORR_SCALE, -0.5, 0.5))
        for c, (m, (scale, lo, hi)) in enumerate(zip(mats, scales, strict=True), start=1):
            z = _full(td, m, order)
            fig.add_trace(go.Heatmap(
                z=z, x=list(order), y=list(order), colorscale=scale, zmin=lo, zmax=hi,
                showscale=r == 1, colorbar={"len": 0.25, "y": 0.9, "x": [0.3, 0.65, 1.0][c - 1],
                                           "thickness": 10},
                hovertemplate="%{y} – %{x}: %{z:.3f}<extra></extra>",
            ), row=r, col=c)
            fig.update_yaxes(autorange="reversed", row=r, col=c, tickfont={"size": 9})
            fig.update_xaxes(tickfont={"size": 9}, row=r, col=c)
    p = next(iter(windows.values())).p
    return _layout(fig, title or f"Linear vs lower-tail dependence (p = {p:g})",
                   330 * len(names) + 60)


def rho_vs_lambda_figure(td: TailDependence, classes: Mapping[str, str], *,
                         title: str | None = None, n_paths: int = 200_000, seed: int = 42) -> go.Figure:
    """Pairs: x = ``sin(πτ/2)``, y = ``Λ̂_L(p)`` ± se; Gaussian and fitted-t ``L(p)`` curves."""
    iu = np.triu_indices(len(td.assets), 1)
    groups = [pair_group(td.assets[i], td.assets[j], classes) for i, j in zip(*iu, strict=True)]
    uniq = sorted(set(groups))
    colors = {g: SERIES_COLORS[k] if k < len(SERIES_COLORS) else OTHER_COLOR
              for k, g in enumerate(uniq)}
    fig = go.Figure()
    grid = np.linspace(-0.6, 0.98, 80)
    fig.add_trace(go.Scatter(x=grid, y=gaussian_tail_concentration(grid, td.p), mode="lines",
                             line={"color": TEXT_MUTED, "width": 2},
                             name=f"Gaussian copula L({td.p:g})"))
    # t-copula finite-p concentration, simulated pairwise on a coarse ρ grid (fixed seed).
    rg = np.linspace(-0.5, 0.95, 16)
    lt = []
    for r in rg:  # 16 grid points, non-temporal
        fit = td.t_copula.model_copy(update={"corr": np.array([[1.0, r], [r, 1.0]])})
        u = simulate_copula(fit, n_paths, seed=seed)
        lt.append(float(((u[:, 0] <= td.p) & (u[:, 1] <= td.p)).mean() / td.p))
    fig.add_trace(go.Scatter(x=rg, y=lt, mode="lines", line={"color": SERIES_COLORS[7], "dash": "dash"},
                             name=f"t copula L({td.p:g}), ν̂={td.t_copula.nu:.1f}"))
    fig.add_trace(go.Scatter(x=grid, y=t_tail_dependence(grid, td.t_copula.nu), mode="lines",
                             line={"color": SERIES_COLORS[7], "dash": "dot", "width": 1},
                             name="t copula λ_L (limit p→0)"))
    for g in uniq:  # ≤ ~10 pair groups
        m = np.array([x == g for x in groups])
        ii, jj = iu[0][m], iu[1][m]
        fig.add_trace(go.Scatter(
            x=td.rho_tau[ii, jj], y=td.empirical_lower[ii, jj], mode="markers", name=g,
            marker={"color": colors[g], "size": 8, "line": {"width": 0.5, "color": "white"}},
            error_y={"type": "data", "array": td.se_lower[ii, jj], "thickness": 0.8,
                     "color": colors[g]},
            text=[f"{td.assets[i]}–{td.assets[j]}" for i, j in zip(ii, jj, strict=True)],
            hovertemplate="%{text}<br>ρ_τ=%{x:.2f}<br>λ̂_L=%{y:.3f}<extra></extra>",
        ))
    fig.update_xaxes(title_text="rank correlation ρ = sin(πτ/2)", range=[-0.6, 1.0])
    fig.update_yaxes(title_text=f"empirical λ_L(p = {td.p:g})", range=[0, 1])
    return _layout(fig, title or f"Rank correlation vs lower-tail dependence — window ending {td.end}", 520)


def tail_concentration_figure(curves: Mapping[str, pl.DataFrame], *, title: str | None = None) -> go.Figure:
    """Patton-style ``L(p)`` (p ≤ ½) and ``R(p)`` (p ≥ ½) per pair with model curves.

    Each frame has columns ``q`` (in (0,1)), ``empirical``, ``gaussian``, ``student_t``.
    """
    names = list(curves)
    fig = make_subplots(rows=1, cols=len(names), subplot_titles=names, shared_yaxes=True,
                        horizontal_spacing=0.04)
    for c, name in enumerate(names, start=1):  # a handful of pairs
        f = curves[name]
        for col, color, dash, label in (("empirical", SERIES_COLORS[0], "solid", "empirical"),
                                        ("gaussian", TEXT_MUTED, "dash", "Gaussian copula"),
                                        ("student_t", SERIES_COLORS[7], "dot", "t copula")):
            fig.add_trace(go.Scatter(x=f["q"], y=f[col], mode="lines+markers" if col == "empirical" else "lines",
                                     line={"color": color, "dash": dash}, marker={"size": 4},
                                     name=label, showlegend=c == 1, legendgroup=label), row=1, col=c)
        fig.add_vline(x=0.5, line={"color": GRID}, row=1, col=c)
        fig.update_xaxes(title_text="q", row=1, col=c)
    fig.update_yaxes(title_text="L(q) left · R(q) right", range=[0, 1], row=1, col=1)
    return _layout(fig, title or "Tail concentration functions", 380)


def _shade_crises(fig: go.Figure) -> None:
    for name, a, b in CRISES:
        fig.add_vrect(x0=a, x1=b, fillcolor="#9c9c9c", opacity=0.15, line_width=0,
                      annotation_text=name, annotation_position="top left",
                      annotation_font_size=10)


def dependence_history_figure(summary: pl.DataFrame, *, title: str | None = None) -> go.Figure:
    """Average off-diagonal ρ, ``Λ̂_L``, Gaussian benchmark, ``Δ_L``; ν̂ and N' below."""
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, row_heights=[0.62, 0.38],
                        vertical_spacing=0.06, specs=[[{}], [{"secondary_y": True}]])
    for col, color, dash, name in (
        ("mean_pearson", SERIES_COLORS[0], "solid", "mean Pearson ρ"),
        ("mean_lambda_l", SERIES_COLORS[7], "solid", "mean λ̂_L(p)"),
        ("mean_gauss_l", TEXT_MUTED, "dash", "mean Gaussian L(p)"),
        ("mean_excess_l", SERIES_COLORS[1], "solid", "mean excess Δ_L"),
    ):
        fig.add_trace(go.Scatter(x=summary["date"], y=summary[col], mode="lines",
                                 line={"color": color, "dash": dash}, name=name), row=1, col=1)
    fig.add_trace(go.Scatter(x=summary["date"], y=summary["nu"], mode="lines",
                             line={"color": SERIES_COLORS[6]}, name="t-copula ν̂"), row=2, col=1)
    at = summary.filter(pl.col("nu_at_bound").is_not_null())
    if at.height:
        fig.add_trace(go.Scatter(x=at["date"], y=at["nu"], mode="markers", name="ν̂ at bound",
                                 marker={"color": SERIES_COLORS[6], "symbol": "x", "size": 7}),
                      row=2, col=1)
    fig.add_trace(go.Scatter(x=summary["date"], y=summary["n_assets"], mode="lines",
                             line={"color": TEXT_MUTED, "shape": "hv", "width": 1}, name="N′"),
                  row=2, col=1, secondary_y=True)
    _shade_crises(fig)
    fig.update_yaxes(title_text="average over pairs", row=1, col=1)
    fig.update_yaxes(title_text="ν̂", row=2, col=1)
    fig.update_yaxes(title_text="N′", row=2, col=1, secondary_y=True, showgrid=False)
    return _layout(fig, title or "Dependence through time (rolling PIT windows)", 620)


def _dendro_traces(dist: np.ndarray, labels: Sequence[str], color: str) -> tuple[list[go.Scatter], list[str]]:
    z = linkage(squareform(dist, checks=False), method="single")
    d = dendrogram(z, labels=list(labels), no_plot=True)
    traces = [go.Scatter(x=xs, y=ys, mode="lines", line={"color": color, "width": 1.5},
                         hoverinfo="skip", showlegend=False)
              for xs, ys in zip(d["icoord"], d["dcoord"], strict=True)]
    return traces, d["ivl"]


def tail_dendrogram_figure(td: TailDependence, *, title: str | None = None) -> go.Figure:
    """Single-linkage dendrograms on ``√(½(1−ρ))`` vs ``√(½(1−Λ̂_L))``."""
    d_corr = np.sqrt(np.clip(0.5 * (1.0 - td.pearson), 0.0, None))
    d_tail = np.sqrt(np.clip(0.5 * (1.0 - td.empirical_lower), 0.0, None))
    np.fill_diagonal(d_corr, 0.0)
    np.fill_diagonal(d_tail, 0.0)
    fig = make_subplots(rows=1, cols=2, subplot_titles=("Correlation distance √(½(1−ρ))",
                                                        f"Tail distance √(½(1−λ̂_L({td.p:g})))"))
    for c, (dist, color) in enumerate(((d_corr, SERIES_COLORS[0]), (d_tail, SERIES_COLORS[7])), start=1):
        traces, leaves = _dendro_traces(dist, td.assets, color)
        for tr in traces:
            fig.add_trace(tr, row=1, col=c)
        fig.update_xaxes(tickvals=[5 + 10 * i for i in range(len(leaves))], ticktext=leaves,
                         row=1, col=c)
    return _layout(fig, title or f"Clustering: correlation vs lower-tail dependence — {td.end}", 420)


def es_comparison_figure(frame: pl.DataFrame, *, portfolio: str, alpha: float = 0.99,
                         title: str | None = None) -> go.Figure:
    """ES_α through time by method for one portfolio (MC error band on copula methods)."""
    f = frame.filter((pl.col("portfolio") == portfolio) & ((pl.col("alpha") - alpha).abs() < 1e-12))
    fig = go.Figure()
    for method in [m for m in METHOD_COLORS if m in f["method"].unique().to_list()]:
        g = f.filter(pl.col("method") == method).sort("date")
        color = METHOD_COLORS[method]
        fig.add_trace(go.Scatter(
            x=g["date"], y=g["es"] * 100, mode="lines", line={"color": color, "width": 1.6},
            name=METHOD_LABELS[method],
            error_y=({"type": "data", "array": (g["mc_se"] * 100 * 1.96).to_numpy(),
                      "thickness": 0.6, "width": 0, "color": color}
                     if g["mc_se"].null_count() == 0 else None),
            hovertemplate="%{x|%Y-%m-%d}<br>ES=%{y:.2f}%<extra>" + METHOD_LABELS[method] + "</extra>",
        ))
    _shade_crises(fig)
    fig.update_yaxes(title_text=f"1-day ES {alpha:.0%} (% loss)")
    return _layout(fig, title or f"Expected shortfall {alpha:.0%} — {portfolio} portfolio", 460)


def component_es_figure(rows: Mapping[str, Mapping[str, np.ndarray]], assets: Sequence[str], *,
                        title: str | None = None) -> go.Figure:
    """Stacked % contributions per asset: Euler CES vs variance, for several windows.

    ``rows[label] = {"ces": (N,), "var": (N,)}`` aligned with ``assets`` (fractions).
    """
    colors = {a: SERIES_COLORS[i % len(SERIES_COLORS)] for i, a in enumerate(assets)}
    xs = [f"{lab} · {kind}" for lab in rows for kind in ("ES99 (t copula)", "variance")]
    fig = go.Figure()
    for k, a in enumerate(assets):  # ≤ 14 assets
        ys = []
        for lab in rows:
            ys.extend([rows[lab]["ces"][k] * 100, rows[lab]["var"][k] * 100])
        fig.add_trace(go.Bar(x=xs, y=ys, name=a, marker={
            "color": colors[a], "pattern": {"shape": "" if k < len(SERIES_COLORS) else "/"}},
            hovertemplate=a + ": %{y:.1f}%<extra></extra>"))
    fig.update_layout(barmode="relative")
    fig.update_yaxes(title_text="% of total")
    return _layout(fig, title or "Who drives tail risk vs variance (HRP portfolio)", 480)


def pairwise_matrix_figure(mats: Mapping[str, np.ndarray], order: Sequence[str], *,
                           scales: Mapping[str, tuple[list, float, float]] | None = None,
                           title: str = "") -> go.Figure:
    """Side-by-side heatmaps of already-assembled ``(N, N)`` matrices in ``order`` (NaN allowed).

    Used for the pairwise-complete crisis panel (Spec 05 Q13), which is not a single
    ``TailDependence`` (each pair has its own sample).
    """
    names = list(mats)
    fig = make_subplots(rows=1, cols=len(names), subplot_titles=names, horizontal_spacing=0.08)
    for c, name in enumerate(names, start=1):  # a handful of panels
        scale, lo, hi = (scales or {}).get(name, (CORR_SCALE, -1.0, 1.0))
        fig.add_trace(go.Heatmap(z=mats[name], x=list(order), y=list(order), colorscale=scale,
                                 zmin=lo, zmax=hi, colorbar={"thickness": 10, "len": 0.8,
                                                              "x": c / len(names) - 0.02},
                                 hovertemplate="%{y} – %{x}: %{z:.3f}<extra></extra>"), row=1, col=c)
        fig.update_yaxes(autorange="reversed", tickfont={"size": 9}, row=1, col=c)
        fig.update_xaxes(tickfont={"size": 9}, row=1, col=c)
    return _layout(fig, title, 430)
