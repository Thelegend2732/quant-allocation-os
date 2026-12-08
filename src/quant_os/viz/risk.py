"""Plotly figures for robust covariance diagnostics (Spec 04 §10.1).

Pure: data in, ``go.Figure`` out, no I/O. Each estimator keeps one categorical hue
across every figure, assigned by its position in the ``estimators`` sequence.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import numpy as np
import plotly.graph_objects as go
import polars as pl
from plotly.subplots import make_subplots

from quant_os.risk.covariance import Covariance, cov_to_corr
from quant_os.risk.rmt import fit_mp_sigma2, marchenko_pastur_pdf
from quant_os.viz.hrp import (
    CORR_SCALE,
    GRID,
    OTHER_COLOR,
    SERIES_COLORS,
    TEXT,
    TEXT_MUTED,
    _layout,
)


def estimator_colors(estimators: Sequence[str]) -> dict[str, str]:
    """Fixed hue per estimator by position; beyond the 8-color palette -> gray."""
    return {
        e: SERIES_COLORS[i] if i < len(SERIES_COLORS) else OTHER_COLOR
        for i, e in enumerate(estimators)
    }


def _ordered(frame: pl.DataFrame, estimators: Sequence[str] | None) -> list[str]:
    present = frame["estimator"].unique(maintain_order=True).to_list()
    return [e for e in (estimators or present) if e in present]


def spectrum_figure(cov: Covariance, *, title: str | None = None) -> go.Figure:
    """Correlation eigenvalues of the base estimate against fitted Marčenko-Pastur laws.

    Rug of eigenvalues (signal above the ``kde`` edge highlighted), MP densities for
    the ``kde`` and ``laloux`` fits, and both ``λ+`` edges.
    """
    g = cov.diagnostics
    if g is None:
        raise ValueError("covariance has no diagnostics")
    ev = np.asarray(g.eigenvalues_base)
    q = g.q
    fits = {m: fit_mp_sigma2(ev, q, method=m) for m in ("kde", "laloux")}
    grid = np.linspace(0.0, max(float(ev.max()) * 1.05, fits["laloux"].lambda_plus * 1.2), 1500)
    fig = go.Figure()
    styles = {"kde": (SERIES_COLORS[0], "solid"), "laloux": (SERIES_COLORS[1], "dash")}
    ymax = 0.0
    for m, f in fits.items():
        pdf = marchenko_pastur_pdf(grid, q, f.sigma2)
        ymax = max(ymax, float(pdf.max()))
        color, dash = styles[m]
        fig.add_trace(go.Scatter(
            x=grid, y=pdf, mode="lines", line={"color": color, "dash": dash, "width": 2},
            name=f"MP fit {m} (σ²={f.sigma2:.3f}, λ+={f.lambda_plus:.3f})",
            hovertemplate="λ=%{x:.3f}<br>density=%{y:.3f}<extra></extra>",
        ))
        fig.add_vline(x=f.lambda_plus, line={"color": color, "dash": "dot", "width": 1})
    signal = ev > fits["kde"].lambda_plus
    for mask, name, color in ((~signal, "noise eigenvalues", TEXT_MUTED),
                              (signal, "signal eigenvalues (> λ+ kde)", SERIES_COLORS[7])):
        fig.add_trace(go.Scatter(
            x=ev[mask], y=np.zeros(int(mask.sum())), mode="markers", name=name,
            marker={"symbol": "line-ns-open", "size": 22, "line": {"width": 2, "color": color}},
            hovertemplate="λ=%{x:.4f}<extra></extra>",
        ))
    fig.update_xaxes(title_text="eigenvalue of the correlation matrix", showgrid=True, gridcolor=GRID)
    fig.update_yaxes(title_text="density", range=[-0.08 * ymax, ymax * 1.1])
    head = title or f"Eigenvalue spectrum vs Marčenko-Pastur — {cov.end}"
    _layout(fig, f"{head}<br><sup>N = {len(cov.assets)}, T = {g.n_obs}, q = {q:.1f}; "
                 f"{int(signal.sum())} eigenvalue(s) above the kde edge</sup>", 440)
    fig.update_layout(legend={"orientation": "h", "y": -0.2})
    return fig


def scree_figure(covs: Mapping[str, Covariance], *, title: str | None = None) -> go.Figure:
    """Sorted correlation eigenvalues (log scale) of each estimator's final matrix."""
    colors = estimator_colors(list(covs))
    fig = go.Figure()
    for name, cov in covs.items():
        g = cov.diagnostics
        assert g is not None
        ev = np.clip(np.asarray(g.eigenvalues_final), 1e-6, None)
        fig.add_trace(go.Scatter(
            x=np.arange(1, ev.size + 1), y=ev, mode="lines+markers", name=name,
            line={"color": colors[name], "width": 2}, marker={"size": 6},
            hovertemplate=f"{name}<br>rank %{{x}}: λ=%{{y:.4f}}<extra></extra>",
        ))
    fig.update_xaxes(title_text="eigenvalue rank", dtick=1)
    fig.update_yaxes(title_text="eigenvalue (log)", type="log")
    first = next(iter(covs.values()))
    _layout(fig, title or f"Correlation scree by estimator — {first.end}<br><sup>"
            "Detoned matrices are singular by construction (eigenvalues clipped at 1e-6)</sup>", 460)
    fig.update_layout(legend={"orientation": "h", "y": -0.2})
    return fig


def shrinkage_history_figure(diag: pl.DataFrame, *, estimators: Sequence[str] | None = None) -> go.Figure:
    """Top: shrinkage intensity δ_t per shrinkage estimator. Bottom: N'_t and q_t."""
    names = [e for e in _ordered(diag, estimators)
             if diag.filter(pl.col("estimator") == e)["shrinkage"].drop_nulls().len() > 0]
    colors = estimator_colors(_ordered(diag, estimators))
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, row_heights=[0.62, 0.38],
                        vertical_spacing=0.06, specs=[[{}], [{"secondary_y": True}]])
    for e in names:
        sub = diag.filter(pl.col("estimator") == e).sort("date")
        fig.add_trace(go.Scatter(
            x=sub["date"], y=sub["shrinkage"], mode="lines", name=e,
            line={"color": colors[e], "width": 1.8},
            hovertemplate=f"{e}<br>%{{x|%Y-%m-%d}}: δ=%{{y:.3f}}<extra></extra>",
        ), row=1, col=1)
    ref = diag.filter(pl.col("estimator") == _ordered(diag, estimators)[0]).sort("date")
    fig.add_trace(go.Scatter(
        x=ref["date"], y=ref["n_assets"], mode="lines", line={"shape": "hv", "color": TEXT, "width": 1.5},
        name="eligible assets N'", hovertemplate="%{x|%Y-%m-%d}: N'=%{y}<extra></extra>",
    ), row=2, col=1)
    fig.add_trace(go.Scatter(
        x=ref["date"], y=ref["q"], mode="lines", line={"color": TEXT_MUTED, "width": 1, "dash": "dot"},
        name="q = T/N'", hovertemplate="%{x|%Y-%m-%d}: q=%{y:.1f}<extra></extra>",
    ), row=2, col=1, secondary_y=True)
    fig.update_yaxes(title_text="shrinkage δ*", range=[0, None], row=1, col=1)
    fig.update_yaxes(title_text="N'", row=2, col=1)
    fig.update_yaxes(title_text="q", row=2, col=1, secondary_y=True, showgrid=False)
    _layout(fig, "Shrinkage intensity over time<br><sup>Jumps in δ* line up with changes in "
                 "the eligible universe (DBC, HYG, EMB entering) and in T/N'</sup>", 560)
    fig.update_layout(legend={"orientation": "h", "y": -0.12})
    return fig


def conditioning_history_figure(diag: pl.DataFrame, *, estimators: Sequence[str] | None = None) -> go.Figure:
    """Top: log10 condition number per estimator (non-singular only). Bottom: effective rank."""
    names = _ordered(diag, estimators)
    colors = estimator_colors(names)
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.07)
    for e in names:
        sub = diag.filter(pl.col("estimator") == e).sort("date")
        singular = bool(sub["is_singular"].any())
        if not singular:
            fig.add_trace(go.Scatter(
                x=sub["date"], y=np.log10(sub["condition"].to_numpy()), mode="lines", name=e,
                legendgroup=e, line={"color": colors[e], "width": 1.6},
                hovertemplate=f"{e}<br>%{{x|%Y-%m-%d}}: log10 κ=%{{y:.2f}}<extra></extra>",
            ), row=1, col=1)
        fig.add_trace(go.Scatter(
            x=sub["date"], y=sub["effective_rank"], mode="lines", name=e, legendgroup=e,
            showlegend=singular, line={"color": colors[e], "width": 1.6},
            hovertemplate=f"{e}<br>%{{x|%Y-%m-%d}}: eff. rank=%{{y:.2f}}<extra></extra>",
        ), row=2, col=1)
    fig.update_yaxes(title_text="log10 condition number", row=1, col=1)
    fig.update_yaxes(title_text="effective rank", row=2, col=1)
    _layout(fig, "Conditioning and effective rank<br><sup>Lower κ is safer to invert (Phase 3 "
                 "MVO/NCO); detoned matrices are singular and shown only in the bottom panel</sup>", 600)
    fig.update_layout(legend={"orientation": "h", "y": -0.12})
    return fig


def correlation_comparison_figure(
    a: Covariance, b: Covariance, *, order: Sequence[str] | None = None,
    names: tuple[str, str] = ("A", "B"),
) -> go.Figure:
    """Heatmaps ``ρ_a``, ``ρ_b`` and ``ρ_b − ρ_a`` in a common asset order."""
    if set(a.assets) != set(b.assets):
        raise ValueError("both covariances must cover the same assets")
    order = list(order or a.assets)
    ia = [a.assets.index(x) for x in order]
    ib = [b.assets.index(x) for x in order]
    ra = cov_to_corr(a.matrix)[0][np.ix_(ia, ia)]
    rb = cov_to_corr(b.matrix)[0][np.ix_(ib, ib)]
    diff = rb - ra
    lim = max(float(np.abs(diff).max()), 1e-6)
    fig = make_subplots(rows=1, cols=3, horizontal_spacing=0.07,
                        subplot_titles=(names[0], names[1], f"{names[1]} − {names[0]}"))
    for col, (m, zmin, zmax, show) in enumerate(((ra, -1, 1, False), (rb, -1, 1, True),
                                                 (diff, -lim, lim, True)), start=1):
        fig.add_trace(go.Heatmap(
            z=m, x=order, y=order, zmin=zmin, zmax=zmax, colorscale=CORR_SCALE,
            showscale=show, colorbar={"x": 0.648 if col == 2 else 1.0, "xanchor": "left",
                                      "len": 0.8, "thickness": 8},
            hovertemplate="%{y} / %{x}: %{z:.3f}<extra></extra>",
        ), row=1, col=col)
        # Same asset order in every panel: labels only on the first, room for colorbars.
        fig.update_yaxes(autorange="reversed", row=1, col=col, showgrid=False,
                         showticklabels=col == 1)
        fig.update_xaxes(tickangle=-60, row=1, col=col)
    _layout(fig, f"Correlation: {names[0]} vs {names[1]} — {a.end}<br><sup>Assets in HRP "
                 "quasi-diagonal order; right panel shares a symmetric scale</sup>", 440)
    return fig


def oos_loss_figure(evaluation: pl.DataFrame, *, estimators: Sequence[str] | None = None) -> go.Figure:
    """Box plots of the ex-post metrics per estimator (Spec 04 §10.2)."""
    names = _ordered(evaluation, estimators)
    colors = estimator_colors(names)
    panels = (("frobenius_loss", "Relative Frobenius loss (lower is better)"),
              ("vfr_hrp", "Variance-forecast ratio, HRP (ideal 1)"),
              ("vfr_gmv", "Variance-forecast ratio, GMV (ideal 1)"),
              ("gmv_vol", "GMV realized vol, annualized (lower is better)"))
    fig = make_subplots(rows=2, cols=2, subplot_titles=[p[1] for p in panels],
                        vertical_spacing=0.16, horizontal_spacing=0.08)
    for k, (col, _) in enumerate(panels):
        r, c = divmod(k, 2)
        for e in names:
            y = evaluation.filter(pl.col("estimator") == e)[col].drop_nulls()
            if y.len() == 0:
                continue
            fig.add_trace(go.Box(
                y=y, name=e, marker={"color": colors[e]}, line={"width": 1.2},
                boxpoints=False, showlegend=k == 0, legendgroup=e,
                hovertemplate=f"{e}<br>%{{y:.3f}}<extra></extra>",
            ), row=r + 1, col=c + 1)
        fig.update_xaxes(showticklabels=False, row=r + 1, col=c + 1)
        if col.startswith("vfr"):
            fig.update_yaxes(type="log", row=r + 1, col=c + 1)
            fig.add_hline(y=1.0, line={"color": TEXT, "dash": "dot", "width": 1}, row=r + 1, col=c + 1)
        if col == "gmv_vol":
            fig.update_yaxes(tickformat=".0%", row=r + 1, col=c + 1)
    _layout(fig, "Ex-post accuracy over the next 21 sessions<br><sup>Each box = all month-end "
                 "rebalances; GMV is unconstrained and undefined for detoned (singular) matrices</sup>", 720)
    fig.update_layout(legend={"orientation": "h", "y": -0.08}, boxgap=0.25)
    return fig


def hrp_stability_figure(evaluation: pl.DataFrame, *, estimators: Sequence[str] | None = None) -> go.Figure:
    """Cumulative one-way HRP turnover per estimator; a flatter line is a more stable allocation."""
    names = _ordered(evaluation, estimators)
    colors = estimator_colors(names)
    fig = go.Figure()
    for e in names:
        sub = evaluation.filter(pl.col("estimator") == e).sort("date")
        to = sub["hrp_turnover"].fill_null(0.0).to_numpy()
        fig.add_trace(go.Scatter(
            x=sub["date"], y=np.cumsum(to), mode="lines", name=f"{e} (mean {np.mean(to[1:]):.1%}/mo)",
            line={"color": colors[e], "width": 1.8},
            hovertemplate=f"{e}<br>%{{x|%Y-%m-%d}}: cumulative %{{y:.2f}}<extra></extra>",
        ))
    fig.update_yaxes(title_text="cumulative one-way turnover (× NAV)")
    _layout(fig, "HRP allocation stability by covariance estimator<br><sup>Monthly rebalance, "
                 "turnover ½Σ|Δw|; differences come only from the covariance estimate</sup>", 480)
    fig.update_layout(legend={"orientation": "h", "y": -0.18})
    return fig


def weights_by_estimator_figure(
    evaluation: pl.DataFrame, assets: Sequence[str], *, date: object | None = None,
    estimators: Sequence[str] | None = None,
) -> go.Figure:
    """HRP weights at one rebalance date, grouped by asset, one bar per estimator."""
    names = _ordered(evaluation, estimators)
    colors = estimator_colors(names)
    when = date if date is not None else evaluation["date"].max()
    snap = evaluation.filter(pl.col("date") == when)
    fig = go.Figure()
    for e in names:
        row = snap.filter(pl.col("estimator") == e)
        if row.height == 0:
            continue
        fig.add_trace(go.Bar(
            x=list(assets), y=[row[f"w_{a}"][0] for a in assets], name=e,
            marker={"color": colors[e]},
            hovertemplate=f"{e}<br>%{{x}}: %{{y:.2%}}<extra></extra>",
        ))
    fig.update_yaxes(title_text="HRP weight", tickformat=".0%")
    _layout(fig, f"HRP weights by covariance estimator — {when}", 460)
    fig.update_layout(barmode="group", bargap=0.2, legend={"orientation": "h", "y": -0.18})
    fig.update_xaxes(tickfont={"color": TEXT})
    return fig
