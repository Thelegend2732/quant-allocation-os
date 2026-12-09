"""Plotly figures for the Phase 4 regime report (Spec 08 §12.2). Pure: data in, ``go.Figure`` out.

State 0 is always the calmest (lowest stress score) and state ``K−1`` the most stressed
(canonical labels, Spec 08 §6.4); colours follow that order in every figure.
"""

from __future__ import annotations

import datetime as dt
from collections.abc import Mapping, Sequence

import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from quant_os.core.constants import TRADING_DAYS
from quant_os.regimes.models import FeatureMatrix, HMMParams, RegimeHistory, RegimeMoments
from quant_os.viz.hrp import CORR_SCALE, SERIES_COLORS, TEXT_MUTED, _layout

STATE_COLORS = ("#00b894", "#f2a600", "#c23b3c", "#7d3c98", "#257de0", "#9c9c9c")
NBER = ((dt.date(1990, 7, 1), dt.date(1991, 3, 31)), (dt.date(2001, 3, 1), dt.date(2001, 11, 30)),
        (dt.date(2007, 12, 1), dt.date(2009, 6, 30)), (dt.date(2020, 2, 1), dt.date(2020, 4, 30)))
# Public NBER business-cycle dates: visual shading only, never a model input.


def state_names(k: int) -> list[str]:
    if k == 2:
        return ["calm", "stress"]
    if k == 3:
        return ["calm", "neutral", "stress"]
    return [f"state {i}" for i in range(k)]


def _shade(fig: go.Figure, lo: dt.date, hi: dt.date, **kw: object) -> None:
    for a, b in NBER:  # four fixed recession spans (non-temporal)
        if b >= lo and a <= hi:
            fig.add_vrect(x0=a, x1=b, fillcolor="#bbbbbb", opacity=0.25, line_width=0, layer="below", **kw)


def regime_probability_figure(history: RegimeHistory, insample_filtered: np.ndarray,
                              smoothed: np.ndarray, feature_dates: np.ndarray) -> go.Figure:
    """PIT filtered probabilities (stacked) vs in-sample filtered and smoothed (hindsight)."""
    k = history.filtered.shape[1]
    names = state_names(k)
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.06,
                        subplot_titles=("Point-in-time filtered p(t|t), refit monthly",
                                        f"Stress probability: PIT vs at-as_of fit (filtered, smoothed = hindsight)"))
    d = history.dates.astype("datetime64[D]").astype(object)
    for j in range(k):  # K ≤ 6 states
        fig.add_scatter(x=d, y=history.filtered[:, j], stackgroup="p", name=names[j], mode="lines",
                        line={"width": 0.5, "color": STATE_COLORS[j]}, row=1, col=1)
    fd = feature_dates.astype("datetime64[D]").astype(object)
    fig.add_scatter(x=d, y=history.filtered[:, -1], name="PIT stress", line={"color": STATE_COLORS[k - 1]},
                    row=2, col=1)
    fig.add_scatter(x=fd, y=insample_filtered[:, -1], name="in-sample filtered", line={"color": TEXT_MUTED},
                    row=2, col=1)
    fig.add_scatter(x=fd, y=smoothed[:, -1], name="smoothed (hindsight)",
                    line={"color": TEXT_MUTED, "dash": "dash"}, row=2, col=1)
    lo, hi = min(d[0], fd[0]), max(d[-1], fd[-1])
    _shade(fig, lo, hi, row="all", col=1)
    fig.update_yaxes(range=[0, 1], tickformat=".0%")
    return _layout(fig, "Regime probabilities (grey: NBER recessions, visual only)", 620)


def state_profile_figure(params: HMMParams) -> go.Figure:
    """Standardized state means per feature, with stress scores and expected durations."""
    names = state_names(params.n_states)
    dur = params.expected_durations()
    y = [f"{n} (z={s:+.2f}, {d_:.0f}m)" for n, s, d_ in zip(names, params.stress_scores, dur, strict=True)]
    sd = np.sqrt(params.covars if params.covariance_type == "diag"
                 else np.diagonal(params.covars, axis1=1, axis2=2))
    text = [[f"{m:+.2f} ± {s:.2f}" for m, s in zip(rm, rs, strict=True)] for rm, rs in zip(params.means, sd, strict=True)]
    fig = go.Figure(go.Heatmap(z=params.means, x=list(params.features), y=y, colorscale=CORR_SCALE, zmid=0,
                               text=text, texttemplate="%{text}", colorbar={"title": "z"}))
    return _layout(fig, "State profiles: standardized means ± sd (stress score, expected duration)", 360)


def transition_figure(params: HMMParams, history: RegimeHistory) -> go.Figure:
    names = state_names(params.n_states)
    fig = make_subplots(rows=1, cols=2, column_widths=[0.35, 0.65],
                        subplot_titles=("Transition matrix A (at as_of)", "Persistence A_kk across PIT refits"))
    fig.add_trace(go.Heatmap(z=params.transmat, x=names, y=names, colorscale="Blues", zmin=0, zmax=1,
                             text=np.round(params.transmat, 3), texttemplate="%{text}", showscale=False), 1, 1)
    diag = np.array([np.diag(s.params.transmat) for s in history.states]) if history.states else None
    d = history.dates.astype("datetime64[D]").astype(object)
    if diag is not None:
        for j in range(diag.shape[1]):  # K states
            fig.add_scatter(x=d, y=diag[:, j], name=names[j], line={"color": STATE_COLORS[j]}, row=1, col=2)
    flips = history.label_flips
    if flips.any():
        fig.add_scatter(x=np.array(d)[flips], y=np.ones(int(flips.sum())), mode="markers", name="label flip",
                        marker={"symbol": "x", "color": "#191919"}, row=1, col=2)
    fig.update_yaxes(autorange="reversed", row=1, col=1)
    return _layout(fig, "Regime persistence and stability", 380)


def feature_quality_figure(features: FeatureMatrix, naive_ip: tuple[np.ndarray, np.ndarray] | None = None
                           ) -> go.Figure:
    """Per feature and year: share missing and share ``is_lag_assumed``; INDPRO naive vs vintage YoY."""
    years = features.dates.astype("datetime64[Y]").astype(int) + 1970
    uy = np.unique(years)
    miss = np.array([np.isnan(features.values[years == y]).mean(axis=0) for y in uy])  # ≈ 36 years
    obs = np.isfinite(features.values)
    flag = np.array([(features.is_lag_assumed & obs)[years == y].sum(0) / np.maximum(obs[years == y].sum(0), 1)
                     for y in uy])
    rows = 3 if naive_ip is not None else 2
    fig = make_subplots(rows=rows, cols=1, vertical_spacing=0.08,
                        subplot_titles=("Share missing (NaN ⇒ marginalized)", "Share is_lag_assumed (backfill)",
                                        "ip_yoy: vintage-consistent vs naive panel YoY")[:rows])
    cols = list(features.columns)
    fig.add_trace(go.Heatmap(z=miss.T, x=uy, y=cols, colorscale="Reds", zmin=0, zmax=1, showscale=False), 1, 1)
    fig.add_trace(go.Heatmap(z=flag.T, x=uy, y=cols, colorscale="Purples", zmin=0, zmax=1, showscale=False), 2, 1)
    if naive_ip is not None:
        d = features.dates.astype(object)
        fig.add_scatter(x=d, y=features.values[:, cols.index("ip_yoy")], name="vintage-consistent", row=3, col=1,
                        line={"color": SERIES_COLORS[0]})
        fig.add_scatter(x=naive_ip[0].astype("datetime64[D]").astype(object), y=naive_ip[1], name="naive",
                        row=3, col=1, line={"color": SERIES_COLORS[1], "dash": "dot"})
        fig.update_yaxes(tickformat=".1%", row=3, col=1)
        fig.update_xaxes(range=[dt.date(2023, 1, 1), features.as_of], row=3, col=1)
    return _layout(fig, "Feature data quality (Oct-2025 / Oct-2026 gaps, backfills)", 300 * rows)


def regime_correlation_figure(moments: RegimeMoments, pairs: Sequence[tuple[str, str]] = (("SPY", "IEF"), ("SPY", "TLT"))
                              ) -> go.Figure:
    k = moments.cov.shape[0]
    names = state_names(k)
    a = list(moments.assets)
    fig = make_subplots(rows=1, cols=3, column_widths=[0.38, 0.38, 0.24],
                        subplot_titles=(f"Correlation — {names[0]}", f"Correlation — {names[-1]}",
                                        "Stock–bond correlation"))
    for c, j in ((1, 0), (2, k - 1)):
        fig.add_trace(go.Heatmap(z=moments.corr(j), x=a, y=a, colorscale=CORR_SCALE, zmin=-1, zmax=1,
                                 showscale=c == 2), 1, c)
    pos = {x: i for i, x in enumerate(a)}
    for i, (u, v) in enumerate(pairs):  # two pairs
        if u in pos and v in pos:
            vals = [moments.corr(j)[pos[u], pos[v]] for j in range(k)] + [moments.corr()[pos[u], pos[v]]]
            fig.add_bar(x=[*names, "mixture"], y=vals, name=f"{u}–{v}", marker_color=SERIES_COLORS[i], row=1, col=3)
    fig.update_yaxes(autorange="reversed", row=1, col=1)
    fig.update_yaxes(autorange="reversed", row=1, col=2)
    fig.update_yaxes(range=[-1, 1], row=1, col=3)
    return _layout(fig, "Regime-conditional correlations", 460)


def regime_moments_figure(moments: RegimeMoments) -> go.Figure:
    k = moments.cov.shape[0]
    names = state_names(k)
    a = list(moments.assets)
    fig = make_subplots(rows=1, cols=2, column_widths=[0.75, 0.25],
                        subplot_titles=("Annualized vol per regime (shrunk) vs unconditional", "n_eff,k and shrinkage"))
    for j in range(k):  # K states
        fig.add_bar(x=a, y=np.sqrt(np.diag(moments.cov[j]) * TRADING_DAYS), name=names[j],
                    marker_color=STATE_COLORS[j], row=1, col=1)
    fig.add_scatter(x=a, y=np.sqrt(np.diag(moments.cov_uncond) * TRADING_DAYS), mode="markers", name="unconditional",
                    marker={"color": "#191919", "symbol": "line-ew-open", "size": 14}, row=1, col=1)
    shrink = moments.prior_obs / (moments.prior_obs + moments.n_eff)
    fig.add_bar(x=names, y=moments.n_eff, name="n_eff", marker_color=[STATE_COLORS[j] for j in range(k)],
                text=[f"ν₀ weight {s:.0%}" for s in shrink], showlegend=False, row=1, col=2)
    fig.update_yaxes(tickformat=".0%", row=1, col=1)
    return _layout(fig, "How different are the regimes?", 420)


def regime_allocation_figure(histories: Mapping[str, object], cash: str = "SHY") -> go.Figure:
    """SHY weight, turnover, ex-ante vol, effective bets and vt_scale per variant over time."""
    fig = make_subplots(rows=5, cols=1, shared_xaxes=True, vertical_spacing=0.03,
                        subplot_titles=(f"{cash} weight", "Monthly turnover", "Ex-ante vol (ann.)",
                                        "Effective bets", "vol-target scale s"))
    for i, (name, h) in enumerate(histories.items()):  # a handful of variants
        col = SERIES_COLORS[i % len(SERIES_COLORS)]
        d = h.dates.astype("datetime64[D]").astype(object)  # type: ignore[attr-defined]
        res = h.results  # type: ignore[attr-defined]
        pos = h.assets.index(cash)  # type: ignore[attr-defined]
        series = [h.weights[:, pos], h.turnover, [r.ex_ante.vol_ann for r in res],  # type: ignore[attr-defined]
                  [r.ex_ante.effective_bets for r in res], [r.extras.get("vt_scale", np.nan) for r in res]]
        for row, y in enumerate(series, start=1):  # five panels
            fig.add_scatter(x=d, y=y, name=name, legendgroup=name, showlegend=row == 1,
                            line={"color": col, "width": 1.3}, row=row, col=1)
    for row in (1, 2, 3):
        fig.update_yaxes(tickformat=".0%", row=row, col=1)
    return _layout(fig, "What regime information changes in the portfolios", 1100)
