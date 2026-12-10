"""Executive summary, export and fast-lane computations of the Spec 12 dashboard (pure).

Everything here is a pure function of tables / arrays that :mod:`quant_os.api.dashboard`
loaded: no file or network access. Claims (§5) are recomputed from the artifacts on every
load and carry a status (``confirmed`` / ``stale`` / ``missing`` / ``contradicted``); the fast
lane (§6.2) wraps already-tested engine functions on cached inputs.
"""

from __future__ import annotations

import datetime as dt
import html as html_lib
import io
from collections.abc import Callable, Mapping, Sequence
from typing import Any, Literal

import numpy as np
import numpy.typing as npt
import plotly.graph_objects as go
import plotly.io as pio
import polars as pl
from pydantic import BaseModel, ConfigDict

from quant_os.backtest import metrics
from quant_os.backtest.replay import WeightSchedule, replay
from quant_os.core.constants import TRADING_DAYS
from quant_os.risk.evaluation import kupiec_pof
from quant_os.simulation.episodes import STRESS_EPISODES, ResolvedEpisode, resolve_episode
from quant_os.simulation.horizon_risk import HorizonRisk, christoffersen, horizon_risk, z2_statistic
from quant_os.simulation.regime_mc import MCPaths
from quant_os.simulation.shocks import ReverseStress, Shock, ShockResult, apply_shock, reverse_stress
from quant_os.simulation.stress import StressResult, stress_replay
from quant_os.viz.hrp import OTHER_COLOR, SERIES_COLORS, TEXT_MUTED, _layout

ClaimStatus = Literal["confirmed", "stale", "missing", "contradicted"]
WEIGHT_TOL = 1e-6
ERC_POLICY = "(a) Σ window | ERC | policy"
ERC_HEADLINE = "(a) ERC policy"

THESIS = (
    "Quant Allocation OS is a point-in-time engine for a 14-ETF, USD multi-asset universe: robust "
    "covariance (shrinkage, random-matrix denoising, copulas), a three-state macro-market HMM, ten "
    "allocators under one constraint layer, stress testing with regime-switching GARCH-filtered Monte "
    "Carlo, and an evaluation layer with Sharpe-difference tests, deflated Sharpe ratios, CSCV/CPCV and "
    "trading frictions. Its main finding is a sober one: risk-based allocation (ERC) roughly halves "
    "portfolio volatility and is markedly harder to break in stress tests than 60/40, but over 2011–2026 "
    "it earned less per unit of risk than the static 60/40, and none of the regime-aware variants beats "
    "its static baseline after multiple-testing correction. The regime layer earns its keep in risk "
    "measurement rather than in returns: lower turnover and better-calibrated tail forecasts. Selection "
    "overfitting is low precisely because the in-sample winners are simple benchmarks, and trading "
    "costs are second order at institutional size. The numbers below are recomputed from the report "
    "artifacts each time this page loads."
)

LIMITATIONS = (
    "One 14-ETF USD universe and a ≈ 16-year common sample (2011-01 → 2026-12); ETF proxies, not the "
    "underlying asset classes.",
    "Few and related stress episodes (2008, 2020, 2022 dominate); replays assume today's assets behave as "
    "they did then.",
    "Three-state HMM at monthly cadence on revised-at-release macro data; regime labels are PIT but the "
    "model class is a choice, not a discovery.",
    "Filtered historical simulation cannot create cross-sections never observed; Monte Carlo inherits the "
    "stress pool of 2008–09, 2020 and 2022.",
    "Backtests of 21-day 99 % forecasts have ≈ 2 expected exceedances in 191 months: uninformative by "
    "construction.",
    "Trading costs are modelled (spreads, volatility slippage, square-root impact), not observed fills.",
)


class Claim(BaseModel):
    """One executive-summary finding (Spec 12 §5.2)."""

    model_config = ConfigDict(frozen=True)
    key: str
    title: str
    text: str
    values: dict[str, float]
    sources: tuple[str, ...]
    status: ClaimStatus
    page: int


ClaimFn = Callable[[Mapping[str, pl.DataFrame]], tuple[bool, str, dict[str, float]]]


def _row(df: pl.DataFrame, **eq: Any) -> pl.DataFrame:
    out = df
    for k, v in eq.items():  # ≤ 4 filters (non-temporal)
        out = out.filter(pl.col(k) == v)
    if out.height == 0:
        raise KeyError(f"no row with {eq}")
    return out


def _v(df: pl.DataFrame, col: str, **eq: Any) -> float:
    return float(_row(df, **eq)[col][0])


def _c1(t: Mapping[str, pl.DataFrame]) -> tuple[bool, str, dict[str, float]]:
    e = t["stress_episodes"].filter(pl.col("headline"))
    wide = e.pivot(on="portfolio", index="episode", values="cum_return")
    erc, b = wide[ERC_HEADLINE].to_numpy(), wide["60/40"].to_numpy()
    better = int(np.sum(erc > b))
    n = int(erc.size)
    worst = wide.with_columns((pl.col(ERC_HEADLINE) - pl.col("60/40")).alias("d")).sort("d").row(0, named=True)
    s = t["performance_summary"].filter(pl.col("sample") == "common")
    m_erc, m_64 = _v(s, "mdd", strategy=ERC_POLICY), _v(s, "mdd", strategy="60/40")
    gfc_e, gfc_b = _v(e, "cum_return", episode="gfc", portfolio=ERC_HEADLINE), _v(e, "cum_return", episode="gfc",
                                                                                  portfolio="60/40")
    exc = "" if better == n else (f"; exception{'s' if n - better > 1 else ''}: {worst['episode']} "
                                  f"(ERC {worst[ERC_HEADLINE]:.1%} vs {worst['60/40']:.1%})")
    text = (f"ERC loses less than 60/40 in {better} of {n} stress episodes (GFC {gfc_e:.1%} vs {gfc_b:.1%}{exc}); "
            f"realized max drawdown {m_erc:.1%} vs {m_64:.1%} (2011–2026).")
    ok = better > n / 2 and m_erc < m_64
    return ok, text, {"episodes_better": better, "episodes": n, "mdd_erc": m_erc, "mdd_6040": m_64,
                      "gfc_erc": gfc_e, "gfc_6040": gfc_b}


def _c2(t: Mapping[str, pl.DataFrame]) -> tuple[bool, str, dict[str, float]]:
    s = t["performance_summary"].filter(pl.col("sample") == "common")
    erc = s.filter(pl.col("strategy").str.contains(r"\| ERC \| policy"))
    sr = erc["sharpe"].to_numpy()
    sr64, vol64, cal64 = (_v(s, c, strategy="60/40") for c in ("sharpe", "vol", "calmar"))
    vol_e, cal_e = _v(s, "vol", strategy=ERC_POLICY), _v(s, "calmar", strategy=ERC_POLICY)
    text = (f"…but at lower risk-adjusted return: Sharpe of the ERC policy variants {sr.min():.2f}–{sr.max():.2f} vs "
            f"60/40 {sr64:.2f}, Calmar {cal_e:.2f} vs {cal64:.2f}; the drawdown cut comes from lower volatility "
            f"({vol_e:.1%} vs {vol64:.1%}), not better risk per unit.")
    ok = bool(sr.max() < sr64 and vol_e < vol64)
    return ok, text, {"sharpe_erc_min": float(sr.min()), "sharpe_erc_max": float(sr.max()), "sharpe_6040": sr64,
                      "vol_erc": vol_e, "vol_6040": vol64, "calmar_erc": cal_e, "calmar_6040": cal64}


def _c3(t: Mapping[str, pl.DataFrame]) -> tuple[bool, str, dict[str, float]]:
    r = t["stress_reverse"].filter((pl.col("loss") == 0.1) & (pl.col("cov") == "Σ_stress"))
    d_e, d_b = _v(r, "distance", portfolio=ERC_HEADLINE), _v(r, "distance", portfolio="60/40")
    hl = r.filter(pl.col("headline")).sort("distance")
    lo = hl.row(0, named=True)
    text = (f"Breaking the ERC portfolio (10 % loss over 21 sessions) needs a {d_e:.1f}σ move vs {d_b:.2f}σ for 60/40; "
            f"the most fragile headline portfolio is {lo['portfolio']} at {lo['distance']:.2f}σ (Mahalanobis on "
            "21·Σ_stress).")
    return d_e > d_b, text, {"d_erc": d_e, "d_6040": d_b, "d_min": float(lo["distance"])}


def _c4(t: Mapping[str, pl.DataFrame]) -> tuple[bool, str, dict[str, float]]:
    p = t["performance_tests"]
    wins = p.filter(pl.col("significant_holm") & (pl.col("delta_sr") > 0)).height
    losses = p.filter(pl.col("significant_holm") & (pl.col("delta_sr") < 0)).height
    b = t["stress_backtest"].filter((pl.col("scheme") == "1-day") & (pl.col("alpha") == 0.95))
    rej = {m: int(b.filter(pl.col("model") == m)["kupiec_p"].lt(0.05).sum()) for m in ("fhs_regime", "fhs_none")}
    n_p = b.filter(pl.col("model") == "fhs_regime").height
    s = t["performance_summary"].filter(pl.col("sample") == "common")
    to_a, to_b = (_v(s, "turnover_ann", strategy=x) for x in ("(a) Σ window | HRP | policy",
                                                               "(b) Σ_mix | HRP | policy"))
    text = (f"No regime-aware variant beats its static baseline after Holm ({wins} significant improvements, "
            f"{losses} significant deterioration{'s' if losses != 1 else ''}). The regime layer helps through "
            f"turnover (HRP policy {to_a:.0%} → {to_b:.0%} a year with Σ_mix) and calibration: the 1-day 95 % "
            f"FHS-regime VaR is rejected by Kupiec for {rej['fhs_regime']} of {n_p} portfolios vs "
            f"{rej['fhs_none']} without regimes.")
    ok = wins == 0 and rej["fhs_regime"] <= rej["fhs_none"]
    return ok, text, {"holm_wins": wins, "holm_losses": losses, "kupiec_rej_regime": rej["fhs_regime"],
                      "kupiec_rej_none": rej["fhs_none"], "turnover_hrp_a": to_a, "turnover_hrp_b": to_b}


def _c5(t: Mapping[str, pl.DataFrame]) -> tuple[bool, str, dict[str, float]]:
    c = t["robustness_cscv"]
    pbo = float(c["logit"].le(0).mean())
    static = float(c["selected"].is_in(["60/40", "SPY"]).mean())
    d = t["robustness_dsr"].filter(~pl.col("trial").is_in(["60/40", "SPY", "w_eq (static)", "EW", "SHY"]))
    best = d.sort("DSR N=29", descending=True).row(0, named=True)
    n_trials = t["robustness_dsr"].height
    text = (f"Selection overfitting is limited: PBO {pbo:.1%} over {n_trials} trials, because "
            f"the in-sample winner is 60/40 or SPY in {static:.0%} of the {c.height:,} splits; the best dynamic trial "
            f"({best['trial']}) has a deflated Sharpe ratio of {best['DSR N=29']:.2f} (N = 29).")
    ok = pbo < 0.5 and best["DSR N=29"] < 0.5
    return ok, text, {"pbo": pbo, "static_share": static, "dsr_best_dynamic": float(best["DSR N=29"])}


def _c6(t: Mapping[str, pl.DataFrame]) -> tuple[bool, str, dict[str, float]]:
    e = t["robustness_costs"].filter(pl.col("table") == "erosion").pivot(on="variable", index="strategy",
                                                                         values="value")
    ero = e.with_columns((pl.col("SR gross") - pl.col("SR +L+V+I")).alias("ero")).sort("ero", descending=True)
    top = ero.row(0, named=True)
    g = e["SR gross"].rank("ordinal").to_numpy()
    n = e["SR +L+V+I"].rank("ordinal").to_numpy()
    rho = float(np.corrcoef(g, n)[0, 1])
    first_same = e.sort("SR gross", descending=True)["strategy"][0] == e.sort("SR +L+V+I", descending=True)["strategy"][0]
    text = (f"Trading frictions are second order at 1 bn USD: the largest Sharpe erosion (spreads + volatility "
            f"slippage + impact) is {top['ero']:.2f} ({top['strategy']}); the ranking of the {e.height} trials is "
            f"essentially unchanged (Spearman {rho:.3f}{', same leader' if first_same else ''}).")
    ok = top["ero"] < 0.10 and rho > 0.95 and first_same
    return ok, text, {"max_erosion": float(top["ero"]), "rank_corr": rho}


def _c7(t: Mapping[str, pl.DataFrame]) -> tuple[bool, str, dict[str, float]]:
    h = t["stress_horizon_risk"].filter((pl.col("portfolio") == "60/40") & (pl.col("h") == 21)
                                        & (pl.col("alpha") == 0.99))
    fhs, none = _v(h, "es", model="fhs"), _v(h, "es", model="fhs_none")
    hist, gauss = _v(h, "es", model="ref: historical 756 overlapping"), _v(h, "es", model="ref: Gaussian √h on Σ_t")
    g = t["garch_params"]
    v_next, v_lr = _v(g, "vol_next", asset="SPY"), _v(g, "vol_long_run", asset="SPY")
    text = (f"Current tail risk: 60/40 ES 99 % over 21 sessions is {fhs:.1%} under GJR-GARCH FHS vs {hist:.1%} "
            f"historical and {gauss:.1%} Gaussian; the gap comes from elevated volatility (SPY σ next day "
            f"{v_next:.0%} vs {v_lr:.0%} long run), not the regime (without regimes {none:.1%}).")
    ok = fhs > max(hist, gauss) and abs(fhs - none) < 0.1 * fhs and v_next > v_lr
    return ok, text, {"es_fhs": fhs, "es_none": none, "es_hist": hist, "es_gauss": gauss, "spy_vol_next": v_next,
                      "spy_vol_lr": v_lr}


def _c8(t: Mapping[str, pl.DataFrame]) -> tuple[bool, str, dict[str, float]]:
    r = t["risk_estimators_history"].group_by("estimator").agg(pl.col("condition").median(),
                                                               pl.col("frobenius_loss").median(),
                                                               pl.col("hrp_turnover").median())
    sm, rm = _row(r, estimator="Sample").row(0, named=True), _row(r, estimator="LW-CC + denoise").row(0, named=True)
    ratio = rm["condition"] / sm["condition"]
    text = (f"Random-matrix denoising with shrinkage (LW-CC + denoise, Phase 2) cuts the median condition number of the "
            f"covariance by {1 - ratio:.0%} but does not improve its ex-post accuracy on this universe (Frobenius loss "
            f"{rm['frobenius_loss']:.3f} vs {sm['frobenius_loss']:.3f} sample) nor HRP stability (monthly turnover "
            f"{rm['hrp_turnover']:.1%} vs {sm['hrp_turnover']:.1%}): with 14 assets and 252 sessions estimation noise "
            "is not the binding problem.")
    ok = ratio < 0.75 and rm["frobenius_loss"] >= sm["frobenius_loss"]
    return ok, text, {"condition_ratio": float(ratio), "frob_rmt": float(rm["frobenius_loss"]),
                      "frob_sample": float(sm["frobenius_loss"])}


CLAIMS: tuple[tuple[str, str, ClaimFn, tuple[str, ...], int], ...] = (
    ("C1", "Drawdowns: ERC vs 60/40", _c1, ("stress_episodes", "performance_summary"), 6),
    ("C2", "Risk-adjusted return", _c2, ("performance_summary",), 5),
    ("C3", "Reverse stress", _c3, ("stress_reverse",), 6),
    ("C4", "Value of the regime layer", _c4, ("performance_tests", "stress_backtest", "performance_summary"), 5),
    ("C5", "Overfitting", _c5, ("robustness_cscv", "robustness_dsr"), 5),
    ("C6", "Trading frictions", _c6, ("robustness_costs",), 5),
    ("C7", "Current tail risk", _c7, ("stress_horizon_risk", "garch_params"), 6),
    ("C8", "Denoising and shrinkage", _c8, ("risk_estimators_history",), 2),
)


def executive_claims(tables: Mapping[str, pl.DataFrame], stale: frozenset[str] = frozenset()) -> list[Claim]:
    """Recompute every claim from ``tables`` (artifact key → table); never rewords a failed claim.

    ``missing``: a source table is absent or lacks a needed row/column; ``contradicted``: the
    qualitative statement does not hold on these numbers (text keeps the numbers); ``stale``:
    a source is flagged stale by the artifact index; else ``confirmed``.
    """
    out: list[Claim] = []
    for key, title, fn, sources, page in CLAIMS:  # 8 claims (non-temporal)
        if any(s not in tables for s in sources):
            out.append(Claim(key=key, title=title, text="Source artifact missing: " + ", ".join(
                s for s in sources if s not in tables), values={}, sources=sources, status="missing", page=page))
            continue
        try:
            ok, text, vals = fn(tables)
        except (KeyError, pl.exceptions.PolarsError, IndexError, ValueError) as exc:
            out.append(Claim(key=key, title=title, text=f"Cannot evaluate: {exc}", values={}, sources=sources,
                             status="missing", page=page))
            continue
        status: ClaimStatus = "contradicted" if not ok else ("stale" if stale & set(sources) else "confirmed")
        out.append(Claim(key=key, title=title, text=text, values={k: float(v) for k, v in vals.items()},
                         sources=sources, status=status, page=page))
    return out


# ---------------------------------------------------------------- export (§8)

def csv_bytes(df: pl.DataFrame, meta: Mapping[str, str]) -> bytes:
    """CSV of a view with ``# key: value`` header lines (as_of, filters, source)."""
    buf = io.StringIO()
    for k, v in meta.items():  # a handful of metadata lines
        buf.write(f"# {k}: {v}\n")
    buf.write(df.write_csv())
    return buf.getvalue().encode("utf-8")


SUMMARY_CSS = ("body{font-family:Inter,-apple-system,Segoe UI,Roboto,sans-serif;max-width:980px;margin:32px auto;"
               "color:#191919;line-height:1.5}h1{font-size:26px}h2{font-size:19px;margin-top:28px}"
               ".claim{border-left:4px solid #2a6f97;padding:6px 12px;margin:10px 0}.contradicted{border-color:#c23b3c}"
               ".stale,.missing{border-color:#9c9c9c}.src{color:#666;font-size:12px}")


def export_summary(claims: Sequence[Claim], figures: Mapping[str, go.Figure], *, as_of: str,
                   generated: str) -> str:
    """Standalone one-page HTML synthesis (thesis, claims with sources and status, limitations, figures)."""
    items = "".join(
        f"<div class='claim {c.status}'><b>{c.key} — {html_lib.escape(c.title)}</b> "
        f"<span class='src'>[{c.status}]</span><br>{html_lib.escape(c.text)}<br>"
        f"<span class='src'>Source: {', '.join(c.sources)}</span></div>" for c in claims)
    figs = "".join(pio.to_html(f, full_html=False, include_plotlyjs="cdn" if i == 0 else False)
                   for i, f in enumerate(figures.values()))
    lim = "".join(f"<li>{html_lib.escape(x)}</li>" for x in LIMITATIONS)
    return (f"<!DOCTYPE html><html><head><meta charset='utf-8'><title>Quant Allocation OS — synthesis</title>"
            f"<style>{SUMMARY_CSS}</style></head><body><h1>Quant Allocation OS — project synthesis</h1>"
            f"<p class='src'>Artifacts as of {html_lib.escape(as_of)} · generated {html_lib.escape(generated)}</p>"
            f"<h2>Thesis</h2><p>{html_lib.escape(THESIS)}</p><h2>Key findings</h2>{items}"
            f"<h2>Limitations</h2><ul>{lim}</ul>{figs}</body></html>")


# ---------------------------------------------------------------- fast lane (§6.2)

class FastLaneInputs(BaseModel):
    """Cached inputs at ``t`` (Spec 12 §7): Σ set, evaluation panel, portfolios, optimizer inputs, FHS paths."""

    model_config = ConfigDict(frozen=True, arbitrary_types_allowed=True)
    as_of: dt.date
    t: dt.date
    assets: tuple[str, ...]
    sigmas: dict[str, np.ndarray]
    sessions: np.ndarray
    simple: np.ndarray
    rf: np.ndarray
    portfolios: dict[str, np.ndarray]
    headline: tuple[str, ...]
    oi_cov: np.ndarray
    oi_cov_assets: tuple[str, ...]
    oi_cov_n_obs: int
    oi_universe: tuple[str, ...]
    oi_corr: np.ndarray | None
    oi_scenarios: np.ndarray | None
    oi_scenario_assets: tuple[str, ...]
    oi_scenario_n_obs: int
    asset_classes: dict[str, str]
    paths: MCPaths | None = None


def validate_weights(w: npt.ArrayLike, n: int, *, normalize: bool = False, long_only: bool = True) -> np.ndarray:
    """Finite, length ``n``, ``≥ 0`` if long-only, summing to 1 (after optional normalization) — E5."""
    x = np.asarray(w, dtype=np.float64)
    if x.shape != (n,):
        raise ValueError(f"weights must have {n} entries")
    if not np.all(np.isfinite(x)):
        raise ValueError("weights must be finite")
    if long_only and np.any(x < -1e-12):
        raise ValueError("long-only weights must be ≥ 0")
    s = float(x.sum())
    if normalize:
        if abs(s) < 1e-12:
            raise ValueError("weights sum to zero")
        x = x / s
    elif abs(s - 1.0) > WEIGHT_TOL:
        raise ValueError(f"weights sum to {s:.6f}, not 1")
    return x


def custom_shock(fl: FastLaneInputs, w: npt.ArrayLike, shocked: Mapping[str, float], cov_source: str,
                 *, horizon: int = 21, label: str = "custom") -> ShockResult:
    """Gaussian-conditioning propagation of a user shock (``asset → cumulative simple return``)."""
    ww = validate_weights(w, len(fl.assets))
    if not shocked:
        raise ValueError("choose at least one shocked asset")
    sh = Shock(key=label, assets=tuple(shocked), returns=tuple(float(v) for v in shocked.values()), horizon=horizon)
    return apply_shock(ww, fl.assets, sh, fl.sigmas[cov_source], cov_source=cov_source, label=label)


def custom_reverse(fl: FastLaneInputs, w: npt.ArrayLike, loss: float, cov_source: str,
                   *, label: str = "custom") -> ReverseStress:
    ww = validate_weights(w, len(fl.assets))
    if not 0.0 < loss < 1.0:
        raise ValueError("loss threshold must be in (0, 1)")
    return reverse_stress(ww, fl.sigmas[cov_source], loss, cov_source=cov_source, label=label)


def resolved_episodes(fl: FastLaneInputs) -> list[ResolvedEpisode]:
    return [resolve_episode(e, fl.sessions, fl.simple[:, fl.assets.index(e.reference)]) for e in STRESS_EPISODES]


def custom_episodes(fl: FastLaneInputs, w: npt.ArrayLike, *, label: str = "custom") -> list[StressResult]:
    ww = validate_weights(w, len(fl.assets))
    return [stress_replay(ww, fl.assets, ep, fl.sessions, fl.simple, label=label) for ep in resolved_episodes(fl)]


def custom_horizon_risk(fl: FastLaneInputs, w: npt.ArrayLike, *, horizons: Sequence[int] = (1, 10, 21, 63),
                        alphas: Sequence[float] = (0.95, 0.99), label: str = "custom") -> list[HorizonRisk]:
    if fl.paths is None:
        raise ValueError("no cached FHS path set (run run_stress_phase4.py with --dashboard-cache)")
    return horizon_risk(fl.paths, validate_weights(w, len(fl.assets)), horizons=horizons, alphas=alphas, label=label)


def _month_ends(sessions: np.ndarray) -> np.ndarray:
    m = sessions.astype("datetime64[M]")
    return sessions[np.r_[m[1:] != m[:-1], True]]


def custom_replay(fl: FastLaneInputs, w: npt.ArrayLike, start: dt.date, end: dt.date, *,
                  rebalance: Literal["monthly", "buy_and_hold"] = "monthly", cost_bps: float = 10.0,
                  label: str = "custom") -> tuple[pl.DataFrame, dict[str, float]]:
    """Realized replay of static weights (Spec 10 engine, fill at t+1 close, linear costs)."""
    ww = validate_weights(w, len(fl.assets))
    s = fl.sessions
    keep = (s >= np.datetime64(start, "D")) & (s <= np.datetime64(end, "D"))
    if keep.sum() < 44:
        raise ValueError("choose a window of at least two months")
    sess, ret, rf = s[keep], fl.simple[keep], fl.rf[keep]
    held = ww > 0
    first_ok = np.isfinite(ret[:, held]).all(axis=1)
    if not first_ok.any():
        raise ValueError("no session where every held asset has a return")
    sess, ret, rf = sess[np.argmax(first_ok):], ret[np.argmax(first_ok):], rf[np.argmax(first_ok):]
    dates = _month_ends(sess)[:-1] if rebalance == "monthly" else sess[:1]
    sched = WeightSchedule(label=label, dates=dates, assets=fl.assets, weights=np.tile(ww, (dates.shape[0], 1)))
    res = replay(sched, sess, np.nan_to_num(ret), cost_bps=(float(cost_bps),))
    net = res.net[float(cost_bps)]
    rf_al = rf[np.searchsorted(sess, res.dates)]
    dd = metrics.drawdown(net)
    df = pl.DataFrame({"date": res.dates.astype("datetime64[ms]"), "net": net,
                       "wealth": metrics.wealth(net), "drawdown": dd})
    stats = {"cagr": metrics.cagr(net), "vol": metrics.ann_vol(net), "sharpe": float(metrics.sharpe(net, rf_al)),
             "max_drawdown": float(dd.max()) if dd.size else 0.0, "calmar": metrics.calmar(net),
             "turnover_ann": float(np.nansum(res.turnover_realized) * TRADING_DAYS / max(net.size, 1))}
    return df, stats


def subperiod_backtest(daily: pl.DataFrame, portfolio: str, model: str, alpha: float, start: dt.date,
                       end: dt.date) -> dict[str, float]:
    """Kupiec / Christoffersen / ``Z₂`` of the cached 1-day backtest on ``[start, end]``.

    The ``Z₂`` null was simulated for the full period only, so its p-value is not reported for
    sub-periods (``z2_p`` NaN).
    """
    d = daily.filter((pl.col("portfolio") == portfolio) & (pl.col("model") == model) & (pl.col("alpha") == alpha)
                     & (pl.col("date") >= start) & (pl.col("date") <= end)).sort("date")
    if d.height < 20:
        raise ValueError("sub-period too short (< 20 observations)")
    lo, v, e = d["loss"].to_numpy(), d["var"].to_numpy(), d["es"].to_numpy()
    exc = lo > v
    x, n = int(exc.sum()), int(lo.size)
    klr, kp = kupiec_pof(x, n, alpha)
    ilr, ip = christoffersen(exc)
    from scipy import stats

    return {"n": n, "n_exceed": x, "expected": n * (1 - alpha), "kupiec_p": kp, "ind_p": ip,
            "cc_p": float(stats.chi2.sf(klr + ilr, 2)), "z2": float(z2_statistic(lo, v, e, alpha)),
            "z2_p": float("nan")}


ALLOCATORS = ("ERC", "HRP", "GMV", "Min-CVaR 95")


def single_date_allocation(fl: FastLaneInputs, method: str, preset: Literal["long_only", "policy"]) -> Any:
    """``allocate`` at the cached ``t`` for ERC / HRP / GMV / Min-CVaR (Q8) on the cached inputs."""
    from quant_os.optimizers import CVaRSpec, GMVSpec, HRPSpec, OptimizationInputs, RiskBudgetSpec, ScenarioSet
    from quant_os.optimizers import constraint_preset
    from quant_os.optimizers.engine import allocate
    from quant_os.risk.covariance import Covariance

    specs = {"ERC": RiskBudgetSpec(), "HRP": HRPSpec(), "GMV": GMVSpec(), "Min-CVaR 95": CVaRSpec()}
    if method not in specs:
        raise ValueError(f"method must be one of {ALLOCATORS}")
    cov = Covariance(matrix=fl.oi_cov, assets=fl.oi_cov_assets, n_obs=fl.oi_cov_n_obs, universe=fl.oi_universe,
                     end=fl.t)
    sc = None
    if fl.oi_scenarios is not None:
        sc = ScenarioSet(values=fl.oi_scenarios, assets=fl.oi_scenario_assets, kind="historical",
                         n_obs=fl.oi_scenario_n_obs, end=fl.t)
    oi = OptimizationInputs(as_of=fl.t, universe=fl.oi_universe, cov=cov, clustering_corr=fl.oi_corr, scenarios=sc,
                            asset_classes=fl.asset_classes)
    return allocate(oi, specs[method], constraint_preset(preset))


# ---------------------------------------------------------------- small app-only figures

def _color(i: int) -> str:
    return SERIES_COLORS[i] if i < len(SERIES_COLORS) else OTHER_COLOR


def lines_figure(df: pl.DataFrame, x: str, y: str, by: str, title: str, *, pct: bool = True,
                 height: int = 380) -> go.Figure:
    """One line per value of ``by`` (≤ 12 series)."""
    fig = go.Figure()
    for i, (key, g) in enumerate(df.sort(x).group_by(by, maintain_order=True)):  # ≤ 12 series (non-temporal)
        fig.add_trace(go.Scatter(x=g[x].to_list(), y=g[y].to_list(), name=str(key[0]), mode="lines",
                                 line={"color": _color(i), "width": 1.4}))
    if pct:
        fig.update_layout(yaxis_tickformat=".0%")
    return _layout(fig, title, height)


def bars_figure(labels: Sequence[str], values: Mapping[str, Sequence[float]], title: str, *, pct: bool = True,
                barmode: str = "group", height: int = 380) -> go.Figure:
    fig = go.Figure([go.Bar(x=list(labels), y=list(v), name=k, marker_color=_color(i))
                     for i, (k, v) in enumerate(values.items())])  # ≤ 8 series (non-temporal)
    fig.update_layout(barmode=barmode)
    if pct:
        fig.update_layout(yaxis_tickformat=".0%")
    return _layout(fig, title, height)


def heatmap_figure(z: np.ndarray, x: Sequence[str], y: Sequence[str], title: str, *, fmt: str = ".2f",
                   zmid: float | None = None) -> go.Figure:
    fig = go.Figure(go.Heatmap(z=z, x=list(x), y=list(y), zmid=zmid, colorscale="RdBu",
                               texttemplate=f"%{{z:{fmt}}}", hovertemplate="%{y} / %{x}: %{z}<extra></extra>"))
    fig.update_yaxes(autorange="reversed")
    return _layout(fig, title, 120 + 28 * len(y))


def summary_figures(claims: Sequence[Claim]) -> dict[str, go.Figure]:
    """Key figures of the synthesis from the claim values (only claims that could be evaluated)."""
    v = {c.key: c.values for c in claims if c.values}
    out: dict[str, go.Figure] = {}
    if "C1" in v and "C2" in v:
        out["risk"] = bars_figure(["max drawdown", "volatility"],
                                  {"ERC (a) policy": [v["C1"]["mdd_erc"], v["C2"]["vol_erc"]],
                                   "60/40": [v["C1"]["mdd_6040"], v["C2"]["vol_6040"]]},
                                  "ERC vs 60/40, 2011–2026: lower drawdown through lower volatility", height=320)
    if "C7" in v:
        c = v["C7"]
        out["es"] = bars_figure(["GJR-GARCH FHS", "FHS, no regimes", "historical 756d", "Gaussian √h"],
                                {"60/40 ES 99 %, 21 sessions": [c["es_fhs"], c["es_none"], c["es_hist"], c["es_gauss"]]},
                                "Current tail risk of 60/40 by model", height=320)
    return out


def pit_view(df: pl.DataFrame, t: dt.date, date_col: str = "date") -> pl.DataFrame:
    """Rows dated ``≤ t`` only (Spec 12 §2.4): what a view "at t" may show."""
    return df.filter(pl.col(date_col) <= t)


def status_badge(status: ClaimStatus) -> str:
    return {"confirmed": "✅ confirmed", "contradicted": "❌ contradicted", "stale": "⚠️ stale",
            "missing": "▫️ missing"}[status]


__all__ = [
    "ALLOCATORS", "CLAIMS", "Claim", "FastLaneInputs", "LIMITATIONS", "TEXT_MUTED", "THESIS", "bars_figure",
    "csv_bytes", "custom_episodes", "custom_horizon_risk", "custom_replay", "custom_reverse", "custom_shock",
    "executive_claims", "export_summary", "heatmap_figure", "lines_figure", "resolved_episodes",
    "pit_view", "single_date_allocation", "status_badge", "summary_figures", "subperiod_backtest", "validate_weights",
]
