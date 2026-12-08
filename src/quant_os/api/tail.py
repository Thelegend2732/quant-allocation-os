"""Point-in-time dependence / tail-risk history and ex-post VaR backtest (Spec 05 §9.4, Q12).

I/O happens here; the math lives in ``quant_os.risk``. Every decision-time quantity
at rebalance date ``t_k`` is computed from ``load_returns(kind="log", as_of=t_k)``
(strict PIT, Spec 02 Q8). ``var_backtest`` loads one *final* panel to score those
VaR forecasts on the next session — look-ahead by design, never fed back.
"""

from __future__ import annotations

import datetime as dt
from collections.abc import Mapping, Sequence
from itertools import combinations
from typing import Any, Literal

import numpy as np
import polars as pl
from pydantic import BaseModel, ConfigDict

from quant_os.api.hrp import _db_sessions, hrp_history, month_end_sessions
from quant_os.core.constants import DEFAULT_COPULA_WINDOW, TAIL_QUANTILE
from quant_os.core.returns import log_to_simple
from quant_os.data.calendar import shift_sessions
from quant_os.data.loaders import load_returns
from quant_os.data.settings import Settings
from quant_os.risk.copulas import CopulaSpec
from quant_os.risk.covariance import EstimationWindow, estimation_window
from quant_os.risk.dependence import TailDependence, tail_dependence
from quant_os.risk.evaluation import kupiec_pof, var_exceedances
from quant_os.risk.tail import TailRiskReport, TailRiskSpec, tail_risk_many


def log_window(
    assets: Sequence[str], t: dt.date, window: int, settings: Settings,
    sessions: pl.Series | None = None, *, min_obs: int | None = None,
) -> EstimationWindow:
    """Strict-PIT complete-case **log** window of ``window`` sessions ending at ``t``."""
    sessions = _db_sessions(settings) if sessions is None else sessions
    lo = shift_sessions(sessions, t, window - 1)
    panel = load_returns(assets, lo, t, kind="log", as_of=t, settings=settings)
    return estimation_window(panel, t, window, kind="log", min_obs=min_obs)


class DependenceHistory(BaseModel):
    """``TailDependence`` per rebalance date (Spec 05 §9.4)."""

    model_config = ConfigDict(frozen=True, arbitrary_types_allowed=True)

    dates: tuple[dt.date, ...]
    assets: tuple[str, ...]
    results: tuple[TailDependence, ...]
    window: int
    p: float

    def pairs_frame(self) -> pl.DataFrame:
        """Long frame ``date | asset_a | asset_b | tau | rho_tau | pearson | lambda_l | ...``."""
        rows: list[dict[str, Any]] = []
        for d, td in zip(self.dates, self.results, strict=True):
            for i, j in combinations(range(len(td.assets)), 2):  # ≤ 91 pairs per date
                a, b = td.assets[i], td.assets[j]
                sel = td.archimedean.get((a, b)) if td.archimedean else None
                rows.append({
                    "date": d, "asset_a": a, "asset_b": b, "n_obs": td.n_obs, "k": td.k,
                    "tau": td.tau[i, j], "rho_tau": td.rho_tau[i, j],
                    "pearson": td.pearson[i, j], "lambda_l": td.empirical_lower[i, j],
                    "lambda_u": td.empirical_upper[i, j],
                    "gauss_l": td.gaussian_benchmark[i, j], "excess_l": td.excess_lower[i, j],
                    "se_l": td.se_lower[i, j], "t_lambda": td.t_lambda[i, j],
                    "nu": td.t_copula.nu, "bivariate_family": sel.family if sel else None,
                })
        return pl.DataFrame(rows, infer_schema_length=None)

    def summary_frame(self) -> pl.DataFrame:
        """One row per date: averages of off-diagonal ρ, Λ̂_L, Δ_L; ν̂ and its bound flag."""
        rows: list[dict[str, Any]] = []
        for d, td in zip(self.dates, self.results, strict=True):
            iu = np.triu_indices(len(td.assets), 1)
            rows.append({
                "date": d, "n_assets": len(td.assets), "n_obs": td.n_obs, "k": td.k,
                "mean_pearson": float(td.pearson[iu].mean()),
                "mean_rho_tau": float(td.rho_tau[iu].mean()),
                "mean_lambda_l": float(td.empirical_lower[iu].mean()),
                "mean_gauss_l": float(td.gaussian_benchmark[iu].mean()),
                "mean_excess_l": float(td.excess_lower[iu].mean()),
                "nu": td.t_copula.nu, "nu_at_bound": td.t_copula.nu_at_bound,
                "max_share_single_date": td.max_share_single_date,
            })
        return pl.DataFrame(rows, infer_schema_length=None)


def dependence_history(
    assets: Sequence[str],
    start: dt.date,
    end: dt.date,
    *,
    window: int = DEFAULT_COPULA_WINDOW,
    rebalance: Literal["M"] = "M",
    p: float = TAIL_QUANTILE,
    copula: CopulaSpec | None = None,
    archimedean: bool = True,
    settings: Settings | None = None,
) -> DependenceHistory:
    """``tail_dependence`` on the PIT log window ending at every month-end in ``[start, end]``."""
    if rebalance != "M":
        raise ValueError(f"only monthly rebalance ('M') is supported, got {rebalance!r}")
    settings = settings or Settings()
    sessions = _db_sessions(settings)
    dates = month_end_sessions(start, end)
    if not dates:
        raise ValueError(f"no month-end session between {start} and {end}")
    # Loop over rebalance dates (~12/year): small discrete set; each estimate vectorized.
    results = tuple(
        tail_dependence(log_window(assets, t, window, settings, sessions), p=p, copula=copula,
                        archimedean=archimedean)
        for t in dates
    )
    return DependenceHistory(dates=tuple(dates), assets=tuple(assets), results=results,
                             window=window, p=p)


class TailRiskHistory(BaseModel):
    """Tail-risk reports per rebalance date and portfolio (Spec 05 §9.4)."""

    model_config = ConfigDict(frozen=True, arbitrary_types_allowed=True)

    dates: tuple[dt.date, ...]
    assets: tuple[str, ...]
    portfolios: tuple[str, ...]
    reports: tuple[dict[str, TailRiskReport], ...]
    weight_dropped: tuple[dict[str, float], ...]
    window: int

    def frame(self) -> pl.DataFrame:
        """Long frame ``date | portfolio | method | alpha | var | es | mc_se | ces_<asset>...``."""
        rows: list[dict[str, Any]] = []
        for d, reps, dropped in zip(self.dates, self.reports, self.weight_dropped, strict=True):
            for name, rep in reps.items():
                for r in rep.results:
                    row: dict[str, Any] = {
                        "date": d, "portfolio": name, "method": r.method, "alpha": r.alpha,
                        "var": r.var, "es": r.es, "mc_se": r.mc_se,
                        "n_assets": len(rep.assets), "weight_dropped": dropped[name],
                        "nu": getattr(rep.copula_fit, "nu", None),
                    }
                    ces = rep.component_es.get((r.method, r.alpha))
                    pos = {a: i for i, a in enumerate(rep.assets)}
                    for a in self.assets:
                        row[f"ces_{a}"] = float(ces[pos[a]]) if ces is not None and a in pos else None
                        row[f"w_{a}"] = float(rep.weights[pos[a]]) if a in pos else 0.0
                    rows.append(row)
        return pl.DataFrame(rows, infer_schema_length=None)


def _restrict(w_full: np.ndarray, universe: Sequence[str], assets: Sequence[str]) -> tuple[np.ndarray, float]:
    """Weights of ``universe`` restricted to ``assets`` and renormalized; returns dropped mass."""
    pos = {a: i for i, a in enumerate(universe)}
    w = np.array([w_full[pos[a]] for a in assets], dtype=np.float64)
    kept = float(w.sum())
    if kept <= 0.0:
        raise ValueError("no portfolio weight on the tail-window assets")
    return w / kept, 1.0 - kept


def tail_risk_history(
    assets: Sequence[str],
    start: dt.date,
    end: dt.date,
    *,
    weights: Sequence[Literal["hrp", "equal"]] | Mapping[str, Mapping[dt.date, np.ndarray]] = ("hrp", "equal"),
    window: int = DEFAULT_COPULA_WINDOW,
    spec: TailRiskSpec | None = None,
    extra_copulas: Sequence[CopulaSpec] = (),
    settings: Settings | None = None,
) -> TailRiskHistory:
    """VaR / ES per month-end and portfolio on the strict-PIT log window (Spec 05 §9.4).

    ``"hrp"`` uses ``hrp_history`` with its **default** (sample covariance, 252-session
    simple window). Weights on assets that are not yet eligible in the longer tail
    window are dropped and the rest renormalized; the dropped mass is recorded.
    ``"equal"`` is ``1/N'`` over the tail-window assets. ``extra_copulas`` add copula-
    simulated rows for other copula families on the same window, margins and seed.
    """
    settings = settings or Settings()
    spec = TailRiskSpec() if spec is None else spec
    sessions = _db_sessions(settings)
    dates = month_end_sessions(start, end)
    if not dates:
        raise ValueError(f"no month-end session between {start} and {end}")
    named: dict[str, Mapping[dt.date, np.ndarray] | str] = {}
    if isinstance(weights, Mapping):
        named.update(weights)
    else:
        for kind in weights:
            named[kind] = kind
    hrp = None
    if "hrp" in named.values():
        hrp = hrp_history(assets, start, end, settings=settings)
    extra_specs = [spec.model_copy(update={"methods": ("copula",), "copula": c})
                   for c in extra_copulas]
    reports: list[dict[str, TailRiskReport]] = []
    dropped_all: list[dict[str, float]] = []
    # Loop over rebalance dates (~12/year) and a handful of portfolios / copulas.
    for k, t in enumerate(dates):
        win = log_window(assets, t, window, settings, sessions)
        ws: dict[str, np.ndarray] = {}
        dropped: dict[str, float] = {}
        for name, src in named.items():
            if src == "hrp":
                assert hrp is not None
                ws[name], dropped[name] = _restrict(hrp.weights[k], hrp.assets, win.assets)
            elif src == "equal":
                ws[name], dropped[name] = np.full(len(win.assets), 1.0 / len(win.assets)), 0.0
            else:
                w_t = np.asarray(src[t], dtype=np.float64)  # type: ignore[index]
                ws[name], dropped[name] = _restrict(w_t, assets, win.assets)
        reps = tail_risk_many(win, ws, spec)
        for es in extra_specs:
            more = tail_risk_many(win, ws, es)
            for name in reps:
                base = reps[name]
                reps[name] = base.model_copy(update={
                    "results": base.results + more[name].results,
                    "component_es": {**base.component_es, **more[name].component_es},
                })
        reports.append(reps)
        dropped_all.append(dropped)
    return TailRiskHistory(dates=tuple(dates), assets=tuple(assets), portfolios=tuple(named),
                           reports=tuple(reports), weight_dropped=tuple(dropped_all),
                           window=window)


def var_backtest(history: TailRiskHistory, *, settings: Settings | None = None) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Next-session VaR exceedances and Kupiec POF per portfolio × method × α (Spec 05 Q12).

    The realized loss of the decision-time portfolio on the first session after
    ``t_k`` comes from one panel loaded ``as_of`` the last session in the database:
    ex-post scoring only, never an input to a forecast.

    Returns
    -------
    (detail, summary)
        ``detail``: date, portfolio, method, alpha, var, realized_loss, exceed.
        ``summary``: portfolio, method, alpha, n, n_exceed, rate, expected, kupiec_lr, kupiec_p.
    """
    settings = settings or Settings()
    sessions = _db_sessions(settings)
    last = sessions[-1]
    panel = load_returns(history.assets, history.dates[0], last, kind="log", as_of=last,
                         settings=settings)
    pdates = panel.dates.astype("datetime64[D]")
    pos = {a: i for i, a in enumerate(panel.columns)}
    rows: list[dict[str, Any]] = []
    # Loop over rebalance dates × portfolios × (method, α): small discrete sets.
    for t, reps in zip(history.dates, history.reports, strict=True):
        nxt = int(np.searchsorted(pdates, np.datetime64(t, "D"), side="right"))
        if nxt >= pdates.shape[0]:
            continue
        for name, rep in reps.items():
            r_next = panel.values[nxt, [pos[a] for a in rep.assets]]
            if not np.isfinite(r_next).all():
                continue
            loss = float(-(log_to_simple(r_next) @ rep.weights))
            for r in rep.results:
                rows.append({"date": t, "portfolio": name, "method": r.method, "alpha": r.alpha,
                             "var": r.var, "realized_loss": loss,
                             "exceed": bool(var_exceedances(np.array([loss]), np.array([r.var]))[0])})
    detail = pl.DataFrame(rows, infer_schema_length=None)
    if detail.height == 0:
        return detail, pl.DataFrame()
    summ = detail.group_by(["portfolio", "method", "alpha"], maintain_order=True).agg(
        pl.len().alias("n"), pl.col("exceed").sum().alias("n_exceed"))
    stats_rows = [kupiec_pof(int(x), int(n), float(a))
                  for x, n, a in zip(summ["n_exceed"], summ["n"], summ["alpha"], strict=True)]
    summary = summ.with_columns(
        (pl.col("n_exceed") / pl.col("n")).alias("rate"),
        ((1 - pl.col("alpha")) * pl.col("n")).alias("expected"),
        pl.Series("kupiec_lr", [s[0] for s in stats_rows]),
        pl.Series("kupiec_p", [s[1] for s in stats_rows]),
    )
    return detail, summary
