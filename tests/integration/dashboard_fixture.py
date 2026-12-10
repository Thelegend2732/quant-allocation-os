"""Synthetic ``reports/`` tree for the Spec 12 dashboard tests (fast, no real artifacts needed).

Every registered CSV gets the required columns and a handful of rows chosen so that all
executive claims are ``confirmed``; the Spec 09 cache directory holds small ``sigmas_t.npz``,
``paths_fhs.npz``, ``daily.parquet`` and ``manifest.json`` with the real NPZ layout.
"""

from __future__ import annotations

import datetime as dt
import json
from pathlib import Path

import numpy as np
import polars as pl

from quant_os.api.dashboard import STRESS_CACHE_VERSION
from quant_os.api.stress import ASSETS

AS_OF = dt.date(2026, 12, 9)
T = dt.date(2026, 11, 30)
HEADS = ["60/40", "w_eq", "EW", "(a) ERC policy", "(b) Σ_mix ERC policy", "(c) blend ERC policy",
         "(d) Σ_mix+VT MV(BL eq) policy", "(e) BL tilt MV(BL tilt) policy"]
EPISODES = ["gfc", "gfc_lehman", "euro_2011", "taper_2013", "q4_2018", "covid", "rates_2022", "tariffs_2025"]
STRATS = ["60/40", "SPY", "w_eq (static)", "EW", "SHY", "(a) Σ window | ERC | policy", "(b) Σ_mix | ERC | policy",
          "(c) blend | ERC | policy", "(a) Σ window | HRP | policy", "(b) Σ_mix | HRP | policy"]
MONTHS = [dt.date(2020 + i // 12, i % 12 + 1, 28) for i in range(36)]


def _w(name: str, n: int) -> np.ndarray:
    a = list(ASSETS)
    w = np.zeros(n)
    if name == "60/40":
        w[a.index("SPY")], w[a.index("IEF")] = 0.6, 0.4
    elif name.startswith("(a)") or "ERC" in name:
        w[:] = 1.0 / n
        w[a.index("SHY")] += 0.3
        w /= w.sum()
    else:
        w[:] = 1.0 / n
    return w


def build_reports(root: Path, *, seed: int = 0) -> Path:
    """Write the fixture tree under ``root`` and return it."""
    rng = np.random.default_rng(seed)
    root.mkdir(parents=True, exist_ok=True)
    n = len(ASSETS)
    w = lambda df, name: df.write_csv(root / f"{name}.csv")  # noqa: E731
    _caches(root, rng)  # caches first: CSVs older than the backtest manifest are flagged stale (E2)

    w(pl.DataFrame({"asset_id": list(ASSETS), "first_date": ["2005-01-03"] * n, "last_date": [str(AS_OF)] * n,
                    "live_sessions": [5500] * n, "adj_match_rate": [1.0] * n}), "data_quality_prices")
    w(pl.DataFrame({"series_id": ["DGS10", "CPIAUCSL"], "category": ["rates", "inflation"],
                    "frequency": ["D", "M"], "observations": [5000, 260], "vintages": [1, 260]}), "data_quality_macro")
    w(pl.DataFrame({"entity_id": [a for a in ASSETS for _ in range(3)], "kind": ["price"] * 3 * n,
                    "year": [2024, 2025, 2026] * n, "share": [1.0] * 3 * n}), "data_quality_coverage")
    w(pl.DataFrame({"entity_id": ["SPY"], "check": ["extreme_return"], "severity": ["info"]}), "data_quality_issues")
    w(pl.DataFrame({"run_id": [1], "source": ["tiingo"], "status": ["success"]}), "data_quality_runs")

    est = ["Sample", "LW const-corr", "LW-CC + denoise"]
    rows = [{"date": d, "estimator": e, "condition": c, "frobenius_loss": f, "hrp_turnover": 0.01, "shrinkage": 0.1,
             "n_factors": 2, "effective_rank": 5.0, "vfr_gmv": 0.9}
            for d in MONTHS for e, c, f in zip(est, (5000.0, 3800.0, 2700.0), (0.70, 0.71, 0.72), strict=True)]
    w(pl.DataFrame(rows), "risk_estimators_history")
    w(pl.DataFrame({"date": MONTHS, "asset_a": ["SPY"] * 36, "asset_b": ["EFA"] * 36, "lambda_l": [0.3] * 36,
                    "t_lambda": [0.25] * 36}), "tail_dependence_history")

    rh = [{"date": d, "state": s, "filtered": p, "predicted": p} for d in MONTHS
          for s, p in zip(range(3), rng.dirichlet(np.ones(3)), strict=True)]
    w(pl.DataFrame(rh), "regime_history")
    w(pl.DataFrame({"asset": list(ASSETS), "vol_calm": [0.1] * n, "vol_neutral": [0.15] * n,
                    "vol_stress": [0.3] * n}), "regime_moments_asof")

    oh = [{"date": d, "method": m, "preset": p, "asset": a, "weight": 1.0 / n, "rc_var": 1.0 / n, "ces_share": 1.0 / n}
          for d in MONTHS[-3:] for m in ("ERC", "HRP", "GMV", "Min-CVaR") for p in ("long_only", "policy")
          for a in ASSETS]
    w(pl.DataFrame(oh), "optimizers_history")
    w(pl.DataFrame({"allocator": ["ERC", "HRP"], "preset": ["policy"] * 2, "turnover_annual": [0.2, 0.5],
                    "vol_ann_median": [0.06, 0.05]}), "optimizers_summary")

    perf = []
    for sample in ("common", "full"):
        for s in STRATS:  # 10 strategies
            erc = "ERC" in s
            perf.append({"strategy": s, "sample": sample, "start": "2011-01-03", "end": str(T), "cagr": 0.05,
                         "vol": 0.058 if erc else 0.098, "sharpe": 0.45 if erc else 0.78, "sortino": 1.0,
                         "mdd": 0.185 if erc else 0.212, "calmar": 0.22 if erc else 0.43,
                         "turnover_ann": 0.27 if s.startswith("(b) Σ_mix | HRP") else 0.8 if "HRP" in s else 0.1})
    w(pl.DataFrame(perf), "performance_summary")
    dd = pl.date_range(dt.date(2025, 1, 1), T, "1d", eager=True)
    w(pl.DataFrame({"sample": "common", "strategy": "60/40", "date": dd,
                    "wealth_net_10": np.linspace(1.0, 1.1, dd.len()), "drawdown_net_10": np.zeros(dd.len())}),
      "performance_daily")
    w(pl.DataFrame({"strategy": ["(b) Σ_mix | ERC | policy", "(d) x"], "baseline": ["(a) Σ window | ERC | policy"] * 2,
                    "preset": ["policy"] * 2, "delta_sr": [0.05, -0.17], "ci_low": [-0.1, -0.3], "ci_high": [0.2, -0.05],
                    "p_value": [0.3, 0.01], "p_holm": [0.9, 0.04], "significant_holm": [False, True]}),
      "performance_tests")
    w(pl.DataFrame({"split": range(20), "selected": ["60/40"] * 19 + ["(b) Σ_mix | ERC | policy"],
                    "sr_is_ann": [0.8] * 20, "sr_oos_ann": [0.7] * 20, "logit": [1.0] * 18 + [-1.0] * 2}),
      "robustness_cscv")
    w(pl.DataFrame({"trial": STRATS, "SR": [0.78, 0.73, 0.58, 0.49, -0.17, 0.42, 0.47, 0.47, 0.25, 0.31],
                    "DSR N=29": [0.88, 0.84, 0.65, 0.51, 0.0, 0.40, 0.48, 0.47, 0.1, 0.2]}), "robustness_dsr")
    sr = dict(zip(STRATS, [0.78, 0.73, 0.58, 0.49, -0.17, 0.42, 0.47, 0.47, 0.28, 0.31], strict=True))
    cost = [{"strategy": s, "variable": v, "value": x - (0.08 if "HRP" in s else 0.01) * k / 3, "table": "erosion"}
            for s, x in sr.items() for k, v in enumerate(("SR gross", "SR +L", "SR +L+V", "SR +L+V+I"))]
    cost += [{"strategy": s, "variable": "turnover_m", "value": 0.02, "table": "erosion"} for s in sr]
    w(pl.DataFrame(cost), "robustness_costs")

    w(pl.DataFrame([{"episode": e, "portfolio": p, "headline": True,
                     "cum_return": (-0.05 if "ERC" in p else -0.20) if e != "taper_2013" else (-0.06 if "ERC" in p else
                                                                                                -0.01),
                     "max_drawdown": 0.1, "worst_day": -0.03, "worst_5d": -0.07, "days_to_trough": 20, "coverage": 1.0}
                    for e in EPISODES for p in HEADS]), "stress_episodes")
    w(pl.DataFrame([{"shock": s, "cov": c, "portfolio": p, "headline": True, "pnl": -0.05}
                    for s in ("equity_crash", "rates_up") for c in ("Σ_stress", "Σ_t", "Σ_calm", "Σ_mix")
                    for p in HEADS]), "stress_shocks")
    w(pl.DataFrame([{"portfolio": p, "headline": True, "loss": lo, "cov": c,
                     "distance": (4.0 if "ERC" in p else 2.4 if p == "60/40" else 3.0) * lo * 10}
                    for p in HEADS for lo in (0.1, 0.2) for c in ("Σ_stress", "Σ_t", "Σ_calm")]), "stress_reverse")
    models = {"fhs": 0.18, "fhs_none": 0.181, "ref: historical 756 overlapping": 0.06, "ref: Gaussian √h on Σ_t": 0.07}
    w(pl.DataFrame([{"portfolio": p, "model": m, "h": h, "alpha": a, "var": es * 0.7 * (h / 21) ** 0.5,
                     "es": es * (h / 21) ** 0.5, "es_se": 0.005 if m.startswith("fhs") else None}
                    for p in HEADS for m, es in models.items() for h in (1, 10, 21, 63) for a in (0.95, 0.99)]),
      "stress_horizon_risk")
    w(pl.DataFrame([{"scheme": "1-day", "portfolio": p, "model": m, "alpha": a, "n": 4000, "n_exceed": 200,
                     "kupiec_p": 0.5 if m == "fhs_regime" else 0.01, "ind_p": 0.3, "z2": 0.0, "z2_p": 0.5}
                    for p in HEADS for m in ("fhs_regime", "fhs_none") for a in (0.95, 0.99)]), "stress_backtest")
    w(pl.DataFrame({"asset": list(ASSETS), "alpha": [0.03] * n, "gamma": [0.1] * n, "beta": [0.9] * n,
                    "persistence": [0.98] * n, "vol_next": [0.28] * n, "vol_long_run": [0.17] * n}), "garch_params")
    (root / "stress_phase4.html").write_text("<html><body>fixture</body></html>", encoding="utf-8")
    return root


def _caches(root: Path, rng: np.random.Generator) -> None:
    n = len(ASSETS)
    d = root / "cache" / "phase4_stress" / f"{AS_OF}_{'0' * 16}"
    d.mkdir(parents=True, exist_ok=True)
    sessions = np.busday_offset(np.datetime64("2005-01-03"), np.arange(5700), roll="forward")
    sessions = sessions[sessions <= np.datetime64(AS_OF)]
    simple = rng.normal(0.0003, 0.01, (sessions.size, n))
    simple[0] = np.nan
    a = rng.normal(size=(n, n))
    cov = (a @ a.T / n + np.eye(n)) * 1e-4
    heads = np.vstack([_w(h, n) for h in HEADS])
    names = ["60/40", "EW", "w_eq", "a) Σ window | ERC | policy"]
    classes = {x: ("equity" if x in ("SPY", "IWM", "EFA", "EEM", "VNQ") else "govt" if x in ("SHY", "IEF", "TLT", "TIP")
                   else "credit" if x in ("LQD", "HYG", "EMB") else "real") for x in ASSETS}
    scen = simple[-500:].copy()
    np.savez_compressed(
        d / "sigmas_t.npz", version=np.array(STRESS_CACHE_VERSION), assets=np.array(ASSETS), t=np.array(str(T)),
        as_of=np.array(str(AS_OF)), sigma_stress=cov * 2, sigma_t=cov, sigma_calm=cov * 0.5, sigma_mix=cov * 1.2,
        sessions=sessions.astype("datetime64[D]").astype(np.int64), simple=simple, rf=np.full(sessions.size, 1e-4),
        portfolio_names=np.array(names), portfolio_weights=np.vstack([_w(x, n) for x in names]),
        headline_names=np.array(HEADS), headline_weights=heads, oi_cov=cov, oi_cov_assets=np.array(ASSETS),
        oi_cov_n_obs=252, oi_universe=np.array(ASSETS), oi_corr=np.zeros((0, 0)), oi_scenarios=scen,
        oi_scenario_assets=np.array(ASSETS), oi_scenario_n_obs=500, oi_class_assets=np.array(list(classes)),
        oi_class_names=np.array(list(classes.values())))
    np.savez(d / "paths_fhs.npz", version=np.array(STRESS_CACHE_VERSION), assets=np.array(ASSETS),
             log_returns=rng.normal(0.0, 0.01, (400, 63, n)).astype(np.float32),
             states=rng.integers(0, 3, (400, 3)).astype(np.int8), seed=1, kernel=np.array("fhs"),
             regime=np.array("predicted"))
    days = np.busday_offset(np.datetime64("2024-01-02"), np.arange(400), roll="forward").astype("datetime64[D]")
    rows = [pl.DataFrame({"t_k": days, "date": days, "portfolio": p, "model": m, "alpha": al,
                          "var": np.full(days.size, 0.015), "es": np.full(days.size, 0.02),
                          "loss": rng.normal(0, 0.01, days.size)})
            for p in HEADS[:2] for m in ("fhs_regime", "fhs_none") for al in (0.95, 0.99)]
    pl.concat(rows).write_parquet(d / "daily.parquet")
    (d / "manifest.json").write_text(json.dumps({"version": STRESS_CACHE_VERSION, "as_of": str(AS_OF)}),
                                     encoding="utf-8")
