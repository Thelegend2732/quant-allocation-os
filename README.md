# Quant Allocation OS

Local, institutional-grade Python engine for multi-asset allocation: a point-in-time data lake (ETF prices + FRED/ALFRED macro), robust risk estimation (shrinkage, random-matrix denoising, copulas), macro regime detection (HMM), a family of optimizers under one constraint layer, stress testing and regime-switching Monte Carlo, and a walk-forward / CPCV backtest with trading frictions.

Every module is specified before it is written (`specs/`, Spec-First), vectorized over time, free of look-ahead (every module carries a test that perturbing data after `t` leaves outputs at `t` unchanged) and tested against dirty data and, where an open-source reference exists, against `skfolio`, `scikit-learn` and `hmmlearn`.

## Status

**v1.0.0 — Phases 0–6 closed (Specs 00–12), 2026-12-10.** Full suite: 1249 tests passing.

| Phase | Scope | Specs | Closed |
|---|---|---|---|
| 0 | Vertical slice: 5 ETFs → DuckDB → returns → HRP → Plotly | 00, 01, 02 | 2026-12-07 |
| 1 | Data lake: 14 ETFs (Tiingo), 10 FRED series on release dates (ALFRED vintages), NYSE calendar, data-quality report | 03 (01 Rev 3) | 2026-12-08 |
| 2 | Robust risk: Ledoit–Wolf / OAS / EWMA, Marčenko–Pastur denoising and detoning; Gaussian / t copulas, tail dependence, VaR / ES | 04, 05 | 2026-12-08 |
| 3 | Optimizers: ERC and risk budgeting (variance and ES), HRP, HERC, NCO, Min / Mean-CVaR, Black–Litterman, mean-variance, common constraint layer | 06, 07 | 2026-12-08 |
| 4 | Regimes and stress: 3-state Gaussian HMM on PIT macro + market features, regime-conditional moments; historical episodes, hypothetical shocks, reverse stress, GJR-GARCH-filtered regime-switching Monte Carlo, multi-horizon VaR / ES with PIT backtest | 08, 09 | 2026-12-10 |
| 5 | Evaluation: replay of PIT weight histories, costs, Ledoit–Wolf Sharpe tests, PSR / DSR, Holm; CSCV / PBO, CPCV paths, MinTRL, slippage and market impact, walk-forward selection | 10, 11 | 2026-12-09 |
| 6 | Streamlit dashboard: executive summary with claims recomputed from the artifacts, pages for universe, risk, regimes, allocation, backtest and stress, fast interactive lane (custom shocks, reverse stress, ES, replay, single-date allocation), exports | 12 | 2026-12-10 |

See [ROADMAP.md](ROADMAP.md) for the item-level plan and [CHANGELOG.md](CHANGELOG.md) for results per phase.

## Architecture

```
data/ → risk/ → regimes/ → optimizers/ → simulation/, backtest/ → (dashboard/)
                 core/ (types, calendars, returns, numerics)   api/ (stable entry points)   viz/ (pure Plotly figures)
```

Pure functions in `core`, `risk`, `regimes`, `optimizers`, `simulation`, `backtest`, `viz`; I/O only in `data`, `api` and `scripts/`. Details in [ARCHITECTURE.md](ARCHITECTURE.md); working rules in [CLAUDE.md](CLAUDE.md); global conventions (currency, annualization, return types, NaN policy) in [`specs/00_convenciones_globales.md`](specs/00_convenciones_globales.md).

## Quick start

Requires [uv](https://docs.astral.sh/uv/). Copy `.env.example` to `.env` and set `TIINGO_API_KEY` and `FRED_API_KEY` (only needed for ingestion).

```bash
uv sync
uv run python scripts/ingest.py prices        # incremental Tiingo download into data/processed/*.duckdb
uv run python scripts/ingest.py fred          # FRED / ALFRED macro series
uv run python scripts/data_quality_report.py --out reports/
```

Reports (HTML + CSV in `reports/`, git-ignored):

| Script | Report | Run time |
|---|---|---|
| `run_hrp_phase0.py --as-of 2026-12-07 --window 252` | `hrp_phase0.html` | seconds |
| `run_risk_phase2.py --as-of 2026-12-07 --window 252` | `risk_phase2.html` | — |
| `run_tail_phase2.py --as-of 2026-12-07 --window 756 --p 0.05` | `tail_phase2.html` | ≈ 19 min |
| `run_optimizers_phase3.py --as-of 2026-12-07` | `optimizers_phase3.html` | ≈ 20 min |
| `run_black_litterman_phase3.py --as-of 2026-12-07` | `black_litterman_phase3.html` | ≈ 6.5 min |
| `run_regimes_phase4.py --as-of 2026-12-09` | `regimes_phase4.html` | ≈ 21 min |
| `run_performance_phase5.py --as-of 2026-12-09 [--cache-only]` | `performance_phase5.html` | ≈ 28 min cache build, ≈ 2 min from cache |
| `run_robustness_phase5.py --as-of 2026-12-09 --cache-only` | `robustness_phase5.html` | ≈ 30 s |
| `run_stress_phase4.py --as-of 2026-12-09 --cache-only` | `stress_phase4.html` | ≈ 8 min backtest cache, ≈ 1 min from cache |

All scripts are run as `uv run python scripts/<script> ... --out reports/`. The Phase 4 / 5 scripts share the PIT weight cache under `reports/cache/`.

Dashboard (Phase 6, local only; reads `reports/` and never the network or `.env`):

```bash
uv sync --extra dashboard
uv run streamlit run dashboard/app.py                   # pages 0–6 at http://localhost:8501
uv run python scripts/export_summary.py --out reports/  # one-page synthesis.html without the app
```

Tests:

```bash
uv run pytest -q                                        # full suite (≈ 9 min)
uv run pytest tests/math_properties/test_garch.py -q    # one module
```

`tests/math_properties/` holds property-based (`hypothesis`) and dirty-data tests, `tests/reference/` the cross-checks against `skfolio`, `scikit-learn` and `hmmlearn`, `tests/integration/` the end-to-end pipelines.
