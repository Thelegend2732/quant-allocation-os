# Architecture — Quant Allocation OS

## Data flow

```
 ┌───────────┐   ┌──────────┐   ┌───────────┐   ┌──────────────┐   ┌──────────────────────┐
 │ 1. Ingest │──▶│ 2. Risk  │──▶│ 3. Regime │──▶│ 4. Optimize  │──▶│ 5. Simulate/Backtest │
 └───────────┘   └──────────┘   └───────────┘   └──────────────┘   └──────────────────────┘
   data/           risk/          regimes/        optimizers/        simulation/ backtest/
                                                                            │
                                                                            ▼
                                                                     dashboard/ (Streamlit)
```

| Stage | Package | Input | Output |
|---|---|---|---|
| 1. Ingestion | `quant_os.data` | Vendor prices (ETFs), FRED macro series | Clean, calendar-aligned tables in DuckDB (`data/processed/*.duckdb`) and Parquet snapshots; raw pulls cached in `data/raw/` |
| 2. Risk | `quant_os.risk` | Return panel (T × N) | Covariance / correlation estimates: sample, Ledoit-Wolf shrinkage, RMT denoising (Marchenko-Pastur), copula-based dependence |
| 3. Regime | `quant_os.regimes` | Macro features + returns | Regime probabilities per date (HMM), regime-conditional moments |
| 4. Optimization | `quant_os.optimizers` | Moments (possibly regime-conditional), constraints | Target weights: HRP, NCO, Black-Litterman, CVaR, Risk Parity, MVO baseline |
| 5. Simulation / Backtest | `quant_os.simulation`, `quant_os.backtest` | Weights + returns + scenarios | Stress P&L, Monte Carlo distributions, walk-forward / CPCV performance net of transaction costs |

Cross-cutting: `quant_os.core` (typed containers, calendars, return transforms, numerical guards) and `quant_os.api` (stable public entry points consumed by the dashboard and tests).

## Design principles

- **Point-in-time correctness.** Each stage receives only data known at decision date `t`. The backtest drives stages 2–4 inside a rolling loop over *rebalance dates* (a small, discrete set), never over raw observations.
- **Pure core, impure edges.** Stages 2–4 are pure functions of arrays/DataFrames; only `data` and `api` touch disk or network.
- **Storage.** DuckDB is the single local analytical store; Parquet is the interchange/snapshot format. Neither is committed to git.
- **Specs as contracts.** Every module's behaviour is defined in `specs/` before it exists in `src/`.

## Mathematical validation references

Our implementations are re-derived, not wrapped, but results are cross-checked against these open-source libraries in dedicated tests (installed as dev-only dependencies):

| Library | Used to validate |
|---|---|
| [`skfolio`](https://github.com/skfolio/skfolio) | HRP, NCO, Risk Parity, CVaR, denoising/shrinkage estimators, CPCV |
| [`cvxportfolio`](https://github.com/cvxgrp/cvxportfolio) | Multi-period backtest mechanics, transaction-cost and holding-cost models |
| [`Riskfolio-Lib`](https://github.com/dcajasn/Riskfolio-Lib) | Risk measures (CVaR, CDaR, etc.), Black-Litterman, risk-parity variants |

A disagreement with a reference beyond a documented tolerance is treated as a bug until explained in the relevant spec.
