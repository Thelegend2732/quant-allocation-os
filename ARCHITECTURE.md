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
| 5. Simulation / Backtest | `quant_os.simulation`, `quant_os.backtest` | Weights + returns + scenarios | Stress P&L, reverse stress, regime-switching Monte Carlo distributions and multi-horizon VaR / ES, PIT replay / CPCV performance net of transaction costs |

Cross-cutting: `quant_os.core` (typed containers, calendars, return transforms, numerical guards), `quant_os.api` (stable public entry points consumed by the scripts, the dashboard and tests, including the Parquet caches under `reports/cache/`) and `quant_os.viz` (pure Plotly figure builders).

## Design principles

- **Point-in-time correctness.** Each stage receives only data known at decision date `t`. The backtest drives stages 2–4 inside a rolling loop over *rebalance dates* (a small, discrete set), never over raw observations.
- **Pure core, impure edges.** Stages 2–4 are pure functions of arrays/DataFrames; only `data` and `api` touch disk or network.
- **Storage.** DuckDB is the single local analytical store; Parquet is the interchange/snapshot format. Neither is committed to git.
- **Specs as contracts.** Every module's behaviour is defined in `specs/` before it exists in `src/`.

## Mathematical validation references

Our implementations are re-derived, not wrapped, but results are cross-checked against these open-source libraries in `tests/reference/` (dev-only dependencies, never imported from `src/`):

| Library | Used to validate |
|---|---|
| [`skfolio`](https://github.com/skfolio/skfolio) | HRP, HERC, NCO, risk parity / risk budgeting, CVaR, Black–Litterman and mean-variance, shrinkage and denoising estimators, copulas and tail measures |
| [`scikit-learn`](https://scikit-learn.org/) | Ledoit–Wolf and OAS shrinkage (`sklearn.covariance`) |
| [`hmmlearn`](https://github.com/hmmlearn/hmmlearn) | Gaussian HMM log-likelihood and smoothed probabilities (Spec 08) |

`Riskfolio-Lib` and `cvxportfolio`, listed in the initial plan, were not adopted: `skfolio` covers the same risk measures and optimizers (Spec 07 Q11), and the backtest mechanics (Specs 10–11) are validated by closed-form and property tests instead. Monte Carlo, GARCH and backtest statistics (Spec 09) are validated by analytic and limiting cases (GARCH filter vs explicit recursion, closed-form simulated variance, parameter recovery, Gaussian ES vs the analytic value, exact 1-day FHS mixture vs the Monte Carlo limit).

A disagreement with a reference beyond a documented tolerance is treated as a bug until explained in the relevant spec.
