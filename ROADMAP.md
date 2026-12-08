# Roadmap — Quant Allocation OS

Each phase starts with its specs in `specs/` (Spec-First) and ends with green tests and a `CHANGELOG.md` entry.

## Phase 0 — Vertical-slice MVP
Goal: prove the full pipeline end to end on a tiny universe.
- [x] `specs/00_convenciones_globales.md` (global conventions) approved
- [x] Ingest daily prices for 5 ETFs (SPY, TLT, GLD, EFA, VNQ) into DuckDB
- [x] Return computation per global conventions
- [x] Sample covariance + Hierarchical Risk Parity (HRP) optimizer
- [x] Plotly chart: weights + dendrogram
- [x] Dirty-data and property tests for every function above

## Phase 1 — Data Lake with FRED ✅ (closed 2026-12-08, Spec 03 + Rev 1–2)
- [x] Macro ingestion from FRED (rates, inflation, spreads, activity), API key via `.env`
- [x] Point-in-time alignment on release dates (ALFRED vintages where available)
- [x] Unified trading calendar, NaN policy, data-quality report
- [x] Larger multi-asset ETF universe (14 ETFs)

## Phase 2 — Robust risk: Denoising & Copulas ✅ (closed 2026-12-08, Specs 04 + 05)
- [x] Ledoit-Wolf / OAS shrinkage (Spec 04)
- [x] Random Matrix Theory denoising (Marchenko-Pastur) and detoning (Spec 04)
- [x] Copula-based dependence (Gaussian, Student-t) for tail co-movement (Spec 05)
- [x] Validation against `skfolio` / `scikit-learn` (Spec 04; Riskfolio-Lib deferred to Phase 3)

## Phase 3 — Optimizers
- [ ] Nested Clustered Optimization (NCO)
- [ ] Black-Litterman with view confidence
- [ ] Mean-CVaR (LP via `cvxpy`)
- [ ] Risk Parity / Equal Risk Contribution
- [ ] Common constraint layer (long-only, box, turnover, group limits)

## Phase 4 — HMM Regimes & Stress
- [ ] Gaussian HMM on macro + market features (`hmmlearn`), filtered (not smoothed) probabilities only
- [ ] Regime-conditional moments feeding the optimizers
- [ ] Historical stress scenarios (2008, 2020, 2022) and hypothetical shocks
- [ ] Monte Carlo simulation under regime-switching dynamics

## Phase 5 — Backtest: Walk-Forward / CPCV with frictions
- [ ] Walk-forward engine over rebalance dates
- [ ] Combinatorial Purged Cross-Validation (CPCV) with purging and embargo
- [ ] Transaction costs, slippage, turnover penalties
- [ ] Performance & risk analytics (Sharpe, Deflated Sharpe, drawdowns, turnover)

## Phase 6 — Dashboard
- [ ] Streamlit app: universe, risk, regimes, allocations, backtest, stress
- [ ] Interactive Plotly visuals; export of reports
