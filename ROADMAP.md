# Roadmap — Quant Allocation OS

Each phase starts with its specs in `specs/` (Spec-First) and ends with green tests and a `CHANGELOG.md` entry.

## Phase 0 — Vertical-slice MVP ✅ (closed 2026-12-07, Specs 00 + 01 + 02)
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
- [x] Validation against `skfolio` / `scikit-learn` (Spec 04; Riskfolio-Lib not adopted, Spec 07 Q11)

## Phase 3 — Optimizers ✅ (closed 2026-12-08, Specs 06 + 07)
- [x] Nested Clustered Optimization (NCO) — Spec 06
- [x] Black-Litterman with view confidence (He-Litterman / Idzorek / manual Ω, PIT signal views, χ² consistency) — Spec 07
- [x] Mean-variance: utility, target-return min-variance, max-Sharpe (Charnes-Cooper) on Π / μ_BL / historical μ — Spec 07
- [x] Mean-CVaR (LP via `cvxpy`) — Spec 06
- [x] Risk Parity / Equal Risk Contribution — Spec 06
- [x] Risk budgeting by Expected Shortfall (Euler ES contributions) — Spec 06
- [x] Hierarchical Equal Risk Contribution (HERC) — Spec 06
- [x] Common constraint layer (long-only, box, turnover, group limits) — Spec 06
- [x] Optimizer comparison report (weights, variance vs ES contributions, turnover) — Spec 06
- [x] Black-Litterman / mean-variance report (prior vs posterior, view impact, frontiers, Michaud stability) — Spec 07

## Phase 4 — HMM Regimes & Stress ✅ (closed 2026-12-10, Specs 08 + 09)
- [x] Gaussian HMM on PIT macro + market features (own numpy/scipy implementation, `hmmlearn` as dev-only reference), filtered (not smoothed) probabilities only — Spec 08 (done 2026-12-09)
- [x] Regime-conditional moments feeding the optimizers (Σ_mix, regime-conditional BL prior, `regime_tilt` view, `regime_blend` and vol-target overlay) — Spec 08
- [x] Historical stress scenarios (8 data-derived episodes incl. 2008, 2020, 2022), hypothetical shocks and reverse stress — Spec 09 (done 2026-12-10)
- [x] Monte Carlo simulation under regime-switching dynamics (GJR-GARCH-t filtered FHS / Gaussian / t-copula kernels, VaR/ES for 1–63 sessions, PIT backtest) — Spec 09 + Rev 1 (done 2026-12-10)

## Phase 5 — Backtest: Walk-Forward / CPCV with frictions ✅ (closed 2026-12-09, Specs 10 + 11)
- [x] Walk-forward engine over rebalance dates — replay of PIT histories (Spec 10) and 36-month walk-forward selection (Spec 11), 2026-12-09
- [x] Combinatorial Purged Cross-Validation (CPCV) with purging and embargo — CSCV/PBO, CPCV paths, DSR/MinTRL (Spec 11, 2026-12-09)
- [x] Transaction costs, slippage, turnover penalties — linear costs (Spec 10); per-asset tiers, volatility slippage, square-root impact, regime multipliers, open-of-t+1 execution (Spec 11, 2026-12-09)
- [x] Performance & risk analytics (Sharpe, Deflated Sharpe, drawdowns, turnover) — Spec 10 (2026-12-09)

## Phase 6 — Dashboard ✅ (CLOSED 2026-12-10, Spec 12 + Rev 1; release v1.0.0)
- [x] Streamlit app: universe, risk, regimes, allocations, backtest, stress (`dashboard/`, pages 0–6 with a dynamic executive summary)
- [x] Interactive Plotly visuals; export of reports (CSV per view, HTML reports, one-page `synthesis.html`)
