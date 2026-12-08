# Changelog

All notable changes to this project are documented here. Format based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/); versioning follows [SemVer](https://semver.org/).

## [Unreleased]

### Added (Phase 3 implementation — risk-based optimizers and constraint engine, Spec 06)
- **Spec 06 delivered (2026-12-08).** Phase 3 stays open until Spec 07 (Black-Litterman, mean-variance).
- Common contract `quant_os.optimizers.base`: `OptimizationInputs` (Σ window + 756-session scenario window, PIT `w_prev`), discriminated `OptimizerSpec` union, `AllocationResult` / `AllocationHistory` with field names shared with `HRPResult` / `HRPHistory`, ex-ante vol, ES95/ES99, effective N and effective bets, variance contributions and ES95 / ES99 Euler contributions, constraint and solver reports. `allocate(inputs, spec, constraints)` is the single entry point; `as_allocation` adapts `HRPResult`.
- Constraint engine `quant_os.optimizers.constraints`: box bounds, `asset_class` / `asset_group` / ticker group limits (`ASSET_GROUPS`: equity, govt, credit, real_assets), monthly turnover cap on drifted pre-trade weights with forced-sale exemption and flagged relaxation, analytic + phase-1 LP feasibility diagnosis (`InfeasibleConstraintsError`), relative-deviation projection for heuristics (short-circuit when already feasible), finalization that never breaks a bound (Spec 00 Rev 2 + amendment). Presets `long_only` and `policy` (25% box, SHY ≤ 10%, equity / govt ≤ 60%, credit ≤ 35%, real assets ≤ 25%, turnover ≤ 20%/month).
- Nine allocators: equal weight, inverse volatility, long-only GMV (QP), ERC / risk budgeting by variance (exact Spinu Newton, homogenized cvxpy program under constraints), risk budgeting by ES (homogenized Rockafellar–Uryasev program), HRP (adapter, bitwise identical to Phase 0), HERC (Ward tree, two-order-difference gap `k*`, Raffinot / skfolio rule), NCO (GMV / ERC inner and outer), Min-CVaR and Mean-CVaR LP with an efficient frontier. All cvxpy problems on CLARABEL; any final status other than `optimal` raises.
- `quant_os.api.allocation` (`optimization_inputs`, `allocation`, `allocation_histories`, `allocation_history`, `growth_since`, `allocation_ex_post`; historical or seeded t-copula scenarios), `quant_os.viz.optimizers` (8 figures) and `scripts/run_optimizers_phase3.py` writing `reports/optimizers_phase3.html` plus history / summary / ex-post CSVs (full run ≈ 4 min).
- Report on the 14 ETFs (251 month-ends, 2006-01-31 to 2026-11-30): under `long_only` GMV, NCO and Min-CVaR hold ≈ 97% SHY (effective bets ≈ 1.15), HRP 85%, HERC 77%, ERC 46%; under `policy` every allocator but EW sits at the 10% SHY cap and effective bets rise to 5–13; ES99 contributions shift risk from SHY to equities relative to variance contributions (e.g. HERC × policy equity 8.6% → 14.2%); HERC has the highest turnover (10.8%/month `long_only`, peaks of 90% when SHY changes cluster, kept as the published rule per decision F3); NCO-GMV projected onto `policy` is close to equal weight (decision F4: accepted; `inner="erc"` documented as alternative); the turnover cap never needed relaxation.
- Spec 06 Rev 1 approved (R1–R14): projection floor and rescaled QP, fresh second CLARABEL pass on `optimal_inaccurate`, phase-1 LP only with groups, finalization QP fallback for binding group / turnover limits (Spec 00 Rev 2 amendment), `es99_contributions`, `allocation_histories`, reduced ex-post, Newton fixes and fallback, exponential-cone accuracy (~1e-6) and skfolio tolerances, diagonal rescaling of the risk-budgeting program.
- 326 new tests: allocator properties for every spec × preset (budget, strict compliance, permutation and scale invariance, constraint neutrality, tight box, contributions, vol ordering), constraint engine (feasibility vs HiGHS, projection vs SLSQP, turnover, drift, groups, finalization), risk budgeting, HERC, NCO, CVaR, dirty data (NaN, collinear, singular, short, single asset, constant series, inf, infeasible), point-in-time integration including drift and late entrants, and cross-checks against skfolio (HERC to 1e-8), scipy HiGHS and a cyclical coordinate-descent ERC. Full suite: 829 passed.
- Runtime dependency `cvxpy` (CLARABEL); new errors `OptimizationError`, `InfeasibleConstraintsError`.

### Added (Phase 3 specs)
- `specs/06_optimizers_constraints.md` approved (Phase 3): common `AllocationResult` / `AllocationHistory` contract, constraint engine (box, asset-group limits, turnover on drifted weights, feasibility checker, relative-deviation projection for heuristics, strict finalization), equal weight, inverse volatility, GMV, ERC / risk budgeting by variance and by ES, HERC, NCO, Min- and Mean-CVaR, and a Plotly optimizer comparison report. Black-Litterman and mean-variance split to Spec 07.
- Spec 00 Rev 2: weight finalization under constraints never pushes a weight past its bound.
- ROADMAP Phase 3 aligned: HERC, ES risk budgeting and the comparison report added.

### Added (Phase 2 implementation — copulas and tail risk, Spec 05)
- **Phase 2 closed (2026-12-08).** Specs 04 and 05 delivered.
- `quant_os.risk.dependence`: mid-rank pseudo-observations (`u = R/(T+1)`, log-return windows only), Kendall τ_b matrix, empirical lower/upper tail-dependence matrices with minimum tail count, exact Gaussian tail-concentration benchmark via Owen's T and excess tail dependence Δ_L with standard errors, `tail_dependence` bundle.
- `quant_os.risk.copulas`: Gaussian and Student-t copulas (τ inversion, Higham nearest-correlation repair with eigenvalue floor, profile-MLE ν on [2, 50]), bivariate Clayton / Gumbel / survival-Gumbel with AIC selection, closed-form tail dependence, simulation (Kanter positive-stable frailty for Gumbel).
- `quant_os.risk.margins`: semiparametric margins (empirical body + GPD tails at 10%) with heavy-tail flag; `quant_os.risk.tail`: historical (Acerbi–Tasche), Gaussian and copula-simulated VaR/ES with Monte Carlo standard error and Euler component ES; `kupiec_pof` / `var_exceedances` in `risk.evaluation`.
- Spec 02 Rev 3: `estimation_window(..., kind=)`; covariance estimators reject log-return windows.
- `quant_os.api.tail` (`dependence_history`, `tail_risk_history`, `var_backtest`, strict PIT per month-end), `quant_os.viz.tail` (8 figures) and `scripts/run_tail_phase2.py` writing `reports/tail_phase2.html`.
- Tail report on the 14 ETFs (226 month-ends, 2008-02-29 to 2026-11-30): t-copula ν̂ median 8.3 (3.5 at the GFC trough, never at a bound); mean pairwise Δ_L rises from 0.03 to 0.11 into the GFC while Pearson ρ halves; t-copula ES99 averages 1.37× the Gaussian parametric ES99 (most of it from the GPD margins, +5–9% from tail dependence); Kupiec tests do not reject the 99% VaR of HRP.
- Spec 05 Rev 1 approved (R1–R10): corrected test claims (t→Gaussian gap is O(1/ν), GPD ξ bias at 10% threshold, TCE as non-coherence example, finite-p λ), shortened GFC "before" window, p = 0.10 pairwise GFC panel, renormalized HRP weights with `weight_dropped`, additive API.
- 81 new tests (properties with hypothesis, dirty data, look-ahead, asymptotics, skfolio / scipy cross-checks). Full suite: 503 passed.

### Added (Phase 2 implementation)
- `quant_os.risk`: Ledoit-Wolf (identity / diagonal / constant-correlation targets) and OAS shrinkage, EWMA covariance, Marčenko-Pastur fit (kde / Laloux), RMT denoising (constant residual / targeted shrinkage) and detoning, all behind `estimate_covariance(window, CovarianceSpec)` with per-window `EstimatorDiagnostics`. Default spec is bitwise the Phase 0 sample covariance.
- `quant_os.risk.evaluation` (ex-post, isolated): relative Frobenius loss, variance-forecast ratio, unconstrained GMV weights and realized volatility, turnover.
- HRP: optional `clustering_corr` (tree on e.g. a detoned correlation, bisection on the full covariance); `hrp_allocation` / `hrp_history` accept `estimator` and `cluster_estimator` (Spec 02 Rev 2).
- `quant_os.api.risk`: `covariance_history` (strict PIT per month-end) and `ex_post_evaluation`; `quant_os.viz.risk` (spectrum vs MP, scree, shrinkage and conditioning history, correlation comparisons, ex-post accuracy, HRP stability, weights by estimator); `scripts/run_risk_phase2.py` writes `reports/risk_phase2.html`.
- Phase 2 report, ex-post over the next 21 sessions: EWMA (h=63) forecasts next-month risk best (mean relative Frobenius loss 0.911 vs 1.100 sample; GMV realized vol 0.88% vs 0.89%) at +42% HRP turnover; shrinkage changes little at q ≈ 18 (median δ* 0.02–0.05); the LW identity target doubles GMV vol and turnover. API default stays the sample covariance (Spec 04 Q10).
- Spec 04 Rev 1 approved: LW constant-correlation δ* is not per-asset scale invariant (test claim corrected); kde MP fit may over-count factors at finite N and pins σ² ≈ 1 on 242/251 production month-ends; relative tolerance for the S = F edge rule; additive evaluation API.
- First run on the 14-ETF production DuckDB (251 month-ends 2006-01-31 to 2026-11-30): first eligible month-ends DBC 2007-01-31, HYG 2008-03-31, EMB 2008-12-31, as Spec 04 §7 predicted.
- 212 new tests (shared estimator properties with hypothesis, dirty data, LW/OAS/EWMA/RMT specifics, asymptotics, look-ahead incl. evaluation, scikit-learn and skfolio cross-checks). Full suite: 422 passed. Dev dependency `scikit-learn` made explicit; pytest marker `slow`.

### Added (Phase 2 specs)
- `specs/05_copulas_tail_risk.md` approved (Phase 2, roadmap item 3): rank-based pseudo-observations, Gaussian and Student-t copulas (Kendall-τ inversion, Higham repair, profile-MLE ν), bivariate Clayton/Gumbel, empirical tail dependence with an exact Gaussian benchmark (excess Δ_L), semiparametric GPD margins, historical / Gaussian / copula-simulated VaR-ES with Euler contributions, and a Plotly tail report. Spec 02 Rev 3 (additive): `estimation_window(..., kind=)` for log-return windows. ROADMAP Phase 2 items 1, 2, 4 ticked (Spec 04).
- `specs/04_robust_covariance.md` approved (Phase 2): Ledoit-Wolf (identity / diagonal / constant-correlation targets), OAS, EWMA, Marčenko-Pastur denoising and detoning as drop-in `Covariance` estimators, diagnostics, ex-post evaluation and a Plotly risk report. Copulas deferred to Spec 05. Spec 02 Rev 2 (additive): estimator selection in the HRP API and optional `clustering_corr` for the HRP tree.

### Added
- **Phase 1 closed (2026-12-08).** First live loads: 14 ETFs from Tiingo (run `01a25544-6d01…`, 48,093 vendor rows, 0 unfilled gaps, `adjClose` match 100%) and all 10 FRED series with full ALFRED vintage history (final run `01a25551-8cf1…`, 848,994 raw rows, status `success`, 0 unit/frequency mismatches). Data-quality report in `reports/data_quality.html`.
- Spec 03 Rev 2: `late_release` info issue for observations first published after the series' archive start with a lag above `max_plausible_lag_days` (live: 2025 government-shutdown UNRATE/INDPRO releases, 113 BAA10Y, 40 DGS2/DGS10/DTB3, 32 VIXCLS days, 1 NFCI week); `classify_first_vintages` in `quant_os.core.macro_pit`.

### Fixed
- Look-ahead in the backfill rule (Spec 03 Rev 2 R6): synthetic rows are created only for observations whose period ends before the series' ALFRED archive start. Late releases keep their real publication date; previously UNRATE Sep-2025 (published 2025-11-20) was visible ~6 weeks early.
- FRED windowed download uses windows of 1,000 vintage dates (Rev 2 R7): FRED counts one boundary date on top, so a 2,000-vintage window was rejected as 2,001 (live run on DGS10 and T10Y2Y).

### Added (Phase 1 implementation and specs)
- Phase 1 macro data lake (Spec 03), first implemented with mocked tests before the live run: `FredProvider` (ALFRED `output_type=1`, pagination, windowed fallback when FRED caps vintage dates, API key scrubbed from manifests and errors), `ingest_fred` with per-series transactions, 9 pre-load checks, revision / closed-vintage / missing-upstream logging and backfilled rows with `is_lag_assumed`.
- Point-in-time loaders `load_macro` (mandatory `as_of` and `mode`: `realtime` / `vintage`), `load_macro_vintage`, `load_risk_free` (DTB3 → daily rate); `MacroPanel`, `RiskFreeSeries`.
- `quant_os.core.macro_pit` (visibility rule, period ends, interval coalescing, backfill rule, session-aligned as-of panel) and `annual_to_daily_rate`.
- Data-quality report: `collect_quality_tables`, `quant_os.viz.data_quality`, `scripts/data_quality_report.py`; `scripts/ingest.py` for registry-driven price / FRED runs.
- Registries: `fred_series.toml` (10 series, `BAA10Y` instead of `BAMLH0A0HYM2`), asset universe expanded to 14 ETFs with validated `asset_class` values (prices for the 9 new ETFs not yet downloaded).
- 75 new tests (PIT properties with hypothesis, mocked FRED ingestion and dirty data, loaders, look-ahead guards, DQ report, registries).
- `specs/03_macro_data_lake.md` approved (Phase 1; Rev 1 approved 2026-12-08: look-ahead guard scoped to non-backfilled observations): ALFRED point-in-time model (`realtime_start ≤ t−1 day ≤ realtime_end`), pre-vintage backfill rule with `is_lag_assumed`, macro series registry, `load_macro` (realtime / vintage modes), `load_macro_vintage`, `load_risk_free`, data-quality report and a 14-ETF universe. Spec 01 Rev 3 points to it; `BAMLH0A0HYM2` replaced by `BAA10Y` (FRED now serves only 3 years of ICE data).
- `.env.example`: `FRED_API_KEY` placeholder.

### Fixed (Phase 0)
- `adjClose` cross-check now compares against our economic total return (Spec 01 R7): Tiingo reinvests dividends at the ex-date close, so the CRSP-style formula of R1 rejected every ex-dividend day.
- Split-ratio check uses a relative `1e-5` tolerance (Spec 01 R8) so vendor-rounded ratios like `3.000003` are recognised as clean.

### Added
- Phase 0 vertical slice closed (Spec 02). First real run as of 2026-12-07 (252-session window, single linkage on distance-of-distances): SPY 22.70%, TLT 38.58%, GLD 4.96%, EFA 15.25%, VNQ 18.50%; 251 month-end rebalances 2006-01-31 to 2026-11-30.
- `quant_os.risk`: point-in-time estimation window with Spec 00 eligibility and complete-case rows, unbiased sample covariance, correlation, correlation distance and distance-of-distances.
- `quant_os.optimizers.hrp`: Hierarchical Risk Parity (tree clustering, quasi-diagonalization, recursive bisection) with canonical asset ordering, zero-variance policy and risk contributions. Matches `skfolio` to 1e-8.
- `quant_os.api`: `hrp_allocation` and `hrp_history` (strict `as_of` reload per month-end); `quant_os.viz`: allocation + dendrogram, correlation heatmaps, weights-history figures; `scripts/run_hrp_phase0.py` writes `reports/hrp_phase0.html` and the weights CSV.
- `quant_os.core`: `ensure_psd` / `condition_number` guards, `NumericalError`, `DegenerateAssetError`, constants `VAR_FLOOR`, `DEFAULT_COV_WINDOW`.
- Dependencies: `scipy`, `plotly`; dev `skfolio`. 59 new tests (properties, dirty data, look-ahead, skfolio reference).
- `specs/02_hrp.md` approved: sample covariance on simple returns, correlation distance, Hierarchical Risk Parity (López de Prado 2016), Plotly report. Spec 00 Rev 1 adds `VAR_FLOOR` and `DEFAULT_COV_WINDOW`.
- First production load (2026-12-07): SPY, TLT, GLD, EFA, VNQ from Tiingo, 2005-01-03 to 2026-12-07. 27,585 vendor rows, 220,680 observations, status `success`, 0 data-quality issues; vendor `adjClose` matches our total return on 100% of day pairs. Phase 0 ingestion and return-computation items done.
- `quant_os.data`: Tiingo price ingestion with immutable raw Parquet snapshots + manifests, DuckDB processed layer, 8 pre-load quality checks, idempotent upserts with vendor-revision logging, and the point-in-time `load_returns` panel loader.
- `quant_os.core`: Spec 00 constants, typed errors, return conversions and vectorized total-return construction with the forward-fill policy.
- `.env.example` (`TIINGO_API_KEY`), test suite with mocked HTTP (71 tests).
- `specs/01_data_lake.md` approved: raw/processed layers, Tiingo prices, in-house total return, DuckDB schema, quality checks, point-in-time FRED design.
- `specs/00_convenciones_globales.md` approved: USD base, 252-day annualization, log/simple return split, NYSE calendar, NaN policy, `float64` precision rules.
- Project scaffolding: `uv` project (Python 3.11+), `src/quant_os` package layout, test folders, data folders.
- Master docs: `CLAUDE.md`, `ARCHITECTURE.md`, `ROADMAP.md`, `CHANGELOG.md`.
- `.gitignore` covering virtualenvs, secrets, local data, DuckDB and Parquet files.
