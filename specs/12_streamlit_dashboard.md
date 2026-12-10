# Spec 12 — Streamlit Dashboard and Project Synthesis

| Field | Value |
|---|---|
| Status | **APPROVED — 2026-12-10** (Q1–Q12 as proposed; owner additions in §17). Rev 1 (§18, implementation deviations R1–R6) **APPROVED — 2026-12-10** |
| Packages | `dashboard/` (Streamlit app: `app.py`, `pages/`), `quant_os.api.dashboard` (artifact index and loaders, I/O), `quant_os.viz.summary` (pure summary claims, export and fast-lane wrappers; Q3), reuse of every `quant_os.viz.*` builder |
| Depends on | Spec 00 (conventions), Specs 01/03 (data lake, DQ report), 02/04/05 (risk), 06/07 (optimizers), 08 (regimes), 09 (stress, Monte Carlo), 10/11 (evaluation); the Phase 4/5 caches under `reports/cache/` and the CSV/HTML reports under `reports/` |
| Delivery | **Phase 6** — roadmap items 1 (Streamlit app: universe, risk, regimes, allocations, backtest, stress) and 2 (interactive Plotly visuals; export of reports). Closes the project roadmap. |
| New dependency | `streamlit` (optional extra `dashboard`: `uv sync --extra dashboard`; Q1, O3) |

---

## 1. Purpose and scope

Phases 0–5 produced eleven approved specs, ten report scripts and ≈ 40 CSV artifacts, each read in isolation. Spec 12 turns them into **one navigable application** that (i) states what the project found, with every number traceable to an artifact, and (ii) lets a reader interrogate the results (switch portfolios, dates, horizons, shocks) without rerunning the 8–30-minute pipelines.

**Goals.**
1. A **Page 0 executive summary** that synthesizes Phases 1–5 with honest framing: what worked, what did not, and the methodological limits.
2. Six analytical pages mirroring the phases, built from the existing `viz` figure builders.
3. Two execution modes: **cache mode** (read-only, default) and a **fast interactive lane** limited to computations that finish in ≤ 2 s on cached inputs (§6).
4. Export: per-view CSV, the existing HTML reports, and a one-page synthesis (§8).

**Non-goals.** No new models, estimators or optimizers; no re-estimation of HMMs, covariance histories, PIT weight histories, CPCV or the Spec 09 backtest inside the app; no live data download from the app; no trading or order generation; no user accounts or multi-user state; no change to any number already reported (the app must reproduce the reports to the last printed digit, §13 T3).

## 2. Design principles

1. **Artifacts are the contract.** The app reads what the scripts wrote (`reports/*.csv`, `reports/cache/**`), never recomputes it. Every figure and every number on screen has a declared source artifact (§4) shown in a "Source" expander.
2. **Pure core, impure edge (CLAUDE.md).** File access lives in `quant_os.api.dashboard`; summary logic, fast-lane computations and figure assembly are pure functions tested without Streamlit; `dashboard/` contains only layout and widgets.
3. **Reuse, not fork, the figures.** Pages call the `quant_os.viz.*` builders. A figure needed only by the app is added to the relevant `viz` module (pure, tested), not written inline.
4. **PIT discipline in the UI.** A view "at date `t`" shows only data dated ≤ `t` (same rule as CLAUDE.md rule 3); history views label their sample explicitly (`full` / `common`, Spec 10).
5. **No secrets, no network.** The app never reads `.env` and never opens a socket other than Streamlit's own server (§13 T8).
6. **Staleness is visible.** Every artifact carries its `as_of` and a content hash; mismatched `as_of` across pages, missing artifacts or a cache version different from the code's (`STRESS_CACHE_VERSION`, Phase 5 `cache_key`) are shown as a banner with the exact command that rebuilds them.

## 3. Architecture

```
reports/*.csv, reports/cache/**  ──▶  quant_os.api.dashboard (ArtifactIndex, loaders; I/O, cached)
                                             │
                                             ▼
                       pure layer: summary claims, fast lane (§6), figure assembly (viz.*)
                                             │
                                             ▼
                          dashboard/app.py + dashboard/pages/*.py (Streamlit widgets only)
```

- **Entry point:** `uv run streamlit run dashboard/app.py` (multipage app; one file per page under `dashboard/pages/`, numbered for order).
- **Caching:** `st.cache_data` keyed on `(path, mtime, size)` for CSV/Parquet loads; `st.cache_resource` for large arrays of the fast lane (§6.2). Cache invalidates automatically when a script rewrites an artifact.
- **Theme:** palette and fonts of `quant_os.viz.hrp` (`SERIES_COLORS`, `TEXT`, `FONT`) mirrored in `.streamlit/config.toml`, so app and HTML reports look identical.
- **Global controls (sidebar):** `as_of` of the artifact set (only values present in `reports/cache/`; default the latest), headline-portfolio selector (the 8 headline portfolios of Spec 09 §3 plus any of the 39 distinct ones), cost level (Spec 11 tiers, 10 bp default).

## 4. Artifact index (`quant_os.api.dashboard`)

`ArtifactIndex.scan(reports_dir) -> ArtifactIndex` lists every known artifact with `path`, `kind` (csv / parquet / html / cache-dir), `producer` (script), `as_of` (parsed from the cache key or the file), `sha256` (first 1 MB + size, for speed), `mtime`. The registry of known artifacts is a static table in the module:

| Page | Artifact(s) | Producer |
|---|---|---|
| 0 | all of the below (claims, §5) | — |
| 1 Universe & data quality | `data_quality_{runs,prices,macro,issues,coverage}.csv` | `data_quality_report.py` |
| 2 Robust risk | `risk_estimators_history.csv`, `tail_risk_history.csv`, `tail_dependence_history.csv`, `hrp_weights_history.csv` | `run_risk_phase2.py`, `run_tail_phase2.py`, `run_hrp_phase0.py` |
| 3 HMM regimes | `regime_history.csv`, `regime_features.csv`, `regime_moments_asof.csv`, `regime_allocations.csv`, `regime_allocation_summary.csv` | `run_regimes_phase4.py` |
| 4 Allocation comparator | `optimizers_{history,summary,ex_post}.csv`, `bl_{history,summary,posterior_asof}.csv`, Phase 5 cache schedules (`load_schedules`) | `run_optimizers_phase3.py`, `run_black_litterman_phase3.py`, Phase 5 cache |
| 5 Backtest & robustness | `performance_{summary,daily,tests,episodes,regimes,calibration}.csv`, `robustness_{cscv,dsr,costs,paths,wfs_daily}.csv` | `run_performance_phase5.py`, `run_robustness_phase5.py` |
| 6 Stress & Monte Carlo | `stress_{episodes,shocks,reverse,horizon_risk,backtest}.csv`, `garch_params.csv`, Spec 09 backtest cache | `run_stress_phase4.py` |

Missing optional artifacts degrade the page (section hidden, banner); missing required ones disable the page with the rebuild command. Column schemas are validated on load (pydantic model per artifact: required columns and dtypes); a schema mismatch is an error banner, not a crash.

## 5. Page 0 — Executive summary (project synthesis)

### 5.1 Content

1. **One-paragraph thesis** (static text, reviewed by the owner — Q5): what the engine does and the main conclusion.
2. **Key findings** — a list of *claims*, each a sentence with numbers filled from artifacts by a pure function, plus its source and the page that substantiates it. Proposed claims (values as of 2026-12-09 shown for review; the app recomputes them):

| # | Claim (template) | Value today | Source |
|---|---|---|---|
| C1 | Risk-based allocations cut losses vs 60/40 in 7 of 8 stress episodes (GFC replay ERC −12 to −13 % vs 60/40 −25.1 %; exception: taper 2013, ERC −5.7 % vs −0.6 %, a rates-only episode); realized max drawdown ERC policy 18.5 % vs 21.2 % (common sample) | ✓ | `stress_episodes.csv`, `performance_summary.csv` |
| C2 | …but at lower risk-adjusted return: Sharpe ERC 0.42–0.47 vs 60/40 0.78; Calmar 0.21–0.23 vs 0.43 — the drawdown cut comes from lower volatility (5.8 % vs 9.8 %), not better risk per unit | ✓ | `performance_summary.csv` |
| C3 | Breaking an ERC portfolio needs a ≈ 4σ move (10 % loss) vs 2.45σ for 60/40 and 1.6σ for the BL tilt (Mahalanobis on `21·Σ_stress`) | ✓ | `stress_reverse.csv` |
| C4 | No regime-aware variant beats its static baseline after Holm; the regime layer helps mainly through turnover (e.g. HRP policy 82 % → 27 % a year with Σ_mix) and calibrated tail forecasts (FHS-regime passes Kupiec at 95 % for 8/8 portfolios, fewer Z₂ rejections than the single pool) | ✓ | `performance_tests.csv`, `stress_backtest.csv` |
| C5 | Overfitting is limited (PBO 9.9 % over 29 trials) because the in-sample winner is almost always a static benchmark (60/40 or SPY in 94 % of splits); DSR of the best dynamic trial < 0.5 | ✓ | `robustness_cscv.csv`, `robustness_dsr.csv` |
| C6 | Frictions are second order at 1 bn USD (largest Sharpe erosion −0.08, HRP policy) and change no ranking | ✓ | `robustness_costs.csv` |
| C7 | Current risk (t = 2026-11-30): 60/40 ES 99 % 21 sessions 18.4 % under GJR-FHS vs 5.9 % historical and 7.4 % Gaussian — the elevated GARCH volatility, not the regime, drives the gap | ✓ | `stress_horizon_risk.csv`, `garch_params.csv` |
| C8 | Denoising / shrinkage effect (Phase 2): ex-post covariance accuracy and HRP weight stability vs sample covariance — **wording to be fixed after reading `optimizers_ex_post.csv` / `risk_estimators_history.csv` (Q6)** | pending | Phase 2 CSVs |

3. **Limitations** (static, from the caveats of Specs 05, 08–11): single 14-ETF USD universe and ≈ 16-year common sample; few, related stress episodes; regime model with three states and monthly cadence; FHS cannot create unseen cross-sections; 21-day 99 % backtests uninformative by construction; costs modelled, not observed; survivorship-free but ETF-proxy universe.
4. **Navigation tiles** to pages 1–6 with one headline number each.

### 5.2 Rules

- A claim is a pure function `claim(artifacts) -> Claim(text, values, source, status)`; `status = "confirmed" | "stale" | "missing" | "contradicted"`. A claim whose qualitative statement no longer holds on the current artifacts (e.g. C1 if the count of episodes where ERC loses less falls) is shown as **contradicted** with the numbers, never silently reworded (§13 T4).
- No hand-typed numbers anywhere on Page 0 except in the reviewed thesis paragraph.
- Framing rule (owner request): results that favour the static benchmarks are stated as plainly as those that favour the engine (C2, C4, C5 are deliberate).

## 6. Execution modes

### 6.1 Cache mode (default)

Everything on pages 0–6 is read from artifacts. Widgets filter, slice and re-plot (portfolio, date, horizon, α, kernel, cost level, sample) — no numerical recomputation beyond aggregation and formatting.

### 6.2 Fast interactive lane

Computations allowed in the app are those that are **pure, already tested, and finish in ≤ 2 s** (p95, on this machine) from cached inputs. Proposed set (Q7):

| Feature | Function (existing) | Input cache | Budget |
|---|---|---|---|
| Custom shock calculator: user-defined shocked assets / sizes, any weights, Σ source | `simulation.shocks.apply_shock` | Σ_stress, Σ_t, Σ_calm, Σ_mix at `t` (new small cache, §7) | ms |
| Reverse stress for any weights and loss threshold | `simulation.shocks.reverse_stress` | same | ms |
| Episode replay for custom weights | `simulation.stress.stress_replay` | returns panel (from DuckDB, read-only) | < 0.5 s |
| VaR / ES term structure and component ES for custom weights | `simulation.horizon_risk.horizon_risk` on cached path sets | FHS headline path set at `t` (new cache, §7) | < 1 s |
| Realized replay of custom static weights (buy-and-hold or monthly rebalanced) with linear costs | `backtest.replay`, `backtest.costs`, `backtest.metrics` | returns panel | < 1 s |
| Kupiec / Christoffersen / Z₂ recomputed for a sub-period of the cached backtest | `simulation.horizon_risk.backtest_stats` | Spec 09 backtest cache | < 0.5 s |

**Not allowed in the app** (CLI only, shown as the command to run): HMM fits, covariance histories, PIT weight histories, optimizer runs over history, the Spec 09 backtest, CPCV / PBO, new Monte Carlo path sets. A single-date `allocate(...)` at `t` for a user-chosen optimizer is borderline (1–10 s depending on the solver) — Q8.

Custom weights are validated (finite, sum to 1 within 1e-6 after optional normalization, bounds of the chosen constraint preset shown but not enforced unless the user picks "project to preset").

## 7. New caches (additive, written by the existing scripts)

To feed the fast lane without recomputation, `run_stress_phase4.py` writes (additive flag `--dashboard-cache`, default on; Q9):

- `reports/cache/phase4_stress/<key>/sigmas_t.npz`: `Σ_stress, Σ_t, Σ_calm, Σ_mix` (14 × 14), assets, `t`.
- `reports/cache/phase4_stress/<key>/paths_fhs.npz`: the headline FHS log-return paths `(M, 63, N)` as `float32` (10 000 × 63 × 14 ≈ 35 MB), seed and spec hash.

No other script changes. The Spec 09 CSVs and HTML are unchanged (bitwise; T3).

## 8. Export

1. **Per view:** a "Download CSV" button for the table behind every figure (the slice the user sees, with a header row stating `as_of`, filters and source artifact).
2. **HTML reports:** links / download buttons for the existing `reports/*.html` (served as files, not re-rendered).
3. **One-page synthesis:** `export_summary(artifacts) -> str` (pure) renders Page 0 (thesis, claims with sources, limitations, three key figures) as a standalone HTML in the style of the reports; also callable from a script `scripts/export_summary.py --out reports/` so it exists without the app. PDF export — Q10.

## 9. Pages (content and controls)

| Page | Views | Controls | Fast lane |
|---|---|---|---|
| 1 Universe & data quality | asset table (class, inception, coverage), coverage heatmap, DQ issues, FRED series with release lags and vintage counts | asset class, date range | — |
| 2 Robust risk | spectrum vs Marčenko–Pastur, shrinkage intensity and condition-number history, ex-post covariance accuracy by estimator, tail dependence history, HRP weights under each estimator | estimator, window, month-end | — |
| 3 HMM regimes | filtered (PIT) regime probabilities with stress episodes shaded, transition matrix, regime moments (vol / correlation per regime), regime-conditional allocations | month-end (PIT), regime | — |
| 4 Allocation comparator | weights at `t` for up to 6 strategies side by side, variance vs ES risk contributions, weight history, turnover, BL prior vs posterior | strategies, preset, month-end | (Q8) single-date allocation |
| 5 Backtest & robustness | wealth / drawdown curves, metrics table (full / common sample), ΔSharpe tests with Holm, regime-conditional performance, PBO logit histogram, IS vs OOS Sharpe, DSR / MinTRL table, cost erosion and break-even | strategies, sample, cost tier, AUM | custom static-weights replay |
| 6 Stress & Monte Carlo | episode heatmap and paths, shock heatmap by Σ source, reverse-stress distances, GARCH table, ES term structure by kernel and references, regime mix and fan chart, backtest exceedances and test table | portfolio, episode, Σ source, h, α, kernel | shock calculator, reverse stress, custom-weight ES, sub-period backtest stats |

## 10. Contracts

### 10.1 I/O (`quant_os.api.dashboard`)

```python
class Artifact(BaseModel): key: str; path: Path; kind: Literal["csv", "parquet", "html", "npz", "dir"]; producer: str
    as_of: dt.date | None; sha: str; mtime: float; required_by: tuple[int, ...]
class ArtifactIndex(BaseModel):
    artifacts: dict[str, Artifact]; reports_dir: Path
    @classmethod
    def scan(cls, reports_dir: Path = Path("reports")) -> "ArtifactIndex": ...
    def status(self) -> pl.DataFrame: ...          # key, present, as_of, stale, rebuild_command
def load_table(index: ArtifactIndex, key: str) -> pl.DataFrame: ...      # schema-validated
def load_fast_lane(index: ArtifactIndex, as_of: dt.date) -> FastLaneInputs: ...  # Σ set, FHS paths, returns panel
```

### 10.2 Pure

```python
class Claim(BaseModel): key: str; text: str; values: dict[str, float]; sources: tuple[str, ...]
    status: Literal["confirmed", "stale", "missing", "contradicted"]; page: int
def executive_claims(tables: Mapping[str, pl.DataFrame]) -> list[Claim]: ...
def export_summary(claims: Sequence[Claim], figures: Mapping[str, go.Figure], meta: SummaryMeta) -> str: ...
def custom_shock(...), custom_reverse(...), custom_horizon_risk(...), custom_replay(...): ...  # thin wrappers, §6.2
```

`dashboard/pages/*.py` call only these and `quant_os.viz.*`; they contain no numerical logic (enforced by T9).

## 11. Edge cases

| # | Case | Behaviour |
|---|---|---|
| E1 | `reports/` empty (fresh clone) | Page 0 shows the build order (ingest → DQ → … → stress) with commands; pages disabled |
| E2 | Artifacts with different `as_of` | Banner per page; Page 0 claims marked `stale` when their sources disagree |
| E3 | Cache version mismatch (code newer than cache) | Fast lane disabled for that cache; cache-mode tables still shown with a warning |
| E4 | CSV schema changed (missing column) | Section error banner naming the column; other sections render |
| E5 | Custom weights invalid (NaN, negative under long-only, sum ≠ 1) | Inline validation message; computation not run |
| E6 | Shock on an asset not in the universe / zero-variance Σ block | `apply_shock` errors surfaced as messages (`NumericalError`, `NumericalWarning` shown) |
| E7 | User selects a month-end before an asset's inception | Asset greyed out with its inception date (Spec 09 coverage rule) |
| E8 | Fast-lane call exceeds budget | Spinner, then result; logged; test T6 guards the p95 |
| E9 | Large tables (`performance_daily.csv`, ≈ 4 000 × 48) | Weekly sampling for plots (Spec 10 R6), full data in CSV export |

## 12. Determinism and performance

Fast-lane results are deterministic (fixed seeds already in the caches). Cold start (first page load, all caches) ≤ 10 s; page switch ≤ 1 s after warm-up; memory ≤ 1.5 GB (the FHS path set dominates). Measured and reported in the implementation PR.

## 13. Tests

Pure layer tests live in `tests/math_properties/` and `tests/integration/`. The app itself is tested **headless inside `pytest`** with `streamlit.testing.v1.AppTest` (no browser, no server): T8, T9 and T11 run every page script and drive its widgets programmatically, on a fixture `reports/` tree (fast, default suite) and once on the real artifacts (marked slow). `AppTest` tests are skipped with a clear reason if the optional `dashboard` extra is not installed (Q1).

| # | Test | File |
|---|---|---|
| T1 | `ArtifactIndex.scan` on a fixture `reports/` tree: presence, `as_of` parsing, staleness, rebuild commands; empty tree (E1) | `tests/integration/test_dashboard_artifacts.py` |
| T2 | Schema validation: each registered CSV loads against its model; a fixture with a dropped column yields a section error (E4) | same |
| T3 | **Reproduction:** for the current artifacts, every number shown on Page 0 and every table on pages 5–6 equals the CSV value; fast-lane `apply_shock` / `reverse_stress` / `horizon_risk` on cached inputs reproduce `stress_shocks.csv`, `stress_reverse.csv`, `stress_horizon_risk.csv` (1e-10, and within 2 MC s.e. where paths are re-read as float32) | `tests/integration/test_dashboard_reproduction.py` (slow, real artifacts) |
| T4 | Claims: on fixtures where a claim's inequality flips, status is `contradicted` and the text keeps the numbers; `missing` when a source is absent | `tests/math_properties/test_dashboard_claims.py` |
| T5 | PIT in the UI: the month-end views at `t` built from a fixture are unchanged when rows after `t` are perturbed (CLAUDE.md rule 3) | same |
| T6 | Fast-lane latency: p95 of each §6.2 function on the real caches ≤ 2 s (marked slow) | `tests/integration/test_dashboard_reproduction.py` |
| T7 | Dirty inputs of the fast-lane wrappers: NaN / negative / non-normalized weights, empty shock, singular Σ, single-asset universe, constant series (CLAUDE.md rule 4) | `tests/math_properties/test_dashboard_fastlane.py` |
| T8 | No network and no secrets: pages run under `AppTest` with sockets blocked and without `.env`; no import of `quant_os.data.settings` from `dashboard/` | `tests/integration/test_dashboard_app.py` |
| T9 | **Headless render of pages 0–6:** `AppTest.from_file` for `app.py` and each `pages/*.py` runs with `at.exception` empty, the expected headers / tables / charts present (`at.title`, `at.dataframe`, Plotly elements), on fixture artifacts and on an empty `reports/` (E1: banners, no exception); `dashboard/` contains no numpy/scipy numerical calls beyond formatting (AST check) | `tests/integration/test_dashboard_app.py` |
| T10 | `export_summary` produces valid standalone HTML containing every `confirmed` claim and its source | `tests/math_properties/test_dashboard_claims.py` |
| T11 | **Headless fast-lane controls:** under `AppTest`, set the main widgets and run — shock calculator (shocked asset, size, Σ source, weights), reverse stress (loss threshold, Σ source), custom-weight ES term structure (weights, α, h), custom replay (weights, cost tier), sub-period backtest stats (date range), sidebar `as_of` / portfolio / cost level, and the Q8 single-date allocation — each rerun completes without exception and the displayed value equals the pure-function result on the same inputs; invalid weights (E5) show the validation message and no exception | `tests/integration/test_dashboard_app.py` |

## 14. Caveats (stated in the app)

- The app displays results computed at one `as_of`; it is not a live risk system and does not refresh data.
- Fast-lane results reuse cached path sets and covariances estimated at `t`; custom portfolios are evaluated under those, not re-estimated models.
- All caveats of Specs 05 and 08–11 apply to the numbers shown; Page 0 repeats the material ones.

## 15. Open questions (owner to decide)

> **Note (2026-12-10):** the owner endorsed the dynamic Page 0 with contradiction checks, the Q6 attribution, the fast lane with the two new caches, local-only deployment and `streamlit` as an optional dependency, and added the headless `AppTest` tests (T9, T11). The table below awaits final sign-off.

| # | Question | Proposal |
|---|---|---|
| Q1 | Add `streamlit` as a runtime dependency (`uv add streamlit`) vs an optional `dashboard` extra | Optional extra `[project.optional-dependencies] dashboard = ["streamlit"]` so the engine stays lean; `uv sync --extra dashboard` |
| Q2 | Deployment: local only vs Streamlit Community Cloud | **Local only**, from the caches / CSVs under `reports/` (Tiingo licence). No Streamlit Cloud bundle in Spec 12 (owner, 2026-12-10) |
| Q3 | Where the pure dashboard logic lives | `quant_os.api.dashboard` for I/O and a new pure module `quant_os.viz.summary` for claims / export (keeps the existing package layout; no new top-level package) |
| Q4 | Page set and order | As §9, Page 0 first; pages 1–6 follow the data flow |
| Q5 | Thesis paragraph on Page 0 | Drafted by me in the implementation, reviewed and approved by the owner before merge |
| Q6 | Claim C8 (RMT / shrinkage): which metric | Ex-post covariance accuracy (Phase 2 `ex_post_evaluation`) and HRP weight turnover under LW-CC + denoise vs sample; wording fixed after reading the CSVs. Note: the Phase 5 strategies use the windowed Σ, so the "ERC/RMT vs 60/40" drawdown claim is stated for ERC, with RMT as a Phase 2 risk-estimation result |
| Q7 | Fast-lane scope | The six features of §6.2 |
| Q8 | Single-date `allocate` in the app (1–10 s) | Allowed only for ERC, HRP, GMV, Min-CVaR at the cached `t` with a spinner; MV/BL and history excluded |
| Q9 | New `--dashboard-cache` outputs of `run_stress_phase4.py` (≈ 35 MB NPZ) | Yes, default on, git-ignored with the rest of `reports/` |
| Q10 | PDF export of the synthesis | HTML only (print-to-PDF from the browser); no new PDF dependency |
| Q11 | Executive summary language | English (project convention); a Spanish version only if needed for interviews |
| Q12 | Phase 6 closure criteria | App runs locally from a fresh `reports/` build; T1–T10 green; full suite green; README "Status" updated; `v1.0.0` tag and CHANGELOG release section |

## 16. Implementation plan and acceptance

1. `quant_os.api.dashboard` (artifact registry, schemas, loaders) + T1–T2.
2. Pure claims and export (`quant_os.viz.summary`) + T4, T5, T10; `scripts/export_summary.py`.
3. `run_stress_phase4.py --dashboard-cache` (§7) and fast-lane wrappers + T3, T6, T7.
4. `dashboard/app.py` and pages 0–6, theme, sidebar + T8, T9, T11 (headless `AppTest`).
5. Measure cold start / page switch / memory (§12); README quick-start section for the app.
6. Full suite; CHANGELOG; ROADMAP Phase 6 ticked.

Acceptance: every number on Page 0 traceable and reproduced (T3), no recomputation path outside §6.2, all tests green, owner review of the thesis paragraph (Q5).

## 17. Decisions log

**2026-12-10 — APPROVED** with Q1–Q12 as proposed (§15) and these owner notes:

| # | Note | Where |
|---|---|---|
| O1 | Page 0 reads the CSVs directly with contradiction checks; Q6 attribution (drawdown reduction to ERC, RMT as a Phase 2 risk-estimation result) | §5, Q6 |
| O2 | Fast lane (≤ 2 s) with the two new caches of `run_stress_phase4.py` (`sigmas_t.npz`, `paths_fhs.npz` in `float32`) | §6.2, §7 |
| O3 | Local deployment only; no Streamlit Cloud bundle; `streamlit` as the optional `dashboard` extra | Q1, Q2 |
| O4 | Headless `AppTest` tests of pages 0–6 and of the main fast-lane controls inside `pytest` | T9, T11 |
| O5 | Claim statuses named `confirmed` / `stale` / `missing` / `contradicted` | §5.2, §10.2 |
| O6 | The `v1.0.0` tag is created on `main` after the final merge | Q12 |

## 18. Revision 1 — implementation deviations (APPROVED — 2026-12-10)

| # | Deviation | Reason | Where |
|---|---|---|---|
| R1 | `sigmas_t.npz` also stores the evaluation panel (`sessions`, `simple`, `rf`), the 39 cached PIT portfolio weights plus the 8 headline weights, and the Phase 5 optimizer inputs at `t` (`oi_cov`, `oi_corr`, historical `oi_scenarios`, universe, asset classes). Size 0.6 MB compressed. | §6.2 had episode replay and custom replay read the returns panel from DuckDB, and Q8 needs the optimizer inputs: reading DuckDB would make the app depend on the lake and its settings (`.env`). With these keys the app reads only `reports/` (T8). | §6.2, §7 |
| R2 | "Spec 09 HTML unchanged (bitwise)" is weakened to **bitwise modulo Plotly div UUIDs**: the six CSVs are byte-identical with and without `--dashboard-cache`; `stress_phase4.html` differs only in the random `<div id>` Plotly generates on every run (identical after normalizing the UUIDs). | Plotly HTML is not byte-deterministic between any two runs, with or without this change. | §7 |
| R3 | `QOS_REPORTS_DIR` environment variable selects the artifact directory (default `reports/`). | Headless tests (T8, T9, T11) run the app against a synthetic fixture tree. | §10.1, §13 |
| R4 | Sub-period backtest: the Acerbi–Székely Z₂ p-value is reported as NaN; Kupiec and Christoffersen are recomputed. | The Z₂ null distribution in Spec 09 is simulated for the full backtest only; reusing it for an arbitrary sub-period would be wrong. | §6.2 |
| R5 | The custom realized replay starts at the first month-end decision inside the chosen window and fills at its t+1 close (Spec 10 convention), so reproducing a CSV row means starting at the decision date before its first return session. | Same engine and timing as Spec 10; stated in the page caption. | §6.2, T3 |
| R6 | CSV schema inference uses the first 20 000 rows (`SCHEMA_ROWS`) instead of the full file. | Full-file inference took ≈ 7 s on `performance_daily.csv` (32 MB); the bounded scan is ≈ 0.4 s and the schema is still validated (T2). Each page loads only its own tables. | §10.1, §12 |
