# Spec 02 — Sample Covariance & Hierarchical Risk Parity (HRP)

| Field | Value |
|---|---|
| Status | **APPROVED — 2026-12-07** (decisions in §13) · Rev 1 (§14) **APPROVED — 2026-12-07** · Rev 2 (§15) **APPROVED — 2026-12-08** · Rev 3 (§16) **APPROVED — 2026-12-08** |
| Packages | `quant_os.risk` (covariance → correlation → distance), `quant_os.optimizers` (HRP), `quant_os.viz` (Plotly figures, new — Q6), `scripts/` (Phase 0 runner) |
| Depends on | Spec 00 (global conventions), Spec 01 (`load_returns`, `ReturnPanel`) |
| Delivery | **Phase 0** — closes the vertical slice: data lake → covariance → HRP → Plotly chart |
| Reference | M. López de Prado (2016), *Building Diversified Portfolios that Outperform Out-of-Sample*, J. Portfolio Management 42(4); also *Advances in Financial Machine Learning* (2018), ch. 16 |

---

## 1. Purpose

Turn a point-in-time return panel into long-only, fully invested HRP weights, and show them (current allocation + dendrogram + history) in Plotly.

HRP needs **no matrix inversion and no expected returns**: it only uses the covariance through (a) a correlation-based tree and (b) inverse-variance allocation inside a top-down bisection. That makes it a robust first optimizer for the slice and a baseline for Phase 3.

Out of scope: shrinkage / denoising (Phase 2 — this spec exposes a pluggable covariance input so they drop in later), constraints beyond long-only (Phase 3), transaction costs and performance attribution (Phase 5).

## 2. Pipeline

```
load_returns(kind="simple", as_of=t)      Spec 01
   │  ReturnPanel  T_full × N
   ▼
estimation_window(panel, t, L)            §3.1  last L sessions ending at t, eligibility, complete case
   │  X  L' × N'   (N' eligible assets)
   ▼
sample_covariance(X)                      §3.2  Σ  N'×N'   (daily, simple-return units)
   ▼
cov_to_corr(Σ)  →  ρ                      §3.3
   ▼
corr_distance(ρ) →  D, D̃                  §3.4
   ▼
hrp_weights(Σ, ρ)                         §4    linkage → quasi-diag → recursive bisection
   │  HRPResult (weights over all N, tree, order)
   ▼
viz.hrp_figures(...)                      §8    allocation + dendrogram, history, ordered heatmap
```

`hrp_weights` takes **a covariance, not returns**, so Phase 2 estimators (Ledoit-Wolf, RMT-denoised) replace `sample_covariance` without touching the optimizer.

## 3. Risk inputs (`quant_os.risk.covariance`)

### 3.1 Estimation window — `estimation_window(panel, end, length, *, min_obs=None)`

| Item | Rule |
|---|---|
| Input | `ReturnPanel` with `kind == "simple"` (Spec 00 §3: covariance fed to optimizers is on **simple** returns). `kind == "log"` → `TypeError`. |
| Window | The last `length` rows with `date ≤ end`. Default `length = 252` (`DEFAULT_COV_WINDOW`, new constant, = `TRADING_DAYS`). |
| Eligibility | Spec 00 §4.3: asset eligible iff non-NaN fraction in the window `≥ MIN_COVERAGE (0.95)` **and** `≥ min_obs` non-NaN rows (`min_obs` default = `length`·`MIN_COVERAGE`, rounded up). |
| Complete case | Keep rows where **all eligible** assets are non-NaN. Pairwise deletion is forbidden. |
| Post-check | Complete-case rows `L' ≥ min_obs`, else `InsufficientDataError`. Zero eligible assets → `InsufficientDataError`. |
| Output | `EstimationWindow` (frozen pydantic): `values (L'×N')`, `dates (L',)`, `assets (N')`, `excluded: dict[str, str]` (asset → reason), `end`, `length`. |

Ineligible assets are **not** an error: they get weight 0 downstream and are reported (§5).

### 3.2 Sample covariance — `sample_covariance(X) -> Covariance`

```
μ̂ = (1/L') · 1ᵀX                         (1×N')
Σ̂ = (1/(L'−1)) · (X − 1μ̂)ᵀ(X − 1μ̂)       unbiased, ddof = 1
```

- Daily units. Annualization (`Σ_ann = 252 · Σ̂`, Spec 00 §2) only for display; **HRP weights are invariant to it** (§7, P4).
- Matrix algebra only (`np.cov(X, rowvar=False, ddof=1)` or the explicit product) — no loops.
- Then the Spec 00 §5 guards, in a shared helper `ensure_psd(Σ)` (pure, in `quant_os.core.numerics`):
  1. symmetrize `Σ ← (Σ + Σᵀ)/2`;
  2. eigenvalues `λ`; if `λ_min < −PSD_REL_TOL · λ_max` → raise `NumericalError` (new error class); else clip negatives to 0 and rebuild;
  3. if `λ_max / max(λ_min, tiny) > CONDITION_NUMBER_WARN` → `NumericalWarning` (HRP does not invert Σ, so ill-conditioning is **not** fatal here; it is fatal for MVO later).
- `Covariance` container (frozen pydantic): `matrix (N'×N')`, `assets`, `n_obs`, `annualization_factor = 1` (daily), `estimator = "sample"`.

### 3.3 Correlation — `cov_to_corr(Σ) -> (ρ, σ)`

```
σ_i = √Σ_ii ,   ρ = diag(σ)⁻¹ Σ diag(σ)⁻¹
then: ρ ← clip(ρ, −1, 1),  diag(ρ) = 1 exactly,  ρ ← (ρ + ρᵀ)/2
```

Precondition: every `σ_i² > VAR_FLOOR` (§6, E2). Violations are handled **before** this step.

### 3.4 Distances — `corr_distance(ρ) -> D`, `distance_of_distances(D) -> D̃`

```
D_ij = √( ½ (1 − ρ_ij) )                   ∈ [0, 1]; a proper metric (López de Prado 2016, eq. 1)
D̃_ij = ‖ D_·i − D_·j ‖₂ = √( Σ_k (D_ki − D_kj)² )      "distance of distances" (paper, step 1)
```

- `D` is clipped at 0 before the square root (`1 − ρ` can be `−1e-16`).
- `D̃` is computed with `scipy.spatial.distance.pdist(D, "euclidean")` (vectorized).
- **Which one feeds the linkage is Q1.** The paper's text clusters on `D̃`; its published code passes the square `D` to `scipy.cluster.hierarchy.linkage`, which silently treats rows as observations and therefore *also* computes `D̃`. `skfolio` and most libraries cluster on `D` directly. Proposal: parameter `linkage_input: Literal["distance_of_distances", "distance"]`, default `"distance_of_distances"` (paper-faithful); the `skfolio` cross-check runs in `"distance"` mode.

## 4. HRP algorithm (`quant_os.optimizers.hrp`)

### 4.1 Stage 1 — Tree clustering

- `Z = scipy.cluster.hierarchy.linkage(condensed, method=linkage_method, optimal_ordering=False)` where `condensed = squareform(D or D̃, checks=False)`.
- `linkage_method` default **`"single"`** (paper). Allowed: `single, complete, average, ward` (Q2). `ward` requires Euclidean input, valid only with `D̃`; combining `ward` with `"distance"` raises `ValueError`.
- `Z` is the standard `(N'−1) × 4` scipy linkage matrix `[left, right, height, size]`; kept in the result for the dendrogram.

### 4.2 Stage 2 — Quasi-diagonalization

- Leaf order `π = scipy.cluster.hierarchy.leaves_list(Z)`: a depth-first traversal that puts each cluster's members contiguously, left child first. This is exactly the paper's `getQuasiDiag`; a test reproduces the paper's recursive version and checks equality (§7, P7).
- Effect: `Σ[π][:, π]` has the largest values along the diagonal (similar assets adjacent). We store `π` and the reordered correlation for the heatmap (§8).

### 4.3 Stage 3 — Recursive bisection (paper, Snippet 16.4)

Start with one cluster `C = π` and all weights `w_i = 1`. While some cluster has more than one asset, split each such cluster **by position** into halves `C₁ = C[:⌊n/2⌋]`, `C₂ = C[⌊n/2⌋:]`, and for each half compute:

```
IVP inside a cluster c:   u_c = diag(Σ_cc)⁻¹ / tr( diag(Σ_cc)⁻¹ )        (inverse-variance weights)
cluster variance:         V_c = u_cᵀ Σ_cc u_c                            (uses the full sub-block, incl. covariances)
split factor:             α = 1 − V₁ / (V₁ + V₂)
update:                   w_i ← w_i · α      for i ∈ C₁
                          w_i ← w_i · (1−α)  for i ∈ C₂
```

- Bisection is **by halves of the quasi-diagonal list**, as in the paper — not along the dendrogram's own branches (that variant is HERC / "tree bisection"; Q3).
- Implementation constraint (CLAUDE.md rule 2): the loop runs over **clusters, not dates**; it has at most `⌈log₂N'⌉` levels and `N'−1` splits. It is written level-by-level (all clusters of one level processed with numpy fancy indexing) or as a short explicit loop with a justification comment. No recursion depth issues (N' ≤ a few hundred).
- Degenerate split guard: `V₁ + V₂ = 0` cannot occur after §6 E2; assert it.

### 4.4 Output stage

1. Scatter `w` (length N') back to the full requested universe (length N), **in the caller's column order**; ineligible assets get exactly 0.
2. Spec 00 §5 clean-up, **only here**: set `|w_i| < WEIGHT_ZERO_THRESHOLD (1e-6)` to 0 and renormalize.
3. Assert `w ≥ 0`, `|Σw − 1| ≤ WEIGHT_SUM_TOL`, all finite.

## 5. Contracts

### 5.1 Public API

```python
# quant_os.risk
estimation_window(panel: ReturnPanel, end: date, length: int = DEFAULT_COV_WINDOW,
                  *, min_obs: int | None = None) -> EstimationWindow
sample_covariance(window: EstimationWindow) -> Covariance
cov_to_corr(cov: npt.NDArray[np.float64]) -> tuple[FloatArray, FloatArray]     # (ρ, σ)
corr_distance(corr: FloatArray) -> FloatArray                                  # D, N×N
distance_of_distances(dist: FloatArray) -> FloatArray                          # D̃, N×N

# quant_os.optimizers
hrp_weights(cov: Covariance, *,
            linkage_method: LinkageMethod = "single",
            linkage_input: LinkageInput = "distance_of_distances",
            universe: Sequence[str] | None = None,     # full requested universe for zero-filling
            excluded: Mapping[str, str] | None = None,
            on_degenerate: Literal["raise", "exclude"] = "raise",
            as_of: date | None = None) -> HRPResult

# quant_os.api  (I/O allowed — composes the above)
hrp_allocation(assets: Sequence[str], as_of: date, *, window: int = DEFAULT_COV_WINDOW,
               **hrp_kwargs) -> HRPResult
hrp_history(assets: Sequence[str], start: date, end: date, *, rebalance: Literal["M"] = "M",
            window: int = DEFAULT_COV_WINDOW, **hrp_kwargs) -> HRPHistory
```

### 5.2 Containers (frozen pydantic, arrays read-only, `float64`)

| Model | Fields |
|---|---|
| `HRPResult` | `as_of: date`, `assets: tuple[str, ...]` (full universe, caller order), `weights: (N,)`, `eligible: tuple[str, ...]`, `excluded: dict[str, str]`, `order: tuple[str, ...]` (quasi-diag order of eligible assets), `linkage: (N'−1, 4)`, `covariance: (N', N')` daily, `correlation: (N', N')`, `risk_contributions: (N,)` = `w ⊙ Σw / wᵀΣw` (sums to 1; display only), `n_obs: int`, `params: dict` (method, input, window). |
| `HRPHistory` | `dates: (K,)` rebalance (decision) dates, `assets: (N,)`, `weights: (K, N)`, `results: tuple[HRPResult, ...]`. Weights at row `k` are the **decision** at `dates[k]`; per Spec 00 §4.4 they would be executed at the close of the next session — the chart labels them as decision dates. |

### 5.3 Units and types
Returns: simple, decimals, daily. Covariance: daily simple-return units. Weights: fractions of NAV, long-only, sum 1. All arrays `float64` (Spec 00 §5). Asset order is preserved end to end (Spec 00 §6).

## 6. Edge cases

| # | Case | Behaviour |
|---|---|---|
| E1 | **Single eligible asset** (N' = 1) | `w = [1]`, `linkage` shape `(0, 4)`, no clustering; dendrogram skipped in the chart. N' = 0 → `InsufficientDataError`. |
| E2 | **Zero / near-zero variance** (`σ_i² ≤ VAR_FLOOR`) | Default **raise `DegenerateAssetError`** (new) naming the asset(s): IVP would put ~100% on a constant series and `ρ` is undefined. Option `on_degenerate="exclude"` drops it with reason `"zero_variance"` (Q4). `VAR_FLOOR = 1e-14` (daily σ ≈ 1e-7, i.e. ~0.00016% annual vol) — a new Spec 00 constant. |
| E3 | **Low but legitimate variance** (e.g. a T-bill ETF later) | No special case. IVP concentrates weight there by design; a `NumericalWarning` fires only if conditioning > `1e10`. |
| E4 | **Identical assets** (`ρ_ij = 1`, `D_ij = 0`) | Valid. They merge at height 0. Ties in linkage are broken deterministically by the canonical ordering (E8). Note: HRP does **not** guarantee equal weights to identical assets in general — bisection by halves can place them in different halves at different depths; equality holds only when they form the whole split (e.g. N' = 2). |
| E5 | **Near-collinear / singular Σ** (`T' ≤ N'` or exact linear combinations) | HRP never inverts Σ → still returns valid weights. `ensure_psd` repairs tiny negative eigenvalues, `NumericalWarning` on conditioning. Only a genuinely non-PSD input (large negative eigenvalue — only possible with an externally supplied Σ) raises `NumericalError`. |
| E6 | **Short window** (`L' < min_obs` after complete case) | `InsufficientDataError` — never a partial result (Spec 00 §4.3). |
| E7 | **NaNs** — leading (late listing), trailing (delisting), interior (gap > 5 days) | Handled by eligibility + complete case (§3.1). An asset < 95% coverage → weight 0 with reason `"coverage"`; otherwise its NaN rows remove that date for all eligible assets. |
| E8 | **Column permutations / ties** | Internally assets are sorted by `asset_id` before clustering; results are scattered back to the caller's order. Output is therefore **exactly** invariant to input column order, including tie cases (Q5). |
| E9 | **Negative correlations** (e.g. SPY/TLT) | `D` up to 1; no special treatment. |
| E10 | **Non-finite input** (inf in returns) | `ValueError` at `estimation_window`. |

## 7. Tests

Run with `uv run pytest tests/math_properties/test_hrp.py tests/math_properties/test_covariance.py -q` (CLAUDE.md rule 5). `hypothesis` generators: random PSD matrices `Σ = AᵀA + εI` and random return panels (N ∈ 1..12, L ∈ N+2..400), seeded with `DEFAULT_SEED`.

### 7.1 Mathematical properties (`tests/math_properties/test_hrp.py`)

| ID | Property |
|---|---|
| P1 | `w_i ≥ 0` for all i (no shorting). |
| P2 | `|Σw − 1| ≤ 1e-8`; all weights finite. |
| P3 | **Permutation invariance:** for any permutation `P` of columns, `hrp(PΣPᵀ) = P·hrp(Σ)` to `1e-12`. Also checked on the internal core *without* the E8 canonical sort, on tie-free inputs, to prove the algorithm itself (not just the sort) is order-free. |
| P4 | **Scale invariance:** `hrp(cΣ) = hrp(Σ)` for `c ∈ (1e-6, 1e6)` — so annualization never changes weights. |
| P5 | **Diagonal Σ ⇒ HRP = inverse-variance portfolio** exactly: `w_i = σ_i⁻² / Σ_j σ_j⁻²`, for any tree (closed-form derivation in test docstring). |
| P6 | **Two assets:** `w₁ = σ₂² / (σ₁² + σ₂²)` regardless of `ρ`. |
| P7 | `leaves_list(Z)` equals the paper's recursive `getQuasiDiag` on random linkages. |
| P8 | Hand-computed 4-asset example (two correlated pairs) matches to `1e-12`; numbers derived in the test docstring. |
| P9 | Duplicated asset (`ρ = 1`) → valid weights, no error; with N' = 2 identical assets, `w = (½, ½)`. |
| P10 | `risk_contributions` sum to 1 and are ≥ 0 when all pairwise covariances are ≥ 0. |
| P11 | `D` is a metric: symmetric, zero diagonal, triangle inequality (hypothesis). |
| P12 | `sample_covariance` equals `np.cov(ddof=1)` to `1e-12`, is symmetric, PSD per Spec 00 §5. |

### 7.2 Dirty data (`tests/math_properties/test_covariance.py`, `test_hrp.py`)
Leading / trailing / interior NaNs (E7); constant series (E2, both modes); identical and near-collinear assets (E4, E5); `T' < N'` singular Σ (E5, via small `min_obs` override); window shorter than `min_obs` (E6); single asset (E1); `kind="log"` rejected; inf rejected (E10); externally supplied non-PSD matrix raises.

### 7.3 Point-in-time (`tests/integration/test_hrp_pipeline.py`)
- **Look-ahead guard** (Spec 00 §7 fixture): perturbing any return after `t` leaves `hrp_allocation(as_of=t)` and every row `≤ t` of `hrp_history` unchanged.
- `hrp_history` calls `load_returns(..., as_of=t_k)` per rebalance date (Spec 01 R4: forward-fill decisions must not see later prints).
- End-to-end on the fixture DuckDB used by Spec 01 tests: returns a valid `HRPResult` for all 5 ETFs.

### 7.4 Reference cross-check (`tests/reference/test_hrp_vs_skfolio.py`, dev-only)
Same `Σ`, `linkage_method="single"`, `linkage_input="distance"` → weights equal to `skfolio.optimization.HierarchicalRiskParity` within `1e-8` (ARCHITECTURE.md). Any disagreement is a bug until explained here.

## 8. Visualization & Phase 0 runner

### 8.1 `quant_os.viz.hrp` (pure: data in, `plotly.graph_objects.Figure` out, no I/O)

| Function | Figure |
|---|---|
| `allocation_figure(result: HRPResult)` | Two panels: **dendrogram** (from `linkage`, leaves in quasi-diag order, heights = linkage distance) aligned over a **bar chart** of weights in the same order; hover shows weight, annualized vol `√(252·Σ_ii)` and risk contribution. Satisfies the roadmap item "weights + dendrogram". |
| `weights_history_figure(history: HRPHistory)` | **Stacked area** of weights per rebalance date (sums to 100%), one fixed color per asset across all figures. |
| `correlation_figure(result: HRPResult)` | Heatmap of `ρ` in **original** vs **quasi-diagonal** order, side by side — shows what stage 2 does. |

Display rules from Spec 00 §5: weights 4 decimals, vol/returns as % with 2 decimals, never rounded internally. Dendrogram built from `scipy.cluster.hierarchy.dendrogram(no_plot=True)` coordinates drawn as Plotly traces (no `plotly.figure_factory` dependency on scipy defaults).

### 8.2 `scripts/run_hrp_phase0.py`

```
uv run python scripts/run_hrp_phase0.py --as-of 2026-12-07 --window 252 --out reports/
```

1. `hrp_allocation(["SPY","TLT","GLD","EFA","VNQ"], as_of)` → `allocation_figure`, `correlation_figure`.
2. `hrp_history(..., start=2006-01-01, end=as_of, rebalance="M")` — month-end NYSE sessions (≈ 250 dates; first one needs 252 sessions of history after 2005-01-03) → `weights_history_figure`.
3. Writes `reports/hrp_phase0.html` (all three figures, self-contained) and `reports/hrp_weights_history.csv`. `reports/` is git-ignored.
4. Prints the current allocation table to stdout.

This closes Phase 0's remaining roadmap items.

## 9. New constants, errors and dependencies

- `quant_os.core.constants`: `DEFAULT_COV_WINDOW = TRADING_DAYS`, `VAR_FLOOR = 1e-14` (Spec 00 revision needed — Q7).
- `quant_os.core.errors`: `NumericalError`, `DegenerateAssetError`.
- `quant_os.core.numerics`: `ensure_psd`, `condition_number`.
- Runtime: `uv add scipy plotly`. Dev: `uv add --dev skfolio`.
- `.gitignore`: add `reports/`.

## 10. Vectorization & look-ahead compliance

| Rule | How |
|---|---|
| No loops over dates | Window slicing, eligibility, complete case and covariance are array ops. |
| Allowed loops | (a) bisection over clusters (§4.3, ≤ N'−1 iterations); (b) `hrp_history` over rebalance dates (≈ 250, a small discrete set — ARCHITECTURE.md). Both carry a justification comment. |
| Point-in-time | Each rebalance uses `load_returns(as_of=t_k)` and a window ending at `t_k`; covariance never sees `date > t_k`. Guard test in §7.3. |

## 11. Acceptance criteria

1. All tests in §7 green; `skfolio` cross-check within `1e-8`.
2. `scripts/run_hrp_phase0.py` runs on the production DuckDB and writes the HTML report.
3. `ROADMAP.md` Phase 0 items ticked; `CHANGELOG.md` updated.

## 12. Open questions (owner to decide)

| # | Question | Proposal |
|---|---|---|
| Q1 | Linkage on `D` or on `D̃` (distance of distances)? | Default `D̃` (paper-faithful), `D` available and used for the `skfolio` cross-check. |
| Q2 | Default linkage method | `single` (paper). Known for chaining on large universes; revisit with `ward`/`average` when the universe grows in Phase 1. |
| Q3 | Bisection: halves of the quasi-diagonal list (paper) vs along the dendrogram branches | Halves (paper). Tree-based split belongs to HERC in Phase 3. |
| Q4 | Zero-variance asset: raise or exclude? | Raise by default; `on_degenerate="exclude"` opt-in. |
| Q5 | Canonical sort by `asset_id` to make ties deterministic | Yes (E8). |
| Q6 | New package `quant_os.viz` for figures (not in the CLAUDE.md layout) vs putting them in `dashboard/` | New `quant_os.viz` — reusable by the script now and Streamlit in Phase 6; update CLAUDE.md layout. |
| Q7 | Covariance window and rebalance frequency for the history chart | 252 sessions, month-end rebalance. `VAR_FLOOR = 1e-14` and `DEFAULT_COV_WINDOW` added to Spec 00 as a minor revision. |
| Q8 | `hrp_history` reloads data per date (`as_of=t_k`, strict PIT) vs one load sliced per date (faster, leaks forward-fill decisions near `t_k`) | Strict per-date load. ~250 recomputations on 27k rows is seconds. |

## 13. Decisions log

All open questions of §12 resolved by the project owner on 2026-12-07, **each proposal accepted as written**:

| # | Decision |
|---|---|
| Q1 | Linkage on `D̃` by default; `linkage_input="distance"` available and used for the `skfolio` cross-check. |
| Q2 | `linkage_method="single"` by default. |
| Q3 | Bisection by halves of the quasi-diagonal order; HERC deferred to Phase 3. |
| Q4 | Zero variance raises `DegenerateAssetError` by default; `on_degenerate="exclude"` opt-in. |
| Q5 | Canonical sort by `asset_id` for deterministic tie-breaking. |
| Q6 | New package `quant_os.viz`; CLAUDE.md layout updated. |
| Q7 | 252-session window, month-end rebalance; `VAR_FLOOR = 1e-14` and `DEFAULT_COV_WINDOW` added to Spec 00 (Rev 1). |
| Q8 | Strict history: `load_returns(as_of=t_k)` at every rebalance date. |

Also approved: runtime dependencies `scipy`, `plotly`; dev dependency `skfolio`; `reports/` git-ignored.

## 14. Revision 1 — implementation findings (APPROVED 2026-12-07)

Raised while implementing. Neither changes the algorithm or any approved decision; both correct claims about **tests**.

| # | Section | Change | Evidence |
|---|---|---|---|
| R1 | §7.1 P3 | Drop the second clause ("checked on the internal core *without* the E8 canonical sort … the algorithm itself is order-free"). It is **false**: the leaf order of `leaves_list` depends on input indices, and bisection by halves depends on the leaf order, so the paper's HRP is *not* permutation invariant by itself. Replaced by: (a) the public `hrp_weights` is exactly invariant thanks to E8 (unchanged, holds to 1e-12); (b) the core's **tree** is invariant: the cophenetic distance matrix of the linkage is equivariant under permutation on tie-free inputs. | Random 6-asset Σ, seed 42: core weights differ by 0.125 under a permutation; leaf orders `A F D E B C` vs `A F E D B C`. |
| R2 | §7.4 | The `skfolio` reference config is `HierarchicalRiskParity(distance_estimator=PearsonDistance(), seriation_estimator=HierarchicalSeriation(HierarchicalClustering(linkage_method=SINGLE), optimal_ordering=False))`, with return columns passed in canonical (sorted) order. `skfolio` 1.15 applies optimal leaf ordering by default, which changes the bisection halves. | With that config, max abs weight difference ≤ 6e-17 on 5 random universes; with skfolio defaults, 0.27. |

## 15. Revision 2 — pluggable robust covariance (APPROVED 2026-12-08)

Raised by Spec 04 (Q7, Q9). **Additive only**: every default reproduces Phase 0/1 output bit for bit; no approved decision changes.

| # | Section | Change |
|---|---|---|
| R1 | §5.2 | `Covariance` gains `spec: CovarianceSpec` (default sample), `is_singular: bool = False`, `diagnostics: EstimatorDiagnostics \| None = None`; `estimator` holds `CovarianceSpec.label()` (`"sample"` by default). Definitions in Spec 04 §9.3. |
| R2 | §5.1 | `hrp_allocation` and `hrp_history` gain `estimator: CovarianceSpec = CovarianceSpec()` and `cluster_estimator: CovarianceSpec \| None = None`. The window is passed to `estimate_covariance(window, estimator)` (Spec 04) instead of `sample_covariance`. `HRPResult.params` records `estimator` and `cluster_estimator` labels. |
| R3 | §4.1, §5.1 | `hrp_weights(..., clustering_corr: ArrayLike \| None = None)`: an `N' × N'` correlation indexed like `cov.assets` (symmetric, finite, unit diagonal, entries in `[−1, 1]`; else `ValueError`). When given, **stage 1 (tree)** uses it instead of `corr(cov)`; stages 2–3 (quasi-diagonal order and bisection) are unchanged and still use `cov`. Rows/columns of excluded degenerate assets are dropped consistently. `HRPResult.correlation` remains `corr(cov)`. This is the López de Prado (MLAM §2.6) use of a detoned correlation: clustering only. With `cluster_estimator` set, the API builds `clustering_corr` from `estimate_covariance(window, cluster_estimator)` on the same window. |
| R4 | §7 | New tests: default `estimator` reproduces Phase 0 weights bitwise; `clustering_corr = corr(cov)` gives identical weights to the default; a `clustering_corr` with a different tree changes `order` but keeps P1, P2, P4; malformed `clustering_corr` raises. |

## 16. Revision 3 — log-return estimation windows (APPROVED 2026-12-08)

Raised by Spec 05 (Q1). **Additive only**: the default reproduces every existing window bit for bit.

| # | Section | Change |
|---|---|---|
| R1 | §3.1 | `estimation_window(panel, end, length, *, min_obs=None, kind: ReturnKind = "simple")`: raises `TypeError` unless `panel.kind == kind`. Eligibility (Spec 00 §4.3) and complete case are unchanged and shared by both kinds. |
| R2 | §5.2 | `EstimationWindow` gains `kind: ReturnKind = "simple"`. Covariance estimators (Spec 02/04) require `window.kind == "simple"`; dependence and tail functions (Spec 05) require `"log"`. |
| R3 | §7 | New tests: default call bitwise unchanged; `kind="log"` on a log panel gives the same rows/assets as the simple window of the same prices; kind mismatch raises `TypeError`. |

