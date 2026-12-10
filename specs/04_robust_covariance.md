# Spec 04 — Robust Covariance: Shrinkage, EWMA, RMT Denoising & Detoning

| Field | Value |
|---|---|
| Status | **APPROVED — 2026-12-08** (decisions in §15) · together with Spec 02 Rev 2 · Rev 1 (§16) **APPROVED — 2026-12-08** · Rev 2 (§17) **APPROVED — 2026-12-09** |
| Packages | `quant_os.risk` (estimators, diagnostics, evaluation), `quant_os.viz` (risk figures), `quant_os.api` (estimator selection), `scripts/` (Phase 2 risk report) |
| Depends on | Spec 00 (conventions), Spec 01/03 (`load_returns`, 14-ETF universe), Spec 02 (`estimation_window`, `Covariance`, `hrp_weights`) |
| Delivery | **Phase 2**, roadmap items 1, 2 and 4 (shrinkage, RMT denoising/detoning, validation). Item 3 (copulas) → Spec 05 (Q1). |
| References | Ledoit & Wolf (2003) *Improved estimation of the covariance matrix of stock returns…*, J. Empirical Finance 10; Ledoit & Wolf (2004) *A well-conditioned estimator for large-dimensional covariance matrices*, J. Multivariate Analysis 88; Chen, Wiesel, Eldar & Hero (2010) *Shrinkage algorithms for MMSE covariance estimation*, IEEE TSP 58 (OAS); Marčenko & Pastur (1967); Laloux, Cizeau, Bouchaud & Potters (1999), PRL 83; López de Prado (2020) *Machine Learning for Asset Managers*, ch. 2 (MLAM); J.P. Morgan (1996) *RiskMetrics — Technical Document* |

---

## 1. Purpose

Replace the sample covariance of Spec 02 with **better-conditioned, less noisy** estimates, without touching any optimizer:

```
EstimationWindow ──▶ estimate_covariance(window, spec) ──▶ Covariance ──▶ hrp_weights (unchanged)
                                                                      └─▶ Phase 3 optimizers (NCO, MVO, ERC…)
```

With 14 assets and 252 sessions (`q = T/N ≈ 18`) the sample covariance is not singular, but (a) its correlation structure carries noise that changes HRP's tree from month to month, (b) Phase 3 optimizers that **invert** Σ (MVO, NCO, Black-Litterman) amplify that noise, and (c) the universe will grow. This spec delivers estimators that are drop-in `Covariance` producers, the diagnostics to see what each does, and the evidence (tests + report) that they are correct.

**Non-goals:** copulas and tail dependence (Spec 05, Q1); estimators that combine assets with unequal history lengths (Stambaugh 1997; Q8); expected-return estimation; factor models; GARCH/DCC.

## 2. Notation

| Symbol | Meaning |
|---|---|
| `X` | `T × N` complete-case window of **simple** daily returns (Spec 02 §3.1). Inside this spec `T ≡ L'`, `N ≡ N'` (eligible assets). |
| `μ̂ = (1/T)·1ᵀX` | sample mean; `Y = X − 1μ̂` demeaned returns, rows `y_t` |
| `S = YᵀY / T` | **MLE** sample covariance (ddof = 0) — the input of every shrinkage formula, as in the papers |
| `Ŝ = YᵀY / (T−1)` | unbiased sample covariance of Spec 02 (ddof = 1) |
| `s_ij`, `D = diag(√s_ii)`, `R = D⁻¹SD⁻¹` | entries, volatilities, sample correlation |
| `‖A‖²_F = tr(AAᵀ)` | Frobenius norm (unnormalized unless stated) |
| `q = T_eff / N` | observations per asset; `T_eff = T` except EWMA (`N_eff`, §5.3) |
| `δ ∈ [0, 1]` | shrinkage intensity toward a target `F`: `Σ = δF + (1−δ)S` |

## 3. Pipeline and composition

Every estimator is the composition of at most three stages, all pure, all matrix algebra (CLAUDE.md rule 2):

```
window (X, T×N)
   │  §4  degenerate guard (VAR_FLOOR) — BEFORE any estimator
   ▼
base ∈ { sample | ledoit_wolf(target) | oas(target) | ewma(half_life) }      §5
   │  Σ_base, plus T_eff
   ▼
[optional] rmt_denoise(method, mp_fit, α)  on corr(Σ_base), q = T_eff/N      §6.1–6.3
   ▼
[optional] detone(n_markets)                                                  §6.4
   ▼
ensure_psd (Spec 00 §5) → scale convention (§5.5) → Covariance + EstimatorDiagnostics
```

The configuration is a frozen pydantic discriminated union, `CovarianceSpec` (§9), so the exact estimator used is serializable into `HRPResult.params` and the report.

## 4. Degenerate guard (applies to every estimator)

A constant series (`s_ii ≤ VAR_FLOOR`, Spec 00 Rev 1) must be handled **before** estimation, not after:

- Identity-target shrinkage (§5.1) gives it variance `δ·μ̄ > 0` — a **spurious** variance that would hide it from `hrp_weights`' own degenerate check (Spec 02 E2) and give it a large IVP weight.
- Correlation-space estimators (§5.1 diagonal/CC targets, §6) divide by `√s_ii`.

Rule: `estimate_covariance(..., on_degenerate="raise")` raises `DegenerateAssetError` naming the asset(s) (default, consistent with Spec 02 Q4); `"exclude"` drops them, records reason `"zero_variance"` in `Covariance.excluded`, and estimates on the rest. The test in §11.2 D6 proves the spurious-variance hazard exists for identity-target LW without the guard.

## 5. Base estimators (`quant_os.risk.shrinkage`, `quant_os.risk.ewma`)

### 5.1 Ledoit-Wolf — `ledoit_wolf(X, target)`

Common form: `Σ_LW = δ* F + (1 − δ*) S`, with `δ*` the consistent estimate of the Frobenius-optimal intensity.

**(a) `target="identity"` — LW 2004 (scikit-learn `LedoitWolf`)**

```
F = μ̄ I,                  μ̄ = tr(S)/N
d² = ‖S − μ̄I‖²_F
b̄² = (1/T²) Σ_t ‖y_t y_tᵀ − S‖²_F
b² = min(b̄², d²)
δ* = b² / d²              (δ* = 0 if d² = 0)
```

Vectorized: `Σ_t ‖y_t y_tᵀ − S‖²_F = Σ_t ‖y_t‖⁴ − T‖S‖²_F` (expanding the square; uses `(Y∘Y).sum(1)`), no loop over `t`.
Property: equivariant to a **global** rescaling and to rotations, **not** to per-asset rescaling — it pulls every variance toward the cross-sectional mean `μ̄`. In our universe the variance ratio EEM/SHY is O(10²), so this target materially distorts the variances HRP uses for inverse-variance allocation (§14 Q3).

**(b) `target="diagonal"` — LW 2004 in correlation space**

Apply (a) to standardized returns `Z = Y D⁻¹` (so `μ̄ = 1`, `S_Z = R`), giving `R_LW = δ* I + (1 − δ*) R`; then `Σ = D R_LW D`. Equivalent to target `F = diag(S)`: **variances are exactly the sample variances**, only correlations shrink toward 0. `D` is treated as known (estimation error of `D` ignored in `δ*`; documented approximation, same as skfolio/sklearn applied to standardized data).

**(c) `target="constant_correlation"` — LW 2003 ("Honey, I shrunk…")**

```
r̄ = (2 / (N(N−1))) Σ_{i<j} r_ij
F_ii = s_ii ,   F_ij = r̄ √(s_ii s_jj)

π_ij  = (1/T) Σ_t (y_ti y_tj − s_ij)²                     π̂ = Σ_{i,j} π_ij
ϑ_ii,ij = (1/T) Σ_t (y_ti² − s_ii)(y_ti y_tj − s_ij)
ρ̂ = Σ_i π_ii + Σ_{i≠j} (r̄/2) ( √(s_jj/s_ii) ϑ_ii,ij + √(s_ii/s_jj) ϑ_jj,ij )
γ̂ = ‖F − S‖²_F
κ̂ = (π̂ − ρ̂) / γ̂ ,         δ* = max(0, min(1, κ̂ / T))      (δ* = 0 if γ̂ = 0)
```

Vectorized with matrix products only (`Y∘k` = elementwise power):

```
π  = ((Y∘2)ᵀ(Y∘2))/T − S∘S
ϑ  = ((Y∘3)ᵀ Y)/T − diag(S)·S        ( ϑ[i,j] = ϑ_ii,ij )
```

Variances are preserved (`F_ii = s_ii`); correlations shrink toward their average. Per-asset scale equivariant. This is the finance-canonical target (§14 Q3 proposal: default).

### 5.2 Oracle Approximating Shrinkage — `oas(X, target)`

`target ∈ {"identity", "diagonal"}` (diagonal = apply to `Z`, as in §5.1b). Identity target `F = μ̄I`:

```
δ* = min(1, ( tr(S²) + tr²(S) ) / ( (T+1) ( tr(S²) − tr²(S)/N ) ))     (δ* = 1 if denominator = 0)
```

This is the formula implemented by scikit-learn ≥ 1.3 (`sklearn.covariance.oas`), verified numerically while drafting. **It differs from eq. (23) as printed in Chen et al. (2010)**, `((1−2/N)tr(S²)+tr²(S)) / ((T+1−2/N)(tr(S²)−tr²(S)/N))`: on a random 60×8 Gaussian panel (seed 42) sklearn gives `δ = 0.14198`, eq. (23) gives `0.13494`. See Q5. OAS assumes Gaussian returns; it is kept as a second, independently derived shrinkage for robustness checks, not proposed as default.

### 5.3 EWMA — `ewma(X, half_life)` *(not in the roadmap — Q2)*

```
λ = 2^(−1/h)                                     h = half-life in sessions
w_k = (1−λ) λ^k / (1 − λ^T),   k = 0 … T−1       k = 0 is the most recent row of the window
Σ_EW = Σ_k w_k x_{T−k} x_{T−k}ᵀ   = Xᵀ diag(w_rev) X       (assume_centered: no demeaning, RiskMetrics)
N_eff = (Σw)² / Σw² = (1−λ^T)² (1−λ²) / ( (1−λ)² (1−λ^{2T}) )   → (1+λ)/(1−λ) as T → ∞
```

- Weights are normalized **within the truncated window**; this equals skfolio's zero-initialized recursion with its per-asset bias correction `1/(1−λ^n)` when every asset has `n = T` observations — which the complete-case window guarantees (§7). Verified while drafting: max abs difference `1.4e-19` vs `EWCovariance(half_life=63, assume_centered=True, window_size=252)` on a 252×6 panel.
- Defaults: `h = 63` sessions (one quarter) → `λ = 0.98906`, `N_eff ≈ 160.4` for `T = 252` (181.8 untruncated). RiskMetrics' `λ = 0.94` (`h ≈ 11.2`, `N_eff ≈ 32`) is allowed but triggers `NumericalWarning` if `N_eff < 2N` (q_eff < 2).
- `T_eff = N_eff` is what §6 uses for `q`.

### 5.4 Sample (existing)

Spec 02 §3.2, unchanged; exposed through the same `CovarianceSpec` as `kind="sample"` so `estimate_covariance(window)` with the default spec reproduces Phase 0/1 results **bit for bit** (§11.4 I3).

### 5.5 Scale convention

All shrinkage formulas are written on `S` (ddof = 0), as in the papers and in scikit-learn. Proposal (Q4): multiply the final shrinkage estimate by `T/(T−1)` so every estimator reports in the **same unbiased scale as Spec 02**; then `δ = 0` reproduces `sample_covariance` exactly, and reference comparisons rescale scikit-learn's output by the same factor. HRP and any ratio-based metric are invariant to this constant (Spec 02 P4). EWMA keeps its normalized-weights scale (no ddof notion).

## 6. Random Matrix Theory (`quant_os.risk.rmt`)

Operates on the **correlation** `C = corr(Σ_base)` (Spec 02 `cov_to_corr`) and rebuilds `Σ = D C' D` with the base estimator's volatilities `D`. Variances are therefore never changed by §6.

### 6.1 Marčenko-Pastur law

For an `N`-dimensional i.i.d. noise correlation with variance `σ²` and `q = T_eff/N`:

```
λ± = σ² (1 ± √(1/q))²
f(λ) = q / (2π σ² λ) · √( (λ+ − λ)(λ − λ−) ),   λ ∈ [λ−, λ+]
```

For `q < 1` (N > T) the law has an extra point mass `(1 − q)` at 0; `f` above integrates to `q` in that case. Reference numbers for our universe (`N = 14`, `T = 252`, `σ² = 1`): `q = 18`, `λ− = 0.584`, `λ+ = 1.527`.

### 6.2 Fitting the noise variance `σ²` — `mp_fit`

| Option | Rule |
|---|---|
| `"kde"` (MLAM snippet 2.4; skfolio parity) | `σ̂² = argmin_{σ² ∈ [1e-5, 1−1e-5]} Σ_{x ∈ G} (f̂_KDE(x) − f(x; σ²))²`, `G` = 1000 points evenly spaced in `[λ−(σ²), λ+(σ²)]`, `f̂_KDE(x) = (1/(N b √(2π))) Σ_i exp(−(x−λ_i)²/(2b²))` with `b = RMT_KDE_BANDWIDTH = 0.01`, solved by `scipy.optimize.minimize(method="L-BFGS-B", x0=0.5)`. KDE written in numpy (broadcast `G × N`), no scikit-learn at runtime. |
| `"laloux"` (Laloux et al. 1999) | `σ̂² = 1 − λ_1 / N` — removes the variance explained by the market mode; closed form, deterministic. |

Caveat that the spec states plainly: with `N = 14` the KDE is fitted to **14 points**; the fit is fragile and the MP law is an asymptotic (`N, T → ∞`) result. The report (§10) shows both fits on every rebalance date so the owner can judge (Q6).

### 6.3 Denoising — `rmt_denoise(C, q, method, mp_fit, alpha)`

Eigen-decomposition `C = V Λ Vᵀ`, `λ_1 ≥ … ≥ λ_N`; signal count `k = #{ i : λ_i > λ+(σ̂²) }`.

| `method` | Rule |
|---|---|
| `"constant_residual"` (MLAM snippet 2.5; default) | `λ̃_i = λ_i` for `i ≤ k`; `λ̃_i = (1/(N−k)) Σ_{j>k} λ_j` for `i > k` (trace preserved). `C̃ = V Λ̃ Vᵀ`. |
| `"targeted_shrinkage"` (MLAM snippet 2.6) | `C̃ = V_s Λ_s V_sᵀ + α V_n Λ_n V_nᵀ + (1−α) diag(V_n Λ_n V_nᵀ)`, `α ∈ [0, 1]` (default 0). |

Then renormalize to unit diagonal: `C' = diag(C̃)^{-½} C̃ diag(C̃)^{-½}`, symmetrize, `ensure_psd`.

Edge rules: `k = 0` with `constant_residual` → `C' = I` (pure noise ⇒ no correlation information); `k = N` (no noise eigenvalue) → `C' = C` unchanged, diagnostic `n_factors = N`. `N' < RMT_MIN_ASSETS` (proposal: 4) → pass-through (`C' = C`) with diagnostic `rmt_skipped="small_n"` and a `NumericalWarning` (Q6). Constant-residual eigenvalues are all `> 0` whenever `tr(C) − Σ_{i≤k}λ_i > 0`, so the result is **positive definite** even when `C` is singular (N > T).

### 6.4 Detoning — `detone(C', n_markets)`

```
C_dt = C' − Σ_{i ≤ m} λ̃_i v_i v_iᵀ ,      m = n_markets (default 1)
C_dt ← diag(C_dt)^{-½} C_dt diag(C_dt)^{-½}
```

- Removes the market mode(s), amplifying sector/cluster structure (MLAM §2.6). The result has rank `N − m`: **singular by construction**. The `Covariance` is flagged `is_singular=True`, `ensure_psd` is called with `warn_condition=False` (the condition number is recorded in diagnostics instead), and every consumer that inverts Σ must reject a singular covariance (Phase 3 contract).
- Guard: any `diag(C_dt)_ii ≤ 1e-12` before renormalization (an asset fully explained by the market mode) → `NumericalError`.
- **Spectral-gap guard (Rev 2).** The removed subspace must be a complete, well-separated eigenspace. Detoning is **skipped** — `C'` returned unchanged, diagnostic `detone_skipped="no_market_mode"`, a `NumericalWarning`, `is_singular=False` — when either
  (i) detone follows denoise and `k < n_markets` (fewer signal eigenvalues than market modes to remove), or
  (ii) `λ_m − λ_{m+1} ≤ DETONE_GAP_TOL · λ_1` with `DETONE_GAP_TOL = 1e-6` (eigenvalues of `C'`, descending).
  Rationale: inside a degenerate eigenspace `eigh` returns an arbitrary basis, so a partial projector `Σ_{i≤m} v_i v_iᵀ` is not a function of `C'` (it depends on LAPACK, column order and round-off) and P3/P8 fail by O(1). Eigenvector perturbation is ≈ `ε_mach·λ_1/gap`, so a relative gap of `1e-6` bounds it at ≈ `2e-10`, inside the RMT tolerance of P3 (`1e-9`). Typical trigger: `constant_residual` denoise with `k = 0` gives `C' = I`.
- MLAM recommends detoned matrices for **clustering**, not for allocation. Q7 proposes using them only for HRP's tree.

## 7. Late entrants (HYG, EMB, DBC) and varying universes

Nothing new is invented: eligibility and complete case remain Spec 00 §4.3 / Spec 02 §3.1, applied **before** any estimator.

- An asset enters a window ending at `t` only when it has ≥ 95% non-NaN returns and ≥ `min_obs` (= 240 for `L = 252`) rows. Approximate first eligible month-ends (to be confirmed by an integration test on the production DuckDB): **DBC ≈ 2007-01**, **HYG ≈ 2008-03**, **EMB ≈ 2008-12**. Before that they get weight 0 with reason `"coverage"`; N' grows 11 → 14.
- In the window where an asset first becomes eligible, its leading NaN rows (≤ 12) **remove those dates for all assets** (complete case), so `T` is between 240 and 252 and `q = T/N'` changes with both. All estimators receive the actual `T` and `N'`; `δ*`, `λ±` and `N_eff` are recomputed per window — never cached across dates.
- Discontinuity: the month an asset enters, every other asset's covariance can jump (different rows, different shrinkage target `r̄`/`μ̄`, different `q`). The report plots `N'_t` and `q_t` next to `δ_t` and HRP turnover so these jumps are attributable (§10).
- Because EWMA runs on the same complete-case window, every asset has exactly `T` observations and no late-listing bias correction is needed (§5.3).

## 8. Edge cases

| # | Case | Behaviour |
|---|---|---|
| E1 | `N' = 1` | All estimators return the base variance as `1×1` (LW/OAS: `δ* = 0` by definition, matching scikit-learn); RMT/detone pass through (`rmt_skipped="small_n"`); detone with `N' ≤ n_markets` → `ValueError`. |
| E2 | Constant series | §4: raise (default) or exclude **before** estimation. |
| E3 | `N > T` (singular `S`) | Sample: PSD-singular, `NumericalWarning` (as Spec 02). LW/OAS: PD whenever `δ* > 0` and target PD (proof in §11.1 P5). RMT: valid, `q < 1`; result PD by §6.3. Reachable only through an explicit small `min_obs`/`length` override (Spec 02 E5). |
| E4 | Identical assets (`ρ = 1`) | `S` singular; LW/OAS/denoise return PD matrices; correlation of the pair stays `< 1` after shrinkage — expected and tested. |
| E5 | Near-collinear | As E4; conditioning before/after recorded in diagnostics. |
| E6 | Short window | `InsufficientDataError` from `estimation_window` (unchanged). EWMA additionally warns when `q_eff < 2`. |
| E7 | NaNs (leading/trailing/interior) | Handled upstream by eligibility + complete case (§7); estimators assert `isfinite(X).all()`. |
| E8 | Non-PSD base (externally supplied Σ to `rmt_denoise`) | `ensure_psd` raises `NumericalError` beyond tolerance. |
| E9 | `d² = 0` / `γ̂ = 0` (S already equals target) | `δ* = 0`, no division. |
| E10 | MP fit fails to converge | `scipy` status ≠ success → `NumericalError` (no silent fallback); diagnostic carries the status. Exception (Rev 3 R1): an L-BFGS-B `ABNORMAL` line-search stop at a **certified local minimum** is accepted. |
| E11 | Column permutation | All estimators are permutation-**equivariant** (`Σ̂(XP) = PᵀΣ̂(X)P`) — no canonical sort needed at this stage (HRP still applies its own, Spec 02 E8). Ties in eigenvalues do not affect the reconstructed matrix **only when complete eigenspaces are removed or modified** (eigen-projector invariance: denoise acts on whole groups). A partial projector on a degenerate eigenspace is not unique — detone therefore applies the spectral-gap guard of §6.4 (Rev 2). |

## 9. Contracts

### 9.1 Configuration (frozen pydantic, discriminated on `kind`)

```python
class SampleSpec(BaseModel):          kind: Literal["sample"] = "sample"
class LedoitWolfSpec(BaseModel):      kind: Literal["ledoit_wolf"]; target: Literal["identity", "diagonal", "constant_correlation"] = "constant_correlation"
class OASSpec(BaseModel):             kind: Literal["oas"];         target: Literal["identity", "diagonal"] = "diagonal"
class EWMASpec(BaseModel):            kind: Literal["ewma"];        half_life: float = DEFAULT_EWMA_HALF_LIFE   # > 0
class DenoiseSpec(BaseModel):         method: Literal["constant_residual", "targeted_shrinkage"] = "constant_residual"
                                      mp_fit: Literal["kde", "laloux"] = "kde";  alpha: float = 0.0  # [0,1]
class DetoneSpec(BaseModel):          n_markets: int = 1                                             # ≥ 1

BaseSpec = Annotated[SampleSpec | LedoitWolfSpec | OASSpec | EWMASpec, Field(discriminator="kind")]

class CovarianceSpec(BaseModel):
    base: BaseSpec = SampleSpec()
    denoise: DenoiseSpec | None = None
    detone: DetoneSpec | None = None          # allowed with or without denoise; acts on the final correlation
    def label(self) -> str: ...               # e.g. "ledoit_wolf[constant_correlation]+denoise[constant_residual,kde]"
```

### 9.2 Public functions

```python
# quant_os.risk  (pure)
estimate_covariance(window: EstimationWindow, spec: CovarianceSpec = CovarianceSpec(), *,
                    on_degenerate: Literal["raise", "exclude"] = "raise") -> Covariance

# low-level, array in / array out (used by estimate_covariance, tested individually)
ledoit_wolf(x: FloatArray, *, target: LWTarget) -> ShrinkageResult          # matrix (ddof=0), delta, target_matrix
oas(x: FloatArray, *, target: OASTarget) -> ShrinkageResult
ewma_covariance(x: FloatArray, *, half_life: float) -> EWMAResult           # matrix, weights (T,), n_eff
marchenko_pastur_bounds(q: float, sigma2: float) -> tuple[float, float]
marchenko_pastur_pdf(lam: FloatArray, q: float, sigma2: float) -> FloatArray
fit_mp_sigma2(eigenvalues: FloatArray, q: float, *, method: MPFit) -> MPFitResult   # sigma2, lambda_plus, status
rmt_denoise(corr: FloatArray, q: float, *, method, mp_fit, alpha) -> DenoiseResult  # corr, n_factors, eigvals before/after
detone(corr: FloatArray, *, n_markets: int, n_factors: int | None = None) -> DetoneResult   # corr, skipped, gap (Rev 2)

# quant_os.risk.evaluation  (pure; ex-post evaluation only — see §10.2)
realized_covariance(x_future: FloatArray) -> FloatArray
frobenius_loss(sigma_hat, sigma_real) -> float                    # ‖Σ̂ − Σ_real‖_F / ‖Σ_real‖_F
variance_forecast_ratio(w, sigma_hat, r_future) -> float          # realized var of wᵀr / wᵀΣ̂w
gmv_weights(sigma: FloatArray) -> FloatArray                      # Σ⁻¹1 / 1ᵀΣ⁻¹1 via scipy.linalg.solve; rejects is_singular
turnover(w_prev, w_next) -> float                                 # ½ Σ |Δw|
```

### 9.3 Container changes (additive — Spec 02 Rev 2, Q9)

`Covariance` (Spec 02 §5.2) gains, with defaults that keep every existing call valid:

| Field | Type | Default |
|---|---|---|
| `estimator` | `str` | `"sample"` (now `CovarianceSpec.label()`) |
| `spec` | `CovarianceSpec` | `CovarianceSpec()` |
| `is_singular` | `bool` | `False` |
| `diagnostics` | `EstimatorDiagnostics \| None` | `None` |

`EstimatorDiagnostics` (frozen): `n_obs: int`, `n_eff: float`, `q: float`, `shrinkage: float | None`, `target: str | None`, `mp_sigma2: float | None`, `lambda_minus/lambda_plus: float | None`, `n_factors: int | None`, `rmt_skipped: str | None`, `detone_skipped: str | None` (Rev 2), `eigenvalues_base: (N,)` and `eigenvalues_final: (N,)` (of the **correlation**, descending), `condition_base/condition_final: float`, `effective_rank: float` (= `exp(−Σ p_i ln p_i)`, `p = λ/Σλ`), `solver_status: str | None`.

### 9.4 Integration with `hrp_weights` and the API

- `hrp_weights(cov: Covariance, ...)` is **unchanged**: it already consumes any `Covariance`. Its degenerate check stays as a second line of defense.
- `hrp_allocation` / `hrp_history` gain `estimator: CovarianceSpec = CovarianceSpec()`; `_allocation` calls `estimate_covariance(estimation_window(...), estimator)` instead of `sample_covariance(...)`; `HRPResult.params["estimator"] = estimator.label()`. Default reproduces Phase 0/1 output bit for bit (§11.4 I3). (Spec 02 Rev 2, Q9.)
- New `quant_os.api.risk.covariance_history(assets, start, end, *, estimators: Sequence[CovarianceSpec], window, rebalance="M") -> RiskHistory` — per rebalance date and estimator: `Covariance` + diagnostics; strict PIT `load_returns(as_of=t_k)` as in Spec 02 Q8. Loop over rebalance dates × estimators (≈ 230 × ≤ 8, small discrete sets; justified in a comment).

### 9.5 Units

Inputs: simple daily returns (decimals). Outputs: daily covariance in simple-return units, unbiased scale (§5.5); correlations unitless; `δ`, `α ∈ [0,1]`; half-life in sessions. All `float64`, arrays read-only.

### 9.6 New constants (`quant_os.core.constants`, Spec 04 section — not Spec 00 conventions)

`DEFAULT_EWMA_HALF_LIFE = 63`, `RMT_KDE_BANDWIDTH = 0.01`, `RMT_MIN_ASSETS = 4`, `MP_SIGMA2_BOUNDS = (1e-5, 1 − 1e-5)`, `MP_GRID_POINTS = 1000`, `DETONE_GAP_TOL = 1e-6` (Rev 2), `MP_CERT_STEP = 1e-4`, `MP_CERT_REL_GRAD = 1e-6` (Rev 3).

## 10. Diagnostics report (`quant_os.viz.risk`, `scripts/run_risk_phase2.py`)

### 10.1 Figures (pure: data in, `go.Figure` out)

| Function | Shows | Question it answers |
|---|---|---|
| `spectrum_figure(cov)` | Eigenvalues of the base correlation as a rug/strip + fitted MP density (both `kde` and `laloux` fits) + `λ+` line; signal eigenvalues highlighted; annotation `q, σ̂², k`. | Which eigenvalues are distinguishable from noise at date `t`? |
| `scree_figure(covs)` | Sorted correlation eigenvalues (log y) per estimator. | How much does each estimator compress/expand the spectrum? |
| `shrinkage_history_figure(hist)` | `δ*_t` for every shrinkage estimator; secondary axis: `N'_t` (step) and `q_t`. | Is shrinkage stable? Do jumps coincide with HYG/EMB/DBC entering? |
| `conditioning_history_figure(hist)` | `log10 κ(Σ_t)` and effective rank per estimator. | Which estimator is safe to invert in Phase 3? |
| `correlation_comparison_figure(a, b)` | Heatmaps `ρ_a`, `ρ_b`, `ρ_b − ρ_a` in HRP quasi-diagonal order. | What exactly did shrinkage/denoising/detoning change? |
| `hrp_stability_figure(eval)` | Monthly HRP turnover per estimator + cumulative turnover; current HRP weights per estimator (grouped bars). | Does the estimator make HRP allocations more stable? |
| `oos_loss_figure(eval)` | Box plots of Frobenius loss and variance-forecast ratio (target 1) per estimator; GMV realized volatility. | Which estimator forecasts next-month risk best? |

### 10.2 Ex-post evaluation (look-ahead by design, isolated)

For each month-end `t_k`: `Σ̂_k` from the window ending `t_k` (decision-time data only); realized covariance on the next `H = 21` sessions `(t_k, t_k+21]`. These future returns are used **only** to score estimators, live only in `quant_os.risk.evaluation` and the script, and are never passed to `estimate_covariance` or any optimizer. A test asserts that `Σ̂_k` is unchanged when the future block is perturbed (§11.4 I1). Metrics: relative Frobenius loss, variance-forecast ratio of HRP and GMV portfolios, GMV realized volatility (classic Ledoit-Wolf evaluation), HRP turnover.

### 10.3 Script

```
uv run python scripts/run_risk_phase2.py --as-of 2026-12-07 --window 252 --out reports/
```

Universe = the 14 ETFs; month-ends from 2006-01 to `as_of`; estimators: sample, LW×3 targets, OAS(diagonal), EWMA(63), LW(cc)+denoise, LW(cc)+denoise+detone. Writes `reports/risk_phase2.html` (all figures, self-contained) and `reports/risk_estimators_history.csv` (date, estimator, N', T, q, δ, σ̂², k, κ, effective rank, HRP weights, losses). Prints a summary table (median δ, median κ, median loss, mean turnover per estimator).

## 11. Tests

Run only the active module (CLAUDE.md rule 5): `uv run pytest tests/math_properties/test_shrinkage.py tests/math_properties/test_rmt.py tests/math_properties/test_ewma.py tests/math_properties/test_estimators.py -q`. `hypothesis` generators: returns `X = G A` with `G` i.i.d. N(0,1) or Student-t(4), `A` random, `N ∈ 1..15`, `T ∈ 2..400` (including `N > T`), plus per-asset volatilities spanning 3 orders of magnitude; seeds from `DEFAULT_SEED`.

### 11.1 Properties shared by every estimator (`test_estimators.py`, parametrized over all `CovarianceSpec` variants)

| ID | Property |
|---|---|
| P1 | Exact symmetry `Σ = Σᵀ` (bitwise after symmetrize). |
| P2 | PSD per Spec 00 §5 (`λ_min ≥ −1e-10 λ_max`); all finite. |
| P3 | **Permutation equivariance:** `Σ̂(XP) = Pᵀ Σ̂(X) P` to `1e-12`. |
| P4 | **Global scale equivariance:** `Σ̂(cX) = c² Σ̂(X)` for `c ∈ [1e-3, 1e3]`, `δ*` unchanged (rtol `1e-9`). |
| P5 | **Strict PD for shrinkage:** `δ* > 0` ⇒ `λ_min(Σ_LW) ≥ δ* λ_min(F)` (Weyl); identity target ⇒ `λ_min ≥ δ* μ̄`; holds even when `N > T`. |
| P6 | **Per-asset scale equivariance** `Σ̂(XΛ) = Λ Σ̂(X) Λ` for diagonal `Λ > 0`: holds for sample, LW-diagonal, LW-constant-correlation, OAS-diagonal, EWMA, and any RMT/detone stage (they act on correlations); **fails** for identity targets — asserted as a documented counter-example. |
| P7 | **Variance preservation:** `diag(Σ̂) = diag(base)` for diagonal/CC targets and for every RMT/detone stage. |
| P8 | **Translation invariance** (`X + 1cᵀ`) for all demeaned estimators; EWMA (assume-centered) explicitly excluded. |
| P9 | `δ* ∈ [0, 1]`; `δ* = 0` when `S = F` (E9). |
| P10 | **Continuity with Spec 02:** with `δ` forced to 0, every shrinkage estimator returns `sample_covariance` to `1e-12` (needs Q4 scale convention). |

### 11.2 Estimator-specific and dirty data

| ID | Test |
|---|---|
| S1 | LW vectorized `b̄²` identity equals the naive per-row sum (test-local loop) to `1e-12`. |
| S2 | LW-CC `π`, `ϑ` matrix-product forms equal a test-local loop transcription of Ledoit & Wolf (2003) appendix / Ledoit's published `covCor` code to `1e-12`; full `Σ_LW-CC` matches to `1e-12`. |
| S3 | Hand example: `N = 2`, `T = 4`, integer returns; `δ*` and `Σ` derived in the test docstring. |
| M1 | `marchenko_pastur_pdf` integrates (scipy `quad`) to `1` for `q ≥ 1` and to `q` for `q < 1`, within `1e-6`. |
| M2 | Bounds: `λ±` closed forms; `λ− = 0` limit at `q = 1`. |
| R1 | `constant_residual`: eigenvectors unchanged (projector equality), signal eigenvalues unchanged, `tr(C̃) = N`, result unit-diagonal and PD. |
| R2 | `targeted_shrinkage` with `α = 1` equals the input correlation; `α = 0` zeroes noise off-diagonal structure in the noise subspace. |
| R3 | `k = 0` ⇒ `C' = I`; `k = N` ⇒ `C' = C`; `N' < RMT_MIN_ASSETS` ⇒ pass-through + warning. |
| T1 | Detone: `v_iᵀ C_dt v_i ≈ 0` for removed modes before renormalization; unit diagonal; rank `N − m`; `is_singular=True`; `gmv_weights` rejects it. |
| T2 | Detone spectral-gap guard (Rev 2): `LW-CC + denoise + detone` on `N = 4, T = 30, seed = 0` is permutation-equivariant and translation-invariant (P3/P8 tolerances), warns, sets `detone_skipped="no_market_mode"`, `is_singular=False`; `detone(I_N)` and a matrix with `λ_1 = λ_2` are returned unchanged with the warning; well-separated spectra are unaffected (T1). |
| W1 | EWMA weights sum to 1, are increasing toward the most recent row, `N_eff` matches closed form; `h → ∞` (1e12) equals `XᵀX/T` to `1e-10`; `h → 0⁺` ⇒ `Σ → x_T x_Tᵀ` (rank 1). |
| D1–D5 | Rule 4 matrix for `estimate_covariance` with every spec: leading/trailing/interior NaN panels (through `estimation_window`), identical pair (E4), near-collinear (E5), `N > T` via `min_obs` override (E3), single asset (E1), short window (E6), inf (Spec 02 E10). |
| D6 | Constant series: `"raise"` → `DegenerateAssetError`; `"exclude"` → reason `"zero_variance"`; and a white-box test showing identity-target LW **without** the guard would assign it variance `δ*μ̄ > VAR_FLOOR` (the hazard §4 prevents). |
| D7 | Externally supplied non-PSD correlation to `rmt_denoise` → `NumericalError` (E8); MP fit non-convergence → `NumericalError` (E10, via a monkeypatched solver). |

### 11.3 Asymptotics and statistical behaviour (fixed seeds, `tests/math_properties/test_risk_asymptotics.py`, marked `slow`)

| ID | Property |
|---|---|
| A1 | Fixed `N = 10`, non-spherical true `Σ`: `δ*_T → 0` (`< 0.01` at `T = 10⁵`) and `‖Σ̂ − Σ‖_F/‖Σ‖_F` decreasing in `T` for LW and OAS. |
| A2 | True `Σ = σ²I`: identity-target LW and OAS give `δ* > 0.8` at `T = N = 20`. |
| A3 | Pure noise `N = 200`, `T = 1000`: `kde` fit `σ̂² ∈ [0.9, 1]`, `k = 0`; empirical eigenvalue CDF vs MP CDF Kolmogorov distance `< 0.05`. |
| A4 | Spiked model (3 factors with eigenvalues 10, 5, 3 over noise): `k = 3` detected. |
| A5 | Over 50 seeds of the spiked model at `N = 50, T = 252`, mean Frobenius error of LW-CC and of denoised estimates is lower than the sample's (one-sided, documented effect size; not a hypothesis test). |

### 11.4 Point-in-time and integration (`tests/integration/test_risk_pipeline.py`)

| ID | Test |
|---|---|
| I1 | **Look-ahead guard** (Spec 00 §7 fixture): perturbing returns after `t` leaves `estimate_covariance(window ending t)` unchanged for every spec, and leaves every row `≤ t` of `covariance_history` unchanged. |
| I2 | **Late entrants** on a fixture DuckDB with an asset listed mid-sample: excluded with `"coverage"` until 95% coverage, then included; `T` drops to the complete-case count the month it enters; HRP weight 0 before, > 0 after. On the production DB (opt-in marker): first eligible month-ends for DBC/HYG/EMB match §7 within one month. |
| I3 | **Backward compatibility:** `hrp_allocation(..., estimator=CovarianceSpec())` equals the Phase 0 result **bitwise**; existing Spec 02 tests pass untouched. |
| I4 | `hrp_weights` accepts every estimator's `Covariance` and satisfies Spec 02 P1, P2, P4. |

### 11.5 Reference cross-checks (`tests/reference/test_risk_vs_references.py`, dev-only)

| Ours | Reference | Tolerance |
|---|---|---|
| LW identity | `sklearn.covariance.LedoitWolf` (× `T/(T−1)` per §5.5); `δ*` vs `shrinkage_` | `1e-12` |
| LW diagonal | `sklearn LedoitWolf` fitted on `Z = YD⁻¹`, rescaled by `D` | `1e-12` |
| OAS identity / diagonal | `sklearn.covariance.OAS` (raw / standardized) | `1e-12` |
| LW constant correlation | test-local transcription of Ledoit's `covCor` (no maintained Python package; skfolio/sklearn do not implement it) | `1e-12` |
| EWMA | `skfolio.moments.EWCovariance(half_life=h, assume_centered=True, window_size=T)` | `1e-12` |
| Denoise (`constant_residual`, `kde`) | `skfolio.moments.DenoiseCovariance(covariance_estimator=<same base>)` (same KDE bandwidth, bounds, x0, grid) | `1e-8` (optimizer path; loosened to `1e-6` only with written justification) |
| Detone | `skfolio.moments.DetoneCovariance(n_markets=m)` | `1e-8` |

Any disagreement beyond tolerance is a bug until explained in a revision of this spec (ARCHITECTURE.md).

## 12. Vectorization & look-ahead compliance

| Rule | How |
|---|---|
| No loops over dates | All estimators are matrix products / eigendecompositions on the window; LW `b̄²`, LW-CC `π`, `ϑ` via elementwise powers and `YᵀY`-type products; EWMA via `Xᵀ diag(w) X`. |
| Allowed loops | (a) rebalance dates × estimators in `covariance_history` and the script; (b) `scipy.optimize.minimize` iterations (solver internals, not data). Each justified in a comment. |
| Point-in-time | Every estimate is a pure function of `EstimationWindow` ending at `t`; ex-post scoring is isolated in `risk.evaluation` (§10.2); guard tests I1. |

## 13. Implementation plan and acceptance

Files: `risk/shrinkage.py`, `risk/ewma.py`, `risk/rmt.py`, `risk/estimators.py` (specs, dispatcher, diagnostics), `risk/evaluation.py`, additive edits to `risk/covariance.py` and `api/hrp.py`, new `api/risk.py`, `viz/risk.py`, `scripts/run_risk_phase2.py`. Dev dependency: `uv add --dev scikit-learn` (already transitively present through skfolio; made explicit because tests import it). No new runtime dependency.

Acceptance: (1) all §11 tests green, references within tolerance; (2) the script runs on the production DuckDB and writes the report; (3) `ROADMAP.md` Phase 2 items 1, 2, 4 ticked (item 3 with Spec 05); `CHANGELOG.md` updated.

## 14. Open questions (owner to decide)

| # | Question | Proposal |
|---|---|---|
| Q1 | Copulas (roadmap item 3) in this spec or a separate one? Their contract is different: **log** returns (Spec 00 §3), pseudo-observations, simulation with seeds, outputs are dependence parameters/tail coefficients, not a `Covariance`. | **Separate Spec 05** (Gaussian + Student-t copula, Kendall-τ inversion, tail dependence `λ_L = 2 t_{ν+1}(−√((ν+1)(1−ρ)/(1+ρ)))`, cross-checked against skfolio's bivariate copulas), drafted right after this one is approved. Phase 2 closes only when both are done. |
| Q2 | Include EWMA (not in the roadmap)? | **Yes**, as a base estimator: cheap, standard in risk management, and the natural input for Phase 4's regime work. Default `h = 63`. |
| Q3 | Default Ledoit-Wolf target. | **`constant_correlation`** (LW 2003): preserves variances (critical for HRP's inverse-variance step), per-asset scale equivariant, finance-canonical. `identity` kept for sklearn parity only. |
| Q4 | Scale convention of shrinkage outputs. | Multiply by `T/(T−1)` so all estimators share Spec 02's unbiased scale and `δ = 0` ≡ sample (P10). |
| Q5 | OAS formula: scikit-learn's (≠ printed eq. 23) or the paper's? | **scikit-learn's**, for reference parity, with the discrepancy documented in §5.2; revisit only if OAS becomes a default anywhere. |
| Q6 | MP noise fit and minimum N. | Default `mp_fit="kde"` (MLAM/skfolio parity), `"laloux"` available; report shows both. `RMT_MIN_ASSETS = 4` (below: pass-through + warning). With N = 14 expect RMT to be a diagnostic more than an improvement; its value grows with the universe. |
| Q7 | Detoning use. | Offer it as a `Covariance` option flagged `is_singular`, **and** add to `hrp_weights` an optional `clustering_corr` argument so HRP can build its tree on the detoned correlation while bisecting on the full covariance (MLAM's intended use). This second part is a Spec 02 Rev 2 item. |
| Q8 | Late entrants: keep strict Spec 00 §4.3 eligibility (asset waits ≈ 240 sessions) or add an unequal-history estimator (Stambaugh 1997)? | **Keep strict**; unequal-history estimation is a non-goal (§1). |
| Q9 | Spec 02 Rev 2 (additive): `Covariance` new fields (§9.3), `estimator` kwarg in `hrp_allocation`/`hrp_history` (§9.4), optional `clustering_corr` in `hrp_weights` (Q7). | Approve together with this spec; defaults keep Phase 0/1 outputs bitwise identical. |
| Q10 | Default estimator in the API after Phase 2. | Keep **sample** as default until the owner reviews the report; then decide (likely LW-CC) in a short revision. |
| Q11 | Add `Riskfolio-Lib` (ARCHITECTURE.md) as a dev dependency now? | **No** for Phase 2 — scikit-learn + skfolio cover every estimator here; add it in Phase 3 for CVaR/Black-Litterman checks. |
| Q12 | Ex-post evaluation horizon and metrics (§10.2). | `H = 21` sessions; Frobenius loss, variance-forecast ratio (HRP and GMV), GMV realized vol, HRP turnover. |

## 15. Decisions log

All open questions of §14 resolved by the project owner on 2026-12-08, **each proposal accepted as written**:

| # | Decision |
|---|---|
| Q1 | Copulas go to a separate **Spec 05**; Phase 2 closes only when Spec 04 and Spec 05 are both delivered. |
| Q2 | EWMA included as a base estimator, default half-life 63 sessions. |
| Q3 | Ledoit-Wolf default target `constant_correlation`; `identity` kept for scikit-learn parity, `diagonal` available. |
| Q4 | Shrinkage outputs rescaled by `T/(T−1)`: `δ = 0` reproduces `sample_covariance` exactly. |
| Q5 | OAS follows scikit-learn's formula; the discrepancy with Chen et al. (2010) eq. (23) stays documented in §5.2. |
| Q6 | Marčenko-Pastur fit `kde` by default, `laloux` available; `RMT_MIN_ASSETS = 4`. |
| Q7 | Detoning offered as a singular-flagged `Covariance` **and** through an optional `clustering_corr` in `hrp_weights` (Spec 02 Rev 2 R3). |
| Q8 | Strict Spec 00 §4.3 eligibility for late entrants (DBC, HYG, EMB); no unequal-history estimator. |
| Q9 | Spec 02 Rev 2 approved together with this spec. |
| Q10 | The API default stays the sample covariance until the owner reviews the Phase 2 report. |
| Q11 | Riskfolio-Lib deferred to Phase 3. |
| Q12 | Ex-post evaluation at `H = 21` sessions, isolated in `quant_os.risk.evaluation`: relative Frobenius loss, variance-forecast ratio (HRP, GMV), GMV realized volatility, HRP turnover. |

Also approved: dev dependency `scikit-learn` (explicit), no new runtime dependency.

## 16. Revision 1 — implementation findings (APPROVED 2026-12-08)

Raised while implementing. No approved decision or formula changes; R1, R2, R6 correct claims about **tests**, R3 makes an edge rule numerically well-defined, R4 records additive API detail, R5 is an empirical finding for Q10.

| # | Section | Change | Evidence |
|---|---|---|---|
| R1 | §5.1c, §11.1 P6 | LW constant-correlation is **not** per-asset scale equivariant. Variances are preserved and, for a fixed `δ`, the map `S ↦ δF + (1−δ)S` is equivariant; but `δ*` is a ratio of raw-unit Frobenius sums (`π̂`, `ρ̂`, `γ̂`), so rescaling one asset changes `δ*` and every correlation. This is the published estimator (Ledoit's `covCor`), so the formula is kept; P6 now excludes LW-CC (and RMT stages built on it) and a test asserts the counter-example. LW **diagonal** and OAS **diagonal** remain per-asset equivariant. | 30×4 panel, seed 0: `δ*` 0.443 → 0.634 after rescaling columns by `10^U(−1,1)`; max relative matrix difference 7.3e-3. |
| R2 | §11.3 A4 | With `mp_fit="kde"`, `λ+` sits on the asymptotic bulk edge, so finite-N (Tracy-Widom) fluctuations can push 1–2 noise eigenvalues above it. A4 now asserts, on 5 seeds: `laloux` finds exactly 3 factors; `kde` finds `3 ≤ k ≤ 5` and the 3 planted spikes are the top 3 eigenvalues. | N = 100, T = 1000, spikes (10, 5, 3): seeds 11–15 give kde `k` = 5, 3, 3, 3, 4; laloux `k` = 3 on all. |
| R3 | §8 E9 | "`S` already equals the target" is tested as `‖S − F‖²_F ≤ (1e-12)²·‖S‖²_F` (LW identity/diagonal `d²`, LW-CC `γ̂`), then `δ* = 0`. Exact zero never occurs in floating point and a ~1e-34 residual gave an arbitrary `δ* = 1` (same matrix, wrong diagnostic). | Hadamard columns (`S = σ²I`): `δ*` was 1.0 for all three LW targets; now 0, and the estimate equals `sample_covariance` to 1e-12 (P10). |
| R4 | §9.2, §9.6, §10.2 | Additive API: constant `EVAL_HORIZON = 21`; `quant_os.api.risk.ex_post_evaluation(history, horizon, tree_variants)` (I/O: loads one final panel for the future blocks), `RiskHistory.diagnostics_frame()`, `risk.evaluation.realized_volatility`. `realized_covariance` is defined as the unbiased (ddof = 1) sample covariance of the `H`-session block, same scale as the estimators. `gmv_weights` accepts a `Covariance` or an array and rejects `is_singular`. | — |
| R5 | §6.2, Q6/Q10 | **Empirical finding, no change proposed:** on the production 14-ETF universe the `kde` fit returns the upper bound `σ² ≈ 1 − 1e-5` on **242 of 251** month-ends — with 14 eigenvalues and bandwidth 0.01 the KDE cannot fit the bulk, so `kde` degenerates to the pure-noise edge `λ+ = (1 + q^{-½})²`. `laloux` gives `σ² ≈ 0.47` on 2026-11-30. Both are reported in the spectrum figure. To be weighed when the owner decides the default estimator (Q10). | `reports/risk_estimators_history.csv`, estimator `LW-CC + denoise`: `mp_sigma2 ≥ 0.9999` on 242/251 rows; `n_factors` = 2 on 231, 3 on 16, 4 on 4. |
| R6 | §11.2 S2 | The loop-transcription cross-check of LW-CC runs for `N ≥ 3`. With `N = 2`, `F = S` exactly; the transcription divides by a round-off `γ̂` and returns an arbitrary `δ`, while R3 returns 0 (same matrix; covered by S3). | — |

Approved by the project owner on 2026-12-08 (R1–R6 as written). On Q10, in light of R5 and the Phase 2 report: the API default **stays the sample covariance** (bitwise compatibility with Phases 0–1); EWMA and LW constant-correlation remain available only by explicit `estimator=` selection.

## 17. Revision 2 — detone on a degenerate spectrum (APPROVED 2026-12-09)

Raised by two Hypothesis failures of the full suite (P3 permutation, P8 translation) for `LW-CC + denoise + detone` with `N = 4, T = 30, seed = 0`.

| # | Section | Change | Evidence |
|---|---|---|---|
| R1 | §6.4, §9.2, §9.3, §9.6 | Spectral-gap guard: detone is skipped (`C'` unchanged, `detone_skipped="no_market_mode"`, `NumericalWarning`, `is_singular=False`) when `k < n_markets` after denoise or when `λ_m − λ_{m+1} ≤ DETONE_GAP_TOL·λ_1`, `DETONE_GAP_TOL = 1e-6`. `detone` returns a `DetoneResult` (`corr`, `skipped`, `gap`). | With `q = 7.5`, `λ+ = (1 + q^{-½})² = 1.864` exceeds `λ_max = 1.460` of the LW-CC correlation, so `k = 0` and `C' = I`. Detoning `I` removed an arbitrary eigenvector: the original, column-permuted and shifted panels gave three different matrices (max relative difference 97; the shifted one zeroed asset 0's correlations). |
| R2 | §8 E11 | Eigen-projector invariance holds only when complete eigenspaces are removed or modified; partial projectors on a degenerate eigenspace are guarded by R1. | As R1. |
| R3 | §8 E10 | **Follow-up, no change in this revision:** the KDE Marčenko–Pastur fit failed to converge (`scipy` status `ABNORMAL`) on 1 of 400 random panels of the P-test domain (`N ∈ [4, 12]`, `T ∈ [30, 300]`). E10 already raises `NumericalError`; the MP solver is not touched here and the case is tracked separately. | Seeded sample of 400 panels, `LW-CC + denoise`. |
| R4 | §11.1, §11.2 | Tests: P1 asserts `is_singular == (detone applied)`; new T2 regression (`N = 4, T = 30, seed = 0`: P3, P8, warning, `detone_skipped`) and a direct `detone(I)` test (gap guard without denoise). Integration `test_ex_post_evaluation_frame`: "no GMV" is asserted exactly where `is_singular` (one synthetic month now hits the guard). | — |

Production impact: none expected. On the 14-ETF universe `LW-CC + denoise` finds `k ≥ 2` on all 251 month-ends (Rev 1 R5), so the top eigenvalue is a separated signal mode; verified by recomputing the detone path on the production windows (see the CHANGELOG entry).

Approved by the project owner on 2026-12-09 (option (a), `DETONE_GAP_TOL = 1e-6`).

## 18. Revision 3 — Marčenko–Pastur fit stopped at a certified minimum (APPROVED 2026-12-09)

Closes the Rev 2 R3 follow-up.

| # | Section | Change | Evidence |
|---|---|---|---|
| R1 | §6.2, §8 E10 | `fit_mp_sigma2(method="kde")`: when L-BFGS-B reports `ABNORMAL` (line search failed), the end point `x` is accepted only if it is a **certified local minimum**: (i) `f(x − h) ≥ f(x)` and `f(x + h) ≥ f(x)` with `h = MP_CERT_STEP = 1e-4`, each side evaluated only if it stays inside `MP_SIGMA2_BOUNDS` (at a bound only the interior side is checked); (ii) the projected gradient is small relative to the objective, `|g_proj|·max(x, h) ≤ MP_CERT_REL_GRAD·f(x)` with `MP_CERT_REL_GRAD = 1e-6` (`g_proj = 0` at a bound when `g` points outward). Then `MPFitResult.status = "ABNORMAL (certified local minimum)"`, `MPFitResult.certified = True`, and `EstimatorDiagnostics.mp_certified = True`. Any other failure, or an `ABNORMAL` stop that fails (i) or (ii), still raises `NumericalError`. | See below. |
| R2 | §9.3 | `EstimatorDiagnostics.mp_certified: bool | None` (None when no KDE fit ran, False for a regular convergence). `solver_status` carries `MPFitResult.status` (the optimizer message, or `"ABNORMAL (certified local minimum)"`). | — |
| R3 | §11 | Tests: the reproduced eigenvalue vector (`N = 11`, `T = 297`, `seed = 1355`, `q = 27`) converges to `σ² ≈ 0.49104` with `certified = True`; an `ABNORMAL` result at a non-minimum (monkeypatched solver) and one with a large relative gradient still raise; a certificate at the lower bound checks only the interior side. | — |

**Cause.** On the reproduced panel L-BFGS-B stops after 3 iterations at `σ² = 0.49104`, a genuine local minimum (the profile rises on both sides at `h = 1e-4` and `1e-6`). The objective is smooth but large (`f ≈ 3.7·10³`, curvature `≈ 5.5·10⁵`): the forward-difference gradient carries a bias `≈ 2.7·10⁻³`, far above the absolute `pgtol = 1e-5` of scipy, so the line search cannot decrease `f` further and returns `ABNORMAL`. Not an initial bracket, flat profile, tolerance-on-`x` or iteration-limit problem. Dividing the objective by `f(0.5)` converges to the same `σ²`, but changes production `σ²` by up to `4.9·10⁻⁸` (3.6 % of fits), so it is not used. Retrying with another optimizer was rejected: it lands in another local minimum (`0.88`), making the estimator discontinuous. The MLAM snippet and skfolio do not check the optimizer status, so the certified point is also what they return. Frequency: the case appeared in 1 of 400 seeded panels; 8 000 further random fits of the P-test domain produced none.

Production impact: none. All 502 KDE fits of the 251 production month-ends (`LW-CC + denoise`, `LW-CC + denoise + detone`) converge regularly (484 projected gradient, 18 relative reduction), so R1 never triggers and every output is bitwise unchanged (verified after implementation).

Approved by the project owner on 2026-12-09 (MP-A).
