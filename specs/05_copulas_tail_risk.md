# Spec 05 — Copulas, Tail Dependence & Expected Shortfall

| Field | Value |
|---|---|
| Status | **APPROVED — 2026-12-08** (decisions in §16) · together with Spec 02 Rev 3 · Rev 1 (§17) APPROVED 2026-12-08 · **IMPLEMENTED** |
| Packages | `quant_os.risk` (pseudo-observations, margins, copulas, tail dependence, tail risk), `quant_os.viz` (tail figures), `quant_os.api` (dependence / tail-risk history), `scripts/` (Phase 2 tail report) |
| Depends on | Spec 00 (conventions), Spec 01/03 (`load_returns`, 14-ETF universe), Spec 02 (`estimation_window`, eligibility, HRP), Spec 04 (degenerate guard, `ensure_psd`, `NumericalWarning`, evaluation isolation pattern) |
| Delivery | **Phase 2**, roadmap item 3 ("Copula-based dependence (Gaussian, Student-t) for tail co-movement") + its share of item 4 (validation). Phase 2 closes when Specs 04 and 05 are both delivered (Spec 04 Q1). |
| References | Sklar (1959); Genest, Ghoudi & Rivest (1995) *A semiparametric estimation procedure of dependence parameters…*, Biometrika 82; Embrechts, McNeil & Straumann (2002) *Correlation and dependence in risk management*; Lindskog, McNeil & Schmock (2003) *Kendall's tau for elliptical distributions*; Demarta & McNeil (2005) *The t copula and related copulas*, Int. Stat. Review 73; Joe (1997) *Multivariate Models and Dependence Concepts*; Nelsen (2006) *An Introduction to Copulas*, 2nd ed.; Schmidt & Stadtmüller (2006) *Non-parametric estimation of tail dependence*, Scand. J. Stat. 33; Frahm, Junker & Schmidt (2005) *Estimating the tail-dependence coefficient*, IME 37; Patton (2006) *Modelling asymmetric exchange rate dependence*, IER 47; McNeil & Frey (2000) *Estimation of tail-related risk measures…*, J. Empirical Finance 7; Acerbi & Tasche (2002) *On the coherence of expected shortfall*, JBF 26; Tasche (1999) *Risk contributions and performance measurement*; Higham (2002) *Computing the nearest correlation matrix*, IMA J. Numer. Anal. 22; McNeil, Frey & Embrechts (2015) *Quantitative Risk Management*, 2nd ed. (QRM) |

---

## 1. Purpose

Spec 04 delivers better **second moments**. Correlation answers "how much do assets co-move on average"; it does not answer "do they crash together". Two assets with the same Pearson ρ can have zero or strong joint-crash probability. This spec delivers:

```
ReturnPanel(kind="log") ──▶ estimation_window(kind="log") ──▶ pseudo_observations (PIT)
                                                                  │
                         ┌────────────────────────────────────────┼─────────────────────────────┐
                         ▼                                        ▼                             ▼
              empirical tail dependence            fit_copula (Gaussian, Student-t,      semiparametric margins
              λ̂_L(p), λ̂_U(p) + Gaussian benchmark   bivariate Clayton / Gumbel)          (empirical body + GPD tails)
                         │                                        └──────────────┬──────────────┘
                         ▼                                                       ▼
                 TailDependence matrix                           simulate_returns(copula, margins, seed)
              (diagnostic, clustering view)                                      │
                                                                                 ▼
                              portfolio weights ──▶ tail_risk: VaR / ES (historical, Gaussian, copula-simulated) + Euler contributions
```

Outputs are dependence parameters, tail coefficients and tail-risk numbers — **not** a `Covariance`. Nothing in this spec changes any optimizer's input; Phase 3 (Mean-CVaR) and Phase 4 (stress / Monte Carlo) consume `CopulaFit`, `MarginModel` and `simulate_returns`.

**Non-goals:** GARCH / DCC filtering of margins (Phase 4, Q9); vine copulas and multivariate Archimedean copulas (Q3); rotated 90°/270° copulas for negative dependence; multi-day horizons beyond 1 session (Q10); using tail dependence inside HRP's allocation (Q8 — diagnostic only here); time-varying (conditional) copulas (Patton 2006).

## 2. Notation

| Symbol | Meaning |
|---|---|
| `X` | `T × N` complete-case window of **log** daily returns `r_ti` (Spec 00 §3: statistical models use log). Inside this spec `T ≡ L'`, `N ≡ N'` (eligible assets). |
| `R_ti` | rank of `x_ti` within column `i` (1 = smallest), mid-ranks for ties |
| `u_ti = R_ti / (T+1)` | pseudo-observation, `∈ (0, 1)` |
| `F_i`, `F̂_i` | marginal cdf of asset `i`; its estimate |
| `C`, `C_n` | copula; empirical copula `C_n(v, w) = (1/T) Σ_t 1{u_ti ≤ v, u_tj ≤ w}` |
| `τ_ij` | Kendall's tau (variant b, tie-corrected) |
| `ρ_ij` | copula correlation parameter (not Pearson) |
| `λ_L, λ_U` | lower / upper tail-dependence coefficients: `λ_L = lim_{p↓0} C(p,p)/p`, `λ_U = lim_{p↓0} Ĉ(p,p)/p` with `Ĉ` the survival copula |
| `L(p) = C(p,p)/p` | lower **tail-concentration function** at finite `p` (Patton 2006); `λ_L = L(0⁺)` |
| `p` | tail quantile (default `TAIL_QUANTILE = 0.05`) |
| `ν` | Student-t degrees of freedom |
| `w` | portfolio weights (N,), `R^s = exp(X) − 1` simple returns, `R_p = R^s w` |
| `α` | VaR/ES confidence level (0.95, 0.99); losses `ℓ = −R_p` |

## 3. Why log vs simple does not matter for the copula — and where it does

`r = ln(1 + R)` is **strictly increasing**, so per-column ranks of log and simple returns are identical; hence pseudo-observations, Kendall τ, empirical λ and every rank-based copula fit are **bitwise identical** whichever return type is used (property test P1). The return type matters only where values, not ranks, enter:

| Stage | Return type | Reason |
|---|---|---|
| PIT, τ, copula fit, empirical λ | log (Spec 00 §3), rank-invariant | — |
| Marginal model (GPD tails, simulation) | **log** | Statistical model (Spec 00 §3); simulated values stay `> −∞`, mapped to `R = exp(r) − 1 > −1` (no impossible < −100% returns) |
| Portfolio loss, VaR, ES | **simple** | `R_p = wᵀR` holds only for simple returns (Spec 00 §3) |

So the window is taken in log returns and ES converts **per asset** with `log_to_simple` (Spec 00 §3) before aggregating with weights. Converting the portfolio log return would be wrong.

## 4. Estimation window and pseudo-observations (`quant_os.risk.dependence`)

### 4.1 Window

Same eligibility and complete case as Spec 00 §4.3 / Spec 02 §3.1, but on log returns. `estimation_window` today raises `TypeError` unless `panel.kind == "simple"`. **Spec 02 Rev 3 (Q1, additive):** new keyword `kind: ReturnKind = "simple"`; the function checks `panel.kind == kind` and `EstimationWindow` gains `kind: ReturnKind = "simple"`. Default behaviour is bitwise unchanged; covariance estimators assert `window.kind == "simple"`, dependence functions assert `"log"`.

Default length `DEFAULT_COPULA_WINDOW = 756` sessions (3 years; Q2): with `p = 0.05`, the marginal tail holds `k = ⌊pT⌋ = 37` observations versus 12 at `T = 252`; `min_obs = ⌈756 · 0.95⌉ = 719`.

### 4.2 Pseudo-observations — `pseudo_observations(window) -> PseudoObservations`

```
R_ti = rankdata(x_·i, method="average")[t]         (scipy, axis=0, vectorized)
u_ti = R_ti / (T + 1)
```

- Divisor `T + 1` (Genest et al. 1995) keeps `u ∈ (0,1)` so `Φ⁻¹(u)`, `t_ν⁻¹(u)` are finite.
- **Ties** (Q4): mid-ranks. Ties are real in our data — measured on the production DB: **SHY has 8.5% exact-zero log returns** (stale/rounded prices), DBC 1.6%, HYG 1.5%, EMB 1.1%, SPY 0.3% — and are concentrated at 0, i.e. in the body of the distribution, not the tails. Mid-ranks keep `τ_b` consistent and are deterministic (no jitter, no RNG). Diagnostic `tie_fraction[i] = 1 − (#distinct values)/T`; a `NumericalWarning` is emitted if any `tie_fraction > TIE_WARN_FRACTION = 0.20`.
- **Degenerate guard** (Spec 04 §4, reused): a column with variance `≤ VAR_FLOOR` has all ranks tied; `on_degenerate="raise"` (default) → `DegenerateAssetError`, `"exclude"` → reason `"zero_variance"`.
- Column means of `u` are exactly `1/2` (property P3); without ties each column is a permutation of `{1,…,T}/(T+1)`.

### 4.3 Kendall's tau matrix — `kendall_tau_matrix(x) -> (N, N)`

`τ_b` per pair with `scipy.stats.kendalltau(variant="b")` (O(T log T) per pair). **Loop over the `N(N−1)/2 ≤ 91` asset pairs** — non-temporal, justified in a comment (CLAUDE.md rule 2). Test reference: the fully vectorized sign-product formula on the `T(T−1)/2` observation pairs, `τ_b = sᵢᵀsⱼ / √((n₀−n_i)(n₀−n_j))` with `s_i = sign(x_ai − x_bi)` (memory O(T²N), test-only).

## 5. Marginal model (`quant_os.risk.margins`) — needed only for simulation

Ranks suffice for dependence; simulation needs to map `u` back to returns, including **beyond the historical range** for 99% ES. Semiparametric margin per asset (McNeil & Frey 2000, without the GARCH filter — Q9):

```
body:  empirical quantile of x_·i between the thresholds  a_i = x_(⌈ζT⌉), b_i = x_(⌊(1−ζ)T⌋+1)
tails: GPD fitted by MLE to exceedances beyond each threshold (loc fixed at 0)
  lower:  F̂(x) = ζ · (1 + ξ_L (a − x)/β_L)^(−1/ξ_L),  x < a
  upper:  F̂(x) = 1 − ζ · (1 + ξ_U (x − b)/β_U)^(−1/ξ_U), x > b
ppf is the closed-form inverse in the tails; linear interpolation of order statistics in the body.
```

- `ζ = GPD_TAIL_FRACTION = 0.10` (Q5) → ≈ 75 exceedances per tail at `T = 756`.
- Fit: `scipy.stats.genpareto.fit(excess, floc=0)`; loop over `N ≤ 14` assets × 2 tails (non-temporal, justified).
- Guards: fewer than `GPD_MIN_EXCEEDANCES = 30` exceedances → `InsufficientDataError` (the window is too short for extrapolation; the caller may use `margins="empirical"`, which never extrapolates beyond `[x_(1), x_(T)]`). `ξ ≥ 1` (infinite-mean tail ⇒ ES undefined) → `NumericalError`; `ξ ≥ 0.5` (infinite variance) → `NumericalWarning` and diagnostic flag.
- `MarginModel` exposes `cdf(x)`, `ppf(u)` (vectorized `(M, N)` in/out) and per-asset `(a, b, ξ_L, β_L, ξ_U, β_U, n_exc_L, n_exc_U)`.

## 6. Copula families (`quant_os.risk.copulas`)

### 6.1 Gaussian — `fit_gaussian_copula(u, method)`

| `method` | Correlation parameter |
|---|---|
| `"normal_scores"` (default) | `z = Φ⁻¹(u)`; `P = corr(z)` (van der Waerden). The pseudo-MLE of `P` given the margins; PSD by construction. |
| `"kendall"` | `P_ij = sin(π τ_ij / 2)` (exact for every elliptical copula, Lindskog et al. 2003); then nearest-correlation repair (§6.3). |

Tail dependence: `λ_L = λ_U = 0` for every `|ρ| < 1` — the Gaussian copula is **asymptotically tail independent**. It is nevertheless dependent at finite `p` (§7.2), which is why the empirical estimator needs a Gaussian benchmark.

### 6.2 Student-t — `fit_t_copula(u, nu_bounds)`

Two-step semiparametric estimation (Demarta & McNeil 2005, QRM §7.5):

1. `P = sin(π τ / 2)` from Kendall's tau + repair (§6.3). τ-inversion is robust and avoids a 91-parameter optimization.
2. `ν̂ = argmax_ν ℓ(ν; P)` on `ν ∈ T_COPULA_NU_BOUNDS = [2, 50]`, `scipy.optimize.minimize_scalar(method="bounded")`, with the log-likelihood vectorized over all `T` rows:

```
y_t = t_ν⁻¹(u_t)                       (T × N, scipy.stats.t.ppf, broadcast)
ℓ(ν) = Σ_t [ ln t_{ν,P}(y_t) − Σ_i ln t_ν(y_ti) ]
ln t_{ν,P}(y) = lnΓ((ν+N)/2) − lnΓ(ν/2) − (N/2) ln(νπ) − ½ ln|P| − ((ν+N)/2) ln(1 + yᵀP⁻¹y/ν)
```

`yᵀP⁻¹y` via one Cholesky factor of `P` and `scipy.linalg.solve_triangular` on the whole `T × N` block (never `inv`, Spec 00 §5); `ln|P| = 2 Σ ln diag(L)`.

Tail dependence (symmetric, Embrechts et al. 2002):

```
λ_L = λ_U = 2 · t_{ν+1}( −√( (ν+1)(1−ρ) / (1+ρ) ) )
```

Reference values (verified while drafting): `ρ = 0.5, ν = 4 → 0.25317`; `ρ = 0.5, ν = 50 → 0.00014`; `ρ = 0.8, ν = 5 → 0.44542`; `ρ = 0.3, ν = 10 → 0.03319`. skfolio's bivariate `StudentTCopula` on a seeded 2000-row sample returned `ρ̂ = 0.4672, ν̂ = 3.658, λ_L = 0.25404`, equal to this formula at its own parameters to machine precision.

**Extreme ν (Q6):**

| Case | Behaviour |
|---|---|
| `ν̂` at upper bound (≥ `50 − 1e-3`) | Data indistinguishable from Gaussian at this sample size. Flag `nu_at_bound="upper"`; λ is reported as computed (≈ 0) — **not** replaced by the Gaussian. |
| `ν̂` at lower bound (≤ `2 + 1e-3`) | Extreme tail dependence or a misspecified copula (e.g. one crisis day dominating). Flag `nu_at_bound="lower"` + `NumericalWarning`. |
| Solver failure | `NumericalError` with status (Spec 04 E10 pattern). |
| `ν → ∞` (test, `ν = 1e8` fixed) | Log-density and simulated `U` converge to the Gaussian copula with the same `P` (property C2). |

### 6.3 Nearest-correlation repair (`kendall` paths)

`sin(πτ/2)` elementwise is not guaranteed PSD for `N ≥ 3`. Repair: Higham (2002) alternating projections onto {unit diagonal} ∩ {PSD} with Dykstra correction, tolerance `1e-12`, at most `NEAR_CORR_MAX_ITER = 100` iterations (solver iterations, not dates; justified). Afterwards eigenvalues are floored at `CORR_EIG_FLOOR = 1e-8` and the diagonal renormalized, so `P` is **strictly PD** (needed by the Cholesky in §6.2 and by simulation). Diagnostic: `repair_distance = ‖P − sin(πτ/2)‖_F` (0 when no repair was needed). Higham iterations > max → `NumericalError`.

### 6.4 Bivariate Archimedean — `fit_archimedean(u_i, u_j, family)`

Pairwise only (a single-parameter multivariate Archimedean copula forces one common dependence level on all 91 pairs — unrealistic for a multi-asset universe; Q3). Parameter by τ-inversion:

| Family | Generator param | `τ ↔ θ` | Tail dependence | Domain |
|---|---|---|---|---|
| Clayton | `θ > 0` | `θ = 2τ / (1 − τ)` | `λ_L = 2^(−1/θ)`, `λ_U = 0` | `τ > 0` |
| Gumbel | `θ ≥ 1` | `θ = 1 / (1 − τ)` | `λ_U = 2 − 2^(1/θ)`, `λ_L = 0` | `τ ≥ 0` |
| Survival Gumbel (180° rotation) | as Gumbel | as Gumbel | `λ_L = 2 − 2^(1/θ)`, `λ_U = 0` | `τ ≥ 0` |

- `τ ≤ 0` (e.g. SPY–TLT, SPY–SHY over most windows): family not applicable → result `applicable=False`, reason `"negative_dependence"`, λ = 0 reported as **not estimated** (NaN in matrices, masked in figures). No silent fit.
- `τ ≥ 1 − 1e-12` (comonotonic pair): `θ = +inf`, `λ = 1`, flag `"comonotonic"`.
- Model selection per pair (`select_bivariate`): among {independence, Gaussian, Student-t, Clayton, Gumbel, survival Gumbel}, by AIC on the pseudo-log-likelihood (density formulas in Nelsen 2006 / Joe 1997, written in numpy, vectorized over `T`). Loop over pairs × ≤ 6 families (non-temporal, justified). Output: chosen family per pair + AIC table. Diagnostic only.

### 6.5 Simulation — `simulate_copula(fit, n_paths, *, seed) -> U (M × N)`

| Copula | Algorithm |
|---|---|
| Gaussian | `Z = G Lᵀ`, `G` i.i.d. N(0,1) `(M × N)`, `L = chol(P)`; `U = Φ(Z)` |
| Student-t | `Y = Z / √(W/ν)`, `W ~ χ²_ν` `(M × 1)`; `U = t_ν(Y)` |
| Clayton (bivariate) | Marshall–Olkin: `V ~ Gamma(1/θ)`, `E ~ Exp(1)^2`, `U = (1 + E/V)^(−1/θ)` |
| Gumbel / survival (bivariate) | Marshall–Olkin with positive stable `V` (Chambers–Mallows–Stuck), survival → `1 − U` |

All with `numpy.random.Generator(seed)` (Spec 00 §5; default `DEFAULT_SEED`), fully vectorized over `M`. `simulate_returns(fit, margins, n_paths, seed) -> (M × N)` log returns `= margins.ppf(U)`.

## 7. Tail dependence estimation (`quant_os.risk.dependence`)

### 7.1 Empirical (non-parametric) — `empirical_tail_dependence(pobs, p)`

Threshold estimator on ranks (Schmidt & Stadtmüller 2006), all pairs at once with one matrix product:

```
k = ⌊p T⌋                                    (require k ≥ TAIL_MIN_COUNT = 25, else InsufficientDataError)
A = 1{R ≤ k}            (T × N, float64)     lower-tail indicator
B = 1{R > T − k}        (T × N)              upper-tail indicator
n = diag(AᵀA)                                (= k without ties at the threshold)
Λ̂_L(p) = (AᵀA) / √(n nᵀ)                    Λ̂_U(p) = (BᵀB) / √(m mᵀ)
```

Unit diagonal by construction; comonotonic pair → exactly 1 at every `p`; countermonotonic → 0 for `p < 1/2`. Also computed on a grid `p ∈ TAIL_GRID = {0.01, 0.025, 0.05, 0.10, 0.20}` for the tail-concentration figure (loop over ≤ 5 quantiles, justified).

### 7.2 Gaussian benchmark — `gaussian_tail_concentration(rho, p)` (exact, closed form)

The finite-`p` estimator is **not** zero under a Gaussian copula: at `p = 0.05`, `L(p) = 0.143, 0.244, 0.495` for `ρ = 0.3, 0.5, 0.8`. Comparing `Λ̂_L(0.05)` to 0 would label every correlated pair "tail dependent". The benchmark uses the exact bivariate-normal identity at equal arguments (Owen 1956):

```
h = Φ⁻¹(p),   a = √((1 − ρ)/(1 + ρ))
Φ₂(h, h; ρ) = Φ(h) − 2·T(h, a)          (scipy.special.owens_t, vectorized over the ρ matrix)
L_Gauss(p; ρ) = Φ₂(h, h; ρ) / p
```

Verified while drafting against `scipy.stats.multivariate_normal.cdf` for `ρ ∈ {0.3, 0.5, 0.8, −0.4}`: agreement to `3e-15`. Benchmark correlation `ρ = sin(πτ/2)` per pair (rank-based, consistent with §7.1).

**Excess tail dependence:** `Δ_L(p) = Λ̂_L(p) − L_Gauss(p; ρ)`. This is the headline diagnostic: `Δ_L > 0` means the pair crashes together more often than a Gaussian copula with the **same rank correlation** predicts. Standard error by the binomial approximation `se ≈ √(L(1−L)/k)` (diagnostic band in figures; not a formal test — Q7).

### 7.3 Parametric — `tail_dependence_matrix(fit)`

From §6: t-copula `λ` matrix (all pairs, one `ν`); Gaussian `0`; Archimedean per pair where applicable. All three plus §7.1 are returned in one `TailDependence` container (§9) so the report can place them side by side.

## 8. Tail risk metrics (`quant_os.risk.tail`)

Loss convention: `ℓ = −R_p` (positive = loss), **1-session horizon**, simple returns, daily decimals. VaR and ES reported as **positive** numbers.

### 8.1 Definitions

```
VaR_α = inf{ ℓ : P(L ≤ ℓ) ≥ α }
ES_α  = (1/(1−α)) ∫_α^1 VaR_s ds               (Acerbi & Tasche 2002; = CVaR)
```

### 8.2 Historical (non-parametric) — `historical_var_es(r_p, alpha)`

Order losses `ℓ_(1) ≥ ℓ_(2) ≥ …`, `m = (1−α)T`:

```
VaR_α = ℓ_(⌊m⌋+1)
ES_α  = (1/m) [ Σ_{i=1}^{⌊m⌋} ℓ_(i) + (m − ⌊m⌋) ℓ_(⌊m⌋+1) ]
```

Fractional handling makes ES a coherent estimator for every `T` (subadditive, P-tests below). Vectorized with `np.partition`. Matches `skfolio.measures.cvar` (reference §11.5).

### 8.3 Parametric Gaussian — `gaussian_var_es(mu, sigma, alpha)`

`VaR_α = −μ + σ Φ⁻¹(α)`, `ES_α = −μ + σ φ(Φ⁻¹(α)) / (1 − α)`, with `μ = wᵀμ̂_s`, `σ² = wᵀΣ̂w` from the **simple** returns of the same window (sample covariance, Spec 02). The "what a mean-variance risk model says" baseline.

### 8.4 Copula-simulated — `simulated_var_es(fit, margins, w, alpha, n_paths, seed)`

```
r_sim = simulate_returns(fit, margins, M, seed)       (M × N log)
R_sim = exp(r_sim) − 1                                 (per asset, Spec 00 §3)
ℓ_sim = −R_sim w   →  §8.2 estimator on ℓ_sim
```

`M = COPULA_SIM_PATHS = 100_000` (Q11). Monte Carlo standard error of ES from 20 batch means (non-temporal loop over batches, justified), reported in diagnostics; the report shows it as an error bar.

### 8.5 Euler / component ES — `component_es(R, w, alpha)`

`CES_i = w_i · E[−R_i | ℓ ≥ VaR_α]`, estimated on the same tail set as §8.2 (fractional weight on the boundary row) so that **`Σ_i CES_i = ES_α` exactly** (Tasche 1999). Works on historical or simulated scenarios. Output (N,) plus percentage contributions. Input to Phase 3 risk budgeting.

## 9. Contracts

### 9.1 Configuration (frozen pydantic)

```python
class CopulaSpec(BaseModel):
    family: Literal["gaussian", "student_t"] = "student_t"
    corr_method: Literal["normal_scores", "kendall"] = "kendall"      # gaussian may use either; student_t: kendall
    nu_bounds: tuple[float, float] = T_COPULA_NU_BOUNDS               # (2.0, 50.0)

class MarginSpec(BaseModel):
    kind: Literal["semiparametric", "empirical"] = "semiparametric"
    tail_fraction: float = GPD_TAIL_FRACTION                           # (0, 0.5)

class TailRiskSpec(BaseModel):
    alphas: tuple[float, ...] = ES_LEVELS                              # (0.95, 0.99)
    methods: tuple[Literal["historical", "gaussian", "copula"], ...] = ("historical", "gaussian", "copula")
    copula: CopulaSpec = CopulaSpec();  margins: MarginSpec = MarginSpec()
    n_paths: int = COPULA_SIM_PATHS;    seed: int = DEFAULT_SEED
```

### 9.2 Public functions (pure)

```python
# quant_os.risk.dependence
pseudo_observations(window: EstimationWindow, *, on_degenerate="raise") -> PseudoObservations
kendall_tau_matrix(x: FloatArray) -> FloatArray                                     # (N, N), unit diagonal
empirical_tail_dependence(pobs: PseudoObservations, p: float = TAIL_QUANTILE) -> EmpiricalTail  # lower, upper, n_tail, k
gaussian_tail_concentration(rho: FloatArray, p: float) -> FloatArray
tail_dependence(window, *, p=TAIL_QUANTILE, copula: CopulaSpec = CopulaSpec(), archimedean: bool = True) -> TailDependence

# quant_os.risk.copulas
fit_copula(pobs, spec: CopulaSpec) -> CopulaFit                    # GaussianCopulaFit | StudentTCopulaFit
fit_archimedean(u: FloatArray (T,2), family: Literal["clayton","gumbel","survival_gumbel"]) -> ArchimedeanFit
select_bivariate(u: FloatArray (T,2)) -> BivariateSelection
copula_tail_dependence(fit) -> tuple[FloatArray, FloatArray]       # λ_L, λ_U matrices
simulate_copula(fit, n_paths: int, *, seed: int | np.random.Generator) -> FloatArray   # (M, N) in (0,1)
nearest_correlation(a: FloatArray, *, tol=1e-12, max_iter=NEAR_CORR_MAX_ITER) -> FloatArray

# quant_os.risk.margins
fit_margins(window, spec: MarginSpec = MarginSpec()) -> MarginModel     # .cdf, .ppf, per-asset GPD params
simulate_returns(fit, margins, n_paths, *, seed) -> FloatArray          # (M, N) log returns

# quant_os.risk.tail
historical_var_es(losses_or_returns: FloatArray, alpha: float, *, kind: Literal["returns","losses"]="returns") -> VaREs
gaussian_var_es(mu: float, sigma: float, alpha: float) -> VaREs
simulated_var_es(fit, margins, w, alpha, *, n_paths, seed) -> VaREs     # + mc_se
component_es(scenarios_simple: FloatArray (M,N), w: FloatArray, alpha: float) -> FloatArray   # sums to ES
tail_risk(window_log: EstimationWindow, w: FloatArray, spec: TailRiskSpec = TailRiskSpec()) -> TailRiskReport
```

### 9.3 Containers (frozen, arrays read-only)

| Container | Fields |
|---|---|
| `PseudoObservations` | `u (T,N)`, `ranks (T,N)`, `assets`, `dates`, `tie_fraction (N,)`, `end`, `excluded` |
| `GaussianCopulaFit` | `corr (N,N)`, `method`, `repair_distance`, `assets`, `n_obs`, `loglik`, `aic` |
| `StudentTCopulaFit` | `corr`, `nu`, `nu_at_bound: Literal["lower","upper"] \| None`, `repair_distance`, `loglik`, `aic`, `solver_status`, `assets`, `n_obs` |
| `ArchimedeanFit` | `family`, `theta`, `tau`, `applicable`, `reason`, `lambda_lower`, `lambda_upper`, `loglik`, `aic` |
| `TailDependence` | `assets`, `p`, `k`, `tau (N,N)`, `rho_tau (N,N)`, `pearson (N,N)`, `empirical_lower/upper (N,N)`, `gaussian_benchmark (N,N)`, `excess_lower (N,N)`, `t_copula: StudentTCopulaFit`, `t_lambda (N,N)`, `archimedean: dict[(a,b), BivariateSelection] \| None`, `end`, `excluded` |
| `MarginModel` | `assets`, `tail_fraction`, per-asset arrays `a, b, xi_lower, beta_lower, xi_upper, beta_upper, n_exc_lower, n_exc_upper`, `kind` |
| `VaREs` | `alpha`, `var`, `es`, `method`, `n_scenarios`, `mc_se: float \| None` |
| `TailRiskReport` | `weights (N,)`, `assets`, `results: tuple[VaREs, ...]`, `component_es: dict[(method, alpha), (N,)]`, `diagnostics` |

`pearson` is the Pearson correlation of the **log** returns of the same window (the "linear correlation" in the report comparison); `rho_tau = sin(πτ/2)`.

### 9.4 API (I/O at the edge, `quant_os.api.tail`)

```python
dependence_history(assets, start, end, *, window=DEFAULT_COPULA_WINDOW, rebalance="M",
                   p=TAIL_QUANTILE, copula=CopulaSpec()) -> DependenceHistory
tail_risk_history(assets, start, end, *, weights: Literal["hrp", "equal"] | Mapping[date, FloatArray],
                  window=DEFAULT_COPULA_WINDOW, spec=TailRiskSpec()) -> TailRiskHistory
```

Strict PIT: `load_returns(kind="log", as_of=t_k)` per rebalance date (Spec 02 Q8 pattern). HRP weights come from `hrp_history` with its **default** (sample, 252 sessions, simple returns) so that Phase 2 tail numbers describe the portfolio we actually produce today. Loop over rebalance dates (≈ 230, discrete; justified). Ex-post VaR backtest (exceedance counts, Kupiec POF test) lives in `risk.evaluation` with Spec 04 §10.2 isolation (Q12).

### 9.5 Units

Inputs: log daily returns (decimals). `u ∈ (0,1)`; τ, ρ, λ unitless in `[−1,1]` / `[0,1]`; `ν` > 0; VaR/ES: positive daily simple-return losses (decimals). All `float64`.

### 9.6 New constants (`quant_os.core.constants`, Spec 05 section)

`DEFAULT_COPULA_WINDOW = 3 * TRADING_DAYS` (756), `TAIL_QUANTILE = 0.05`, `TAIL_GRID = (0.01, 0.025, 0.05, 0.10, 0.20)`, `TAIL_MIN_COUNT = 25`, `TIE_WARN_FRACTION = 0.20`, `T_COPULA_NU_BOUNDS = (2.0, 50.0)`, `NEAR_CORR_MAX_ITER = 100`, `CORR_EIG_FLOOR = 1e-8`, `GPD_TAIL_FRACTION = 0.10`, `GPD_MIN_EXCEEDANCES = 30`, `ES_LEVELS = (0.95, 0.99)`, `COPULA_SIM_PATHS = 100_000`.

## 10. Edge cases

| # | Case | Behaviour |
|---|---|---|
| E1 | `N' = 1` | Dependence functions → `ValueError("dependence needs ≥ 2 assets")`; margins, historical/Gaussian VaR-ES work (copula ES = margin-only simulation). |
| E2 | Constant series | §4.2 degenerate guard: raise (default) / exclude. |
| E3 | Short window | `InsufficientDataError` from `estimation_window` (`min_obs`); additionally `k = ⌊pT⌋ < TAIL_MIN_COUNT` → `InsufficientDataError` for empirical λ (e.g. `T = 252, p = 0.05` → `k = 12` **fails**: deliberate, see Q2); GPD exceedances `< 30` → `InsufficientDataError` (use `margins="empirical"`). |
| E4 | Ties | Mid-ranks (§4.2); `τ_b` tie-corrected; ties straddling the tail threshold make `n_i ≠ k`, handled by the `√(n nᵀ)` normalization; warning above 20%. |
| E5 | Identical / comonotonic pair | `τ = 1`, empirical λ = 1 exactly; `sin(πτ/2) = 1` ⇒ `P` singular → eigen-floor (§6.3) makes it PD with ρ ≈ 1 − O(1e-8); t-copula λ ≈ 1 (asserted to 1e-4); Archimedean flag `"comonotonic"`, `θ = inf`. |
| E6 | Countermonotonic pair | `τ = −1`, empirical λ_L = λ_U = 0; Archimedean `"negative_dependence"`; t-copula λ → 0. |
| E7 | `ν̂` at a bound | §6.2 table: flag, no substitution; lower bound adds a warning. |
| E8 | Non-PSD τ-matrix | Higham repair (§6.3); `repair_distance` recorded; non-convergence → `NumericalError`. |
| E9 | Late entrants (HYG listed 2007-04-12, EMB 2007-12-20, DBC 2006-02-06 — from the production DB) | Strict complete case (Spec 00 §4.3, Spec 04 Q8): with `L = 756` an asset is first eligible ≈ 3 years after listing (HYG ≈ 2010-03, EMB ≈ 2010-11, DBC ≈ 2009-01). Before that: reason `"coverage"`, absent from every matrix (NaN rows/cols in the report's full-universe heatmaps). **Consequence: HYG and EMB are absent from the 2008 crisis window** — see Q13. |
| E10 | NaN / inf | Upstream (`estimation_window`); functions assert `isfinite`. |
| E11 | GPD `ξ ≥ 1` / `ξ ≥ 0.5` | `NumericalError` / warning (§5). |
| E12 | Single crisis day dominating `k` tail observations | Not an error. Diagnostic `max_share_single_date` = largest share of any one date among joint-tail exceedances; shown in the report. |
| E13 | Column permutation | All outputs permutation-equivariant (matrices `PᵀMP`); simulation equivariant given the same `G` columns permuted — tested on `U`'s distribution, not bitwise. |
| E14 | Weights not summing to 1 / short positions | `tail_risk` accepts any finite `w` (ES is positively homogeneous); `|Σw − 1| > 1e-8` → `NumericalWarning` (likely a caller error, Spec 00 §5). |

## 11. Tests

Run only the active modules (CLAUDE.md rule 5): `uv run pytest tests/math_properties/test_dependence.py tests/math_properties/test_copulas.py tests/math_properties/test_margins.py tests/math_properties/test_tail_risk.py -q`. Generators: Gaussian / t / Clayton / Gumbel copula samples with known parameters and arbitrary margins (normal, t(3), lognormal, uniform), `N ∈ 2..15`, `T ∈ 30..2000`, ties injected by rounding to `{1e-4, 1e-3}` grids; seeds from `DEFAULT_SEED`.

### 11.1 Rank invariance and dependence properties (`test_dependence.py`, hypothesis)

| ID | Property |
|---|---|
| P1 | **Invariance under strictly increasing transforms:** `f_i ∈ {exp, x ↦ x³, x ↦ x + x³, x ↦ a + bx (b>0), log1p∘(·>−1)}` applied per column ⇒ `ranks`, `u`, τ, `Λ̂_L`, `Λ̂_U`, Gaussian/t fits bitwise identical. Corollary asserted explicitly: log vs simple returns of the same prices give identical outputs (§3). |
| P2 | **Decreasing transform of one column** `x_i ↦ −x_i`: `u_i ↦ 1 − u_i` exactly (mid-ranks), `τ_ij ↦ −τ_ij`, and for `x_i ↦ −x_i, x_j ↦ −x_j`: `Λ̂_L ↔ Λ̂_U` swap. |
| P3 | Pseudo-observations: `u ∈ (0,1)`, column mean `= 1/2` exactly, no ties ⇒ each column a permutation of `{1..T}/(T+1)`. |
| P4 | **Comonotonicity:** `x_j = g(x_i)`, `g` increasing ⇒ `τ = 1`, `Λ̂_L(p) = Λ̂_U(p) = 1` for every `p` in `TAIL_GRID`; t-copula λ ≥ 1 − 1e-4. |
| P5 | **Countermonotonicity:** `x_j = −g(x_i)` ⇒ `τ = −1`, `Λ̂_L = Λ̂_U = 0` (`p < 1/2`), Archimedean not applicable. |
| P6 | Symmetry, unit diagonal, entries in `[0,1]` for `Λ̂`; τ matrix in `[−1,1]`; permutation equivariance (E13). |
| P7 | `kendall_tau_matrix` equals `scipy.stats.kendalltau(variant="b")` and the vectorized sign-product reference to `1e-12`, with and without ties. |
| P8 | Gaussian benchmark: Owen's-T form equals `multivariate_normal.cdf` to `1e-10` (Genz tolerance); `L_Gauss(p; 0) = p`; `L_Gauss(p; ρ) → 1` as `ρ → 1`; increasing in `ρ`; `L_Gauss(p; ρ) → 0` as `p → 0` for `ρ < 1` (asymptotic independence). |

### 11.2 Asymptotic limits of λ (`test_dependence.py` + `test_risk_asymptotics.py`, `slow`)

| ID | Property |
|---|---|
| L1 | t-copula λ formula: `ν → ∞ ⇒ λ → 0` (`< 1e-6` at ν = 1e4, ρ = 0.5); `ρ → 1 ⇒ λ → 1`; `ρ → −1 ⇒ λ → 0`; strictly increasing in `ρ`, decreasing in `ν` (hypothesis over the domain); the four reference values of §6.2 to `1e-5`. |
| L2 | Clayton `θ → 0⁺ ⇒ λ_L → 0`, `θ → ∞ ⇒ λ_L → 1`; Gumbel `θ = 1 ⇒ λ_U = 0`, `θ → ∞ ⇒ 1`. |
| L3 | **Empirical estimator consistency:** Clayton θ = 2 (`λ_L = 2^{-1/2} = 0.7071`), `T = 10⁵`, seed 42: `|Λ̂_L(0.01) − 0.7071| < 0.03` and `Λ̂_U(0.01) < 0.05`. Same for survival Gumbel (lower) and Gumbel (upper). t-copula `(ρ=0.5, ν=4)`: `|Λ̂_L(0.01) − 0.2532| < 0.04`. |
| L4 | **Gaussian slow convergence (documented, not a bug):** Gaussian `ρ = 0.7`, `T = 10⁵`: `Λ̂_L(p)` decreasing in `p ↓` along `TAIL_GRID` and within `3·se` of `L_Gauss(p; 0.7)` at every `p` — i.e. `Δ_L ≈ 0`, while the raw `Λ̂_L(0.05)` is far from 0. |
| L5 | **Independence:** independent margins, `T = 10⁵`: `|τ| < 0.01`, `|Λ̂_L(p) − p| < 3·se`, `ν̂` at upper bound (flag), t-copula λ < 1e-3. |

### 11.3 Copula fitting and simulation (`test_copulas.py`)

| ID | Property |
|---|---|
| C1 | Round-trip: simulate t-copula `(P, ν=5)`, `N = 5`, `T = 5000`, seed 42 ⇒ `max|P̂ − P| < 0.05`, `ν̂ ∈ [4, 6.5]`; Gaussian (`normal_scores` and `kendall`) `max|P̂ − P| < 0.05`. |
| C2 | `ν → ∞`: t log-density with `ν = 1e8` equals Gaussian log-density (same `P`) to `1e-6` per row. |
| C3 | Log-likelihood vectorized form equals a test-local per-row loop with `scipy.stats.multivariate_t.logpdf` to `1e-10`. |
| C4 | Simulated `U`: each margin passes KS uniformity (`M = 10⁵`, statistic `< 0.006`); empirical τ of simulated pairs within `0.01` of `(2/π) arcsin ρ`; determinism (same seed ⇒ bitwise same `U`; different seeds differ). |
| C5 | Nearest correlation: output symmetric, unit diagonal, `λ_min ≥ CORR_EIG_FLOOR` (relative); identity on an already-valid correlation (`repair_distance = 0`); idempotent; fixed hand example (Higham 2002 §5 3×3 matrix) to `1e-8`. |
| C6 | Archimedean τ-inversion: `θ(τ)` closed forms; `τ ≤ 0` ⇒ `applicable=False`; `τ → 1` ⇒ comonotonic flag; Marshall–Olkin samples recover `θ` within 5% at `T = 10⁴`. |
| C7 | `select_bivariate` picks the generating family on clean samples (`T = 5000`) for Clayton, Gumbel, t(4) and Gaussian (seeds 42–46, ≥ 4/5 correct each); AIC table finite. |

### 11.4 Margins (`test_margins.py`)

| ID | Property |
|---|---|
| G1 | `ppf(cdf(x)) = x` on the sample to `1e-10`; `cdf` monotone, continuous at thresholds `a, b`; `ppf` maps `(0,1)` onto ℝ (extrapolates beyond sample extremes in the GPD tails); `empirical` kind never exceeds `[x_(1), x_(T)]`. |
| G2 | GPD recovery: Student-t(3) sample `T = 10⁵` ⇒ `ξ̂ ∈ [0.25, 0.42]` (true `1/3`). |
| G3 | Guards: `< 30` exceedances ⇒ `InsufficientDataError`; synthetic Cauchy-like tail with `ξ̂ ≥ 1` ⇒ `NumericalError`. |

### 11.5 Tail risk (`test_tail_risk.py`, hypothesis)

| ID | Property |
|---|---|
| R1 | `ES_α ≥ VaR_α`; both non-decreasing in `α`. |
| R2 | **Coherence of historical ES** (on the same scenario set): subadditivity `ES(ℓ₁ + ℓ₂) ≤ ES(ℓ₁) + ES(ℓ₂)`, positive homogeneity `ES(cℓ) = c·ES(ℓ)`, translation `ES(ℓ + c) = ES(ℓ) + c`, monotonicity. Holds for every `T` thanks to the fractional term (§8.2); a test-local version without it is shown to violate subadditivity on a hand example (documents why the term exists). |
| R3 | Hand example `T = 10, α = 0.75` (`m = 2.5`): VaR/ES derived in the docstring. |
| R4 | Gaussian closed form vs `simulated_var_es` with a Gaussian copula + Gaussian margins (`M = 10⁶`): within `3·mc_se`. |
| R5 | **Euler:** `Σ CES_i = ES` to `1e-12` (historical and simulated); single asset ⇒ `CES = ES`; scaling `w` scales `CES` linearly. |
| R6 | Simple vs log handling: `simulated_var_es` converts per asset before weighting — a test with one asset at `w = 1` checks `ES` from simulated log returns equals ES of `exp(r) − 1`, and a two-asset test proves aggregating log returns gives a different (wrong) number. |
| R7 | Tail-dependence matters: two portfolios with identical Gaussian copula `P` and margins, one simulated with t(ν=3): `ES_0.99(t) > ES_0.99(Gauss)` (seeded, documented effect size). |

### 11.6 Dirty data (CLAUDE.md rule 4) — every public function

D1 leading/trailing/interior NaN panels through `estimation_window(kind="log")`; D2 identical pair (E5); D3 near-collinear pair (`ρ = 0.999999`, PD after repair); D4 short window (E3, including `k < 25`); D5 single asset (E1); D6 constant series (E2, raise/exclude); D7 heavy ties (SHY-like 10% zeros) ⇒ warnings only above 20%, results finite; D8 non-PSD τ-matrix built by hand (`N = 3`, τ = (0.9, 0.9, −0.9)) ⇒ repaired; D9 inf ⇒ `ValueError`; D10 `kind="simple"` window passed to dependence functions ⇒ `TypeError`.

### 11.7 Point-in-time and integration (`tests/integration/test_tail_pipeline.py`)

| ID | Test |
|---|---|
| I1 | **Look-ahead guard** (Spec 00 §7 fixture): perturbing returns after `t` leaves `tail_dependence`, `fit_copula`, `fit_margins`, `tail_risk` (same seed) at `t` unchanged, and every row `≤ t` of both histories unchanged. |
| I2 | Late entrants on the fixture DB: asset absent (`"coverage"`) until eligible, then present; matrices change shape accordingly. Production DB (opt-in marker): first eligible month-ends of HYG/EMB/DBC with `L = 756` match E9 within one month. |
| I3 | Backward compatibility: `estimation_window` default (`kind="simple"`) bitwise unchanged; all Spec 02/04 tests pass untouched. |
| I4 | Seeded reproducibility of the whole `tail_risk_history` (bitwise across two runs). |

### 11.8 Reference cross-checks (`tests/reference/test_tail_vs_references.py`, dev-only)

| Ours | Reference | Tolerance |
|---|---|---|
| t-copula λ formula | `skfolio.distribution.StudentTCopula.lower_tail_dependence` at the same `(ρ, ν)` | `1e-12` |
| Bivariate t-copula fit `(ρ, ν)` | `StudentTCopula().fit(u)` (itau + MLE ν, bounds (2, 50)) | `ρ`: `1e-10` (same τ-inversion); `ν`: `1e-3` (different 1-D optimizers) |
| Gaussian copula (`kendall`), Clayton, Gumbel θ and λ | `GaussianCopula`, `ClaytonCopula`, `GumbelCopula` (`itau=True`), `CopulaRotation.R180` for survival Gumbel | `1e-10` |
| Bivariate log-densities | `score_samples` of the same skfolio copulas | `1e-8` |
| Historical ES | `skfolio.measures.cvar(returns, beta=α)` | `1e-12` |
| Kendall τ_b | `scipy.stats.kendalltau(variant="b")` | `1e-12` |
| Nearest correlation | Higham (2002) published 3×3 example | `1e-8` |

skfolio copulas are **bivariate**; the multivariate t fit is checked pairwise (N = 2) against them and, for `N > 2`, by C1/C3. Any disagreement beyond tolerance is a bug until explained in a revision (ARCHITECTURE.md).

## 12. Diagnostic report (`quant_os.viz.tail`, `scripts/run_tail_phase2.py`)

### 12.1 Windows compared (Q13)

PIT rolling windows (length 756) **ending** at the dates below, so every estimate is something a risk manager could have computed that evening:

| Episode | "Before" window ends | "Stress" window ends (SPY trough) |
|---|---|---|
| GFC 2008 | 2007-10-09 (SPY peak) | 2009-03-09 |
| COVID 2020 | 2020-02-19 | 2020-03-23 |
| 2022 rates shock (stock–bond correlation flip) | 2022-01-03 | 2022-10-12 |

Plus a short **in-episode** window (peak → trough, e.g. 23 sessions for COVID) for **Pearson only** — too few observations for any tail estimator (`k < 25`), so it is labelled "linear correlation inside the crash" and never shown as λ.

### 12.2 Figures (pure: data in, `go.Figure` out)

| Function | Shows | Question it answers |
|---|---|---|
| `dependence_heatmaps_figure(td_before, td_stress)` | 2 × 3 grid: Pearson ρ, empirical `Λ̂_L(0.05)`, excess `Δ_L` (diverging scale, 0 = Gaussian) for before / stress windows, HRP quasi-diagonal order, NaN rows for ineligible assets. | Which pairs crash together beyond what correlation implies, and how did it change in the crisis? |
| `rho_vs_lambda_figure(td)` | Scatter of all pairs: x = `sin(πτ/2)`, y = `Λ̂_L(0.05)` with ±`se` bars; curves `L_Gauss(0.05; ρ)` and the t-copula's `L` at `ν̂` (simulated); asset-class colouring (equity–equity, equity–credit, equity–rates…). | Are equity–credit pairs above the Gaussian curve? |
| `tail_concentration_figure(pairs)` | Patton-style `L(p)` for `p ≤ 0.5` and `R(p)` for `p ≥ 0.5` for selected pairs (SPY–EFA, SPY–HYG, SPY–TLT, EEM–EMB), with Gaussian and t-copula curves. | Is dependence asymmetric (stronger in crashes than rallies)? |
| `dependence_history_figure(hist)` | Monthly: average off-diagonal Pearson ρ, average `Λ̂_L(0.05)`, average `Δ_L`, t-copula `ν̂_t` (secondary axis, bound hits marked), `N'_t`; crisis bands shaded. | Does tail dependence spike in crises more than correlation does? |
| `tail_dendrogram_figure(td)` | Side-by-side dendrograms: correlation distance `√(½(1−ρ))` vs tail distance `√(½(1−Λ̂_L))` (single linkage, same as HRP). | Does a tail-based view cluster the universe differently (input to Q8)? |
| `es_comparison_figure(risk_hist)` | ES₉₉ over time for HRP and equal-weight portfolios: historical, Gaussian parametric, Gaussian-copula and t-copula simulated (MC error band); VaR exceedance markers from ex-post evaluation. | How much tail risk does a Gaussian model miss, and when? |
| `component_es_figure(report)` | Stacked bars of Euler CES (% of ES₉₉) per asset, before vs stress windows, vs variance contributions `w_i(Σw)_i / wᵀΣw`. | Who drives tail risk vs variance in HRP? |

### 12.3 Script

```
uv run python scripts/run_tail_phase2.py --as-of 2026-12-07 --window 756 --p 0.05 --out reports/
```

Universe = the 14 ETFs; month-ends from the first date with ≥ 2 eligible assets to `as_of`. Writes `reports/tail_phase2.html` (all figures, self-contained) and `reports/tail_dependence_history.csv` (date, pair, τ, ρ_τ, Pearson, Λ̂_L, Λ̂_U, L_Gauss, Δ_L, t-λ, ν̂, selected bivariate family) and `reports/tail_risk_history.csv` (date, portfolio, method, α, VaR, ES, mc_se, CES per asset). Prints a summary: median `Δ_L` per asset-class pair group before/stress, ν̂ distribution, average ES₉₉ ratio (t-copula / Gaussian).

## 13. Vectorization & look-ahead compliance

| Rule | How |
|---|---|
| No loops over dates | Ranks via `rankdata(axis=0)`; empirical λ via `AᵀA`; t log-likelihood on the whole `T × N` block; simulation on `(M × N)` arrays; ES via `np.partition`. |
| Allowed loops | asset pairs (≤ 91) for τ and bivariate selection; assets × 2 tails for GPD; Higham / scalar-optimizer iterations; ≤ 5 tail quantiles; 20 MC batches; rebalance dates in the API/script. Each justified in a comment. |
| Point-in-time | Every quantity is a pure function of the window ending `t`; simulation depends only on that window and the seed; ex-post VaR backtest isolated in `risk.evaluation`; guard I1. |

## 14. Implementation plan and acceptance

Files: `risk/dependence.py`, `risk/copulas.py`, `risk/margins.py`, `risk/tail.py`, additive edits to `risk/covariance.py` (`kind`, Spec 02 Rev 3) and `risk/evaluation.py` (exceedances, Kupiec), `core/constants.py`, new `api/tail.py`, `viz/tail.py`, `scripts/run_tail_phase2.py`. **No new dependency** (`scipy` covers `kendalltau`, `owens_t`, `genpareto`, `multivariate_t`; skfolio already dev-only).

Acceptance: (1) all §11 tests green, references within tolerance; (2) the script runs on the production DuckDB and writes the report; (3) `ROADMAP.md` Phase 2 items 3 and 4 ticked (items 1, 2 are Spec 04's — see Q14), Phase 2 marked closed; `CHANGELOG.md` updated.

## 15. Open questions (owner to decide)

| # | Question | Proposal |
|---|---|---|
| Q1 | How to get a **log**-return window with Spec 00 eligibility? | **Spec 02 Rev 3 (additive):** `estimation_window(..., kind="simple")` keyword + `EstimationWindow.kind`; default bitwise unchanged. Avoids a second eligibility implementation. |
| Q2 | Default dependence window. 252 sessions leaves `k = 12` tail points at `p = 0.05` — noise. | **756 sessions (3 years)**, `TAIL_MIN_COUNT = 25` (so `T = 252` with `p = 0.05` is rejected, not silently noisy). Cost: late entrants wait ~3 years (E9) and estimates react more slowly to regime change. |
| Q3 | Archimedean scope. | **Bivariate only** (Clayton, Gumbel, survival Gumbel) + pairwise AIC selection as a diagnostic. No multivariate Archimedean (one θ for 91 pairs), no vines (deferred; skfolio's `VineCopula` is the natural reference if we ever add them). |
| Q4 | Ties in ranks. | **Mid-ranks**, deterministic; warn above 20% ties. Rejected: random jitter (adds RNG to a deterministic estimator), dropping zero returns (breaks the complete-case panel). |
| Q5 | Margins for simulation. | **Semiparametric** (empirical body, GPD tails at 10%/90%), `empirical` available. Needed so copula ES at 99% can exceed the worst historical day. |
| Q6 | t-copula `ν` bounds and boundary behaviour. | `[2, 50]` (skfolio parity); report the bound hit as a flag, never substitute the Gaussian. |
| Q7 | Statistical test for "excess tail dependence"? | **No formal test in Phase 2**: binomial `se` bands only. A proper test (e.g. bootstrap of `Δ_L`) is a later add-on if tail clustering is used for allocation. |
| Q8 | Use the tail-dependence matrix in allocation (e.g. HRP `clustering_corr` built from `Λ̂_L`)? | **Not in Phase 2** — diagnostic dendrogram only (§12.2). `Λ̂_L` is not a correlation (not PSD, `[0,1]` only) and is noisy; decide in Phase 3 (NCO/HRP variants) with evidence from this report. |
| Q9 | Fit copulas on raw returns or on GARCH-standardized residuals? | **Raw returns over the window (unconditional copula)** in Phase 2 — the spec states plainly that volatility clustering then inflates measured tail dependence in crisis windows. GARCH filtering belongs with Phase 4 regime/stress work (needs its own spec; `arch` is not in the stack). |
| Q10 | Horizon of VaR/ES. | **1 session only.** Multi-day (e.g. 10-day) needs either overlapping returns or path simulation — Phase 4 Monte Carlo. No `√h` scaling anywhere. |
| Q11 | Simulation size. | `M = 100_000`, seed 42, MC standard error reported. ≈ 11 MB per `(M × 14)` array; ≈ 230 month-ends × 2 portfolios × 2 copulas runs in minutes. |
| Q12 | Ex-post VaR backtest in this spec? | **Yes, minimal:** next-session exceedance indicator, exceedance rate and Kupiec POF p-value per method/α, isolated in `risk.evaluation` (Spec 04 §10.2 pattern). Christoffersen independence and ES backtests (Acerbi–Székely) → Phase 5. |
| Q13 | Crisis comparison design, given HYG/EMB are ineligible in a 756-session window ending 2009-03-09 (listed 2007). Options: (a) PIT rolling windows only — credit ETFs absent from GFC; (b) for the **report's episode panels only**, allow **pairwise-complete** empirical λ / τ (not a covariance, so the Spec 00 §4.3 PSD rationale does not apply; the t-copula fit stays complete-case); (c) shorter episode windows. | **(a) + (b):** rolling complete-case is the default everywhere; the report adds a clearly labelled pairwise-complete panel for GFC so SPY–HYG (≈ 480 sessions) and SPY–EMB (≈ 310 sessions) appear. Requires the owner to approve a **documented exception** to Spec 00 §4.3 limited to bivariate diagnostics in `viz`/`scripts`. |
| Q14 | `ROADMAP.md` shows Phase 2 items 1, 2, 4 **unticked** although Spec 04 was delivered (commit e25c873). | Tick 1, 2 (and 4 for covariance) in the same docs commit that approves this spec; close Phase 2 when Spec 05 is implemented. |

## 16. Decisions log

All open questions of §15 resolved by the project owner on 2026-12-08, **each proposal accepted as written**:

| # | Decision |
|---|---|
| Q1 | Spec 02 Rev 3 (additive): `estimation_window(..., kind="simple")` and `EstimationWindow.kind`. |
| Q2 | Default dependence window 756 sessions; `TAIL_MIN_COUNT = 25`. |
| Q3 | Archimedean copulas bivariate only (Clayton, Gumbel, survival Gumbel) with pairwise AIC selection as a diagnostic; no multivariate Archimedean, no vines. |
| Q4 | Mid-ranks for ties, deterministic; warning above 20% ties. |
| Q5 | Semiparametric margins (empirical body, GPD tails at 10%/90%); `empirical` available. |
| Q6 | t-copula `ν ∈ [2, 50]`; bound hits flagged, never replaced by the Gaussian. |
| Q7 | No formal test for excess tail dependence in Phase 2; binomial standard-error bands only. |
| Q8 | Tail-dependence matrix is diagnostic only in Phase 2; allocation use decided in Phase 3. |
| Q9 | Unconditional copula on raw returns; GARCH filtering deferred to Phase 4. |
| Q10 | VaR/ES horizon 1 session; no `√h` scaling. |
| Q11 | `M = 100_000` simulated paths, seed 42, Monte Carlo standard error reported. |
| Q12 | Minimal ex-post VaR backtest (exceedances, Kupiec POF) isolated in `risk.evaluation`. |
| Q13 | Rolling complete-case windows everywhere; the report adds a labelled pairwise-complete panel for bivariate diagnostics of crisis episodes — a documented exception to Spec 00 §4.3 limited to bivariate diagnostics in `viz`/`scripts`. |
| Q14 | `ROADMAP.md` Phase 2 items 1, 2 and 4 ticked with this approval; Phase 2 closes when Spec 05 is implemented. |

Also approved: Spec 02 Rev 3; no new dependency.

## 17. Revision 1 — implementation findings (APPROVED 2026-12-08)

Raised while implementing. No approved decision changes; R1–R5 correct claims about **tests**, R6–R8 record how the report handles data limits, R9–R10 record additive API detail and one equivalent rewrite of a formula.

| # | Section | Change | Evidence |
|---|---|---|---|
| R1 | §11.3 C2 | The t → Gaussian log-density gap is **O(1/ν)**, not numerical noise: on extreme rows it is ≈ 2.8e-6 at ν = 1e8. C2 now checks `1e-6` at **ν = 1e10** and asserts the 10× decay per decade of ν. | max gap 2.8e-2, 2.8e-3, 2.8e-4 at ν = 1e4, 1e5, 1e6. |
| R2 | §5, §11.4 G2 | At the default 10% threshold the GPD fit of a t(3) tail is **biased low** (ξ̂ ≈ 0.24–0.28 vs 1/3: the GPD is only the asymptotic excess law). G2 now checks recovery at a 1% threshold (ξ̂ ∈ [0.29, 0.38]) and that the 10% estimate is lower. Consequence: semiparametric ES99 can be mildly **understated** for very heavy tails; `GPD_TAIL_FRACTION` stays 0.10 (75 exceedances at T = 756 — a 1% threshold would leave 7). | `T = 1e5`, seeds 42, 1, 2, 3: ξ̂ at 10% = 0.24–0.28; at 1% = 0.33. |
| R3 | §11.5 R2 | The spec's counter-example was wrong: the plain mean of the ⌈m⌉ worst losses **is** coherent (it is ES at level ⌈m⌉/T). The non-coherent estimator is the tail conditional expectation `E[ℓ \| ℓ ≥ VaR]` with ties; the test uses it (`ℓ₁ = (3,2,2,1)`, `ℓ₂ = (1,0,0,0)`, α = 0.7: 2.667 > 2.333 + 0.25). | — |
| R4 | §11.2 L3 | At p = 0.01 the empirical estimator converges to the **finite-p** concentration `L(p)`, not to the limit λ. For the t copula (ρ = 0.5, ν = 4) `L(0.01) = 0.2877` (bivariate-t cdf) vs `λ = 0.2532`; L3 compares to `L(0.01)` within 3·se. For Gumbel / survival Gumbel only the dependent tail is checked: the other tail has intermediate dependence and is still ≈ 0.14 at p = 0.01. | λ̂_L(0.01) = 0.294 on seed 42. |
| R5 | §11.1 P8, §11.8 | Tolerances set by the references' own precision: Owen's-T benchmark vs `multivariate_normal.cdf` at `1e-6` (Genz integration error), Higham's 3×3 example at `1e-4` (published to 4 decimals). | Owen vs Genz agree to 3e-15 at p = 0.05, to ~1e-7 at p = 0.01. |
| R6 | §12.1 | The data lake starts 2005-01-04, so the GFC **"before" window** (ending 2007-10-09) has only 696 sessions < `min_obs = 719`. The report uses all available sessions (`min_obs = ⌈0.95·696⌉`) and labels the window "shortened". The rolling history starts at the first month-end with a full 756-session window, **2008-01-31**. | `InsufficientDataError` on the strict window. |
| R7 | §12.1, Q13 | The pairwise-complete GFC panel uses **p = 0.10**: SPY–HYG has 481 and SPY–EMB 305 common sessions in the window ending 2009-03-09, so `k = ⌊0.05·T⌋` = 24 / 15 < `TAIL_MIN_COUNT`. Likewise `TAIL_GRID` points 0.01 and 0.025 are infeasible at T = 756 (k = 7, 18); the tail-concentration figure uses q ≥ 0.05. | — |
| R8 | §9.4 | HRP weights (252-session simple window) can sit on assets not yet eligible in the 756-session tail window (HYG/EMB/DBC in 2008–2010). `tail_risk_history` drops them, renormalizes the rest and records `weight_dropped` per date and portfolio. | — |
| R9 | §9.2–9.4 | Additive API: `tail_risk_many` (several portfolios share one simulation; `tail_risk` delegates to it), `api.tail.log_window`, `var_backtest` (detail + Kupiec summary), `tail_risk_history(..., extra_copulas=)`, `DependenceHistory.pairs_frame / summary_frame`, `tail_concentration_se`, `min_count` keyword on `empirical_tail_dependence`, `PseudoObservations.values`, `EmpiricalTail.max_share_single_date`, `MarginModel.heavy_tail`, `kupiec_pof` / `var_exceedances` in `risk.evaluation`. `tail_dependence` requires `CopulaSpec(family="student_t")`. | — |
| R10 | §7.1 | Upper-tail indicator written `B = 1{R ≥ T + 1 − k}` (identical to `R > T − k` for integer ranks) so the lower/upper swap under negation is exact with mid-ranks (P2). | — |
