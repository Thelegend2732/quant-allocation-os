# Spec 07 — Black-Litterman Return Model & Mean-Variance Optimization

| Field | Value |
|---|---|
| Status | **APPROVED — 2026-12-08** (decisions in §17) · Rev 1 (§18) **APPROVED — 2026-12-08** · **IMPLEMENTED — 2026-12-08** (Phase 3 closed) · Rev 2 (§19) **APPROVED — 2026-12-09** · together with Spec 06 Rev 2 (§4.5 here, recorded in Spec 06 §19) |
| Packages | `quant_os.optimizers.views` (view schema, PIT signal views), `quant_os.optimizers.black_litterman` (equilibrium prior, Ω calibration, posterior), `quant_os.optimizers.mean_variance` (utility, target-return min-variance, max-Sharpe, frontier), `quant_os.viz.black_litterman` (figures), `quant_os.api.allocation` (additive: return model in the PIT input build), `config/views/` (versioned view files), `scripts/` (Phase 3 BL / MV report) |
| Depends on | Spec 00 (conventions, Rev 2 finalization), Spec 01/03 (`load_returns`, `load_macro` PIT, `load_risk_free`, registry), Spec 02 (`estimation_window`, `Covariance`), Spec 04 (`estimate_covariance`, `CovarianceSpec`, `is_singular`), Spec 06 (+ Rev 1: `OptimizationInputs`, `AllocationResult`/`AllocationHistory`, `ConstraintSet` and presets, `omega(w, rc, k)` homogenized constraints, `finalize_weights`, `solve`, `drift_weights`, `allocation_histories`, `risk_budgeting_newton`, `cvar_weights`) |
| Delivery | **Phase 3**, roadmap item 2 (Black-Litterman with view confidence) + mean-variance / max-Sharpe (Spec 06 non-goal). Closes Phase 3. Requires **Spec 06 Rev 2** (additive contract changes, §4.5). |
| References | Markowitz (1952) *Portfolio selection*, JF 7; Merton (1972) *An analytic derivation of the efficient portfolio frontier*, JFQA 7; Charnes & Cooper (1962) *Programming with linear fractional functionals*, NRLQ 9; Black & Litterman (1992) *Global portfolio optimization*, FAJ 48(5); He & Litterman (1999) *The intuition behind Black-Litterman model portfolios*, Goldman Sachs; Satchell & Scowcroft (2000) *A demystification of the Black-Litterman model*, J. Asset Mgmt 1; Idzorek (2005) *A step-by-step guide to the Black-Litterman model*; Walters (2014) *The Black-Litterman model in detail*, SSRN 1314585; Meucci (2010) *The Black-Litterman approach: original model and extensions*, SSRN 1117574; Fusai & Meucci (2003) *Assessing views*, Risk 16(3); Theil (1971) *Principles of Econometrics* (mixed estimation); Grinold & Kahn (2000) *Active Portfolio Management* ch. 10 (alpha = IC · vol · score); Michaud (1989) *The Markowitz optimization enigma*, FAJ 45(1); Doeswijk, Lam & Swinkels (2014) *The global multi-asset market portfolio, 1959–2012*, FAJ 70(2); Cornuéjols & Tütüncü (2007) *Optimization Methods in Finance* §8.2 (max-Sharpe as a QP) |

---

## 1. Purpose and scope

Spec 06 delivered every allocator that needs only risk. The two return-dependent pieces left in Phase 3 are delivered here:

1. **Mean-variance optimization** on the Spec 06 contract and constraint engine: quadratic-utility maximization, minimum variance with a return target, and maximum Sharpe ratio (Charnes-Cooper homogenization), plus the efficient frontier. All three embed every Spec 06 constraint natively (box, group, turnover).
2. A **return model layer** producing the `μ` those optimizers (and Spec 06 Mean-CVaR) consume, of which the main model is **Black-Litterman**: equilibrium prior `Π = δΣw_eq` on our robust `Σ` (Phase 2), a structured schema of absolute and relative views `(P, Q, Ω)` with three uncertainty calibrations (He-Litterman, Idzorek, manual), and the exact posterior `μ_BL`, `Σ_BL`. Views are point-in-time: static views carry an effective date, signal views are pure functions of data known at `t`.
3. **Homogeneous outputs**: results are `AllocationResult` / `AllocationHistory` (Spec 06 §4.4) with an optional, additive expected-return report; the BL posterior is a standalone typed object for diagnostics.
4. A Plotly **diagnostic report** on the 14 ETFs: equilibrium vs posterior returns under illustrative views, the impact of each view, confidence sweeps, and the resulting weights and frontiers under `long_only` and `policy`; a monthly history with PIT signal views only, side by side with historical-mean MV to make Michaud's "error maximization" visible.

**Non-goals:** performance, P&L, Sharpe *realized*, walk-forward (Phase 5 — this spec reports ex-ante quantities and turnover only); regime-conditional priors (Phase 4); shorting and leverage (Spec 06 Q7 stays: long-only, fully invested); Meucci's entropy pooling, fully-Bayesian / augmented BL variants, factor-model views (§16 Q12); robust MV (uncertainty sets) and resampled efficiency; transaction-cost models beyond Spec 06's linear turnover penalty.

## 2. Notation

| Symbol | Meaning |
|---|---|
| `N'` | eligible assets at `t` (Spec 06 §4.3, Σ-only rule) |
| `Σ` | `N' × N'` daily covariance of simple returns (`Covariance.matrix`, any `CovarianceSpec`), unbiased scale |
| `r_f` | daily simple risk-free rate at `t` (`load_risk_free`, DTB3 as known at `t`, Spec 00 §3) |
| `μ`, `μ^ex` | daily expected simple returns, total and in excess of `r_f` (`μ = μ^ex + r_f 1`) |
| `w_eq` | equilibrium (reference) weights on the eligible set, `1ᵀw_eq = 1`, `w_eq ≥ 0` |
| `δ` | risk-aversion coefficient of the equilibrium investor (dimensionless, §5.3) |
| `Π` | `N'` implied equilibrium **excess** returns, daily |
| `τ` | scalar uncertainty of the prior mean relative to `Σ` |
| `K` | number of active views at `t` |
| `P` | `K × N'` pick matrix; `Q` (`K`) view returns (daily excess); `Ω` (`K × K`, diagonal) view uncertainty, same units as `Σ` (§6.4) |
| `C_k` | Idzorek confidence of view `k`, `C_k ∈ [0, 1]` |
| `μ_BL`, `M`, `Σ_BL` | posterior mean (excess, daily), posterior covariance of the mean, posterior predictive covariance `Σ + M` |
| `γ` | risk aversion of the mean-variance optimizer (dimensionless) |
| `Ω_c` | the Spec 06 feasible set (`ConstraintSet` resolved on the eligible set); written `𝒲` here to avoid the clash with the view matrix `Ω` |
| `w̃` | pre-trade drifted weights (Spec 06 §5.5) |

**Units.** Everything inside the optimizers is daily (Spec 00 §2). The API and view files speak **annualized arithmetic** returns (`× 252`) and annualized volatilities (`× √252`), converted at the boundary; this is the explicit Spec 00 §2 exception for optimizers ("arithmetic annualization … only inside an optimizer whose spec says so"). `δ`, `γ`, `τ`, `C_k` and Sharpe-ratio-based quantities are frequency-free (§6.4, §13.1 BL6).

## 3. Pipeline

```
load_returns(kind="simple", as_of=t) ─ estimation_window(252) ─ estimate_covariance(estimator)  → Σ        Spec 02/04
load_risk_free(as_of=t)                                                                        → r_f      Spec 03
                     │
   ReturnModelSpec ──┼─ "historical": mean of 756-session simple returns − mean r_f            (illustrative, Spec 06 Q11)
                     ├─ "equilibrium": w_eq (§5.2) → Π = δΣw_eq                               (BL with no views)
                     └─ "black_litterman":
                          w_eq, δ → Π                                                            §5
                          views at t:  static (config/views/*.toml, effective_from ≤ t)          §6.1
                                       signal (momentum / macro carry, PIT data ≤ t)            §6.2
                          eligibility filter → P, Q;  Ω (He-Litterman | Idzorek | manual)       §6.3–6.5
                          posterior μ_BL, M, Σ_BL                                               §7
                     │
                     ▼
          ReturnModel (μ^ex, r_f, Σ_mv, diagnostics)  ──▶ OptimizationInputs.returns  (+ inputs.mu = μ^ex + r_f, total daily, for Spec 06 Mean-CVaR)
                     │
  ConstraintSet ─▶ check_feasibility (Spec 06 §5.4)
                     │
                     ▼
          allocate(inputs, MeanVarianceSpec | CVaRSpec(min_return) | any Spec 06 spec, constraints)        §8
                     │
                     ▼
          finalize_weights (Spec 00 Rev 2 + Spec 06 Rev 1 R5) ─▶ AllocationResult (+ expected: ExpectedReturnReport)
```

Black-Litterman is a **return model**, not an allocator: its output can feed MV (utility / target / Sharpe) or Mean-CVaR. Every function in `views`, `black_litterman` and `mean_variance` is pure; only `quant_os.api` loads returns, macro series, the risk-free rate and view files.

## 4. Contracts

### 4.1 `ReturnModelSpec` (frozen pydantic, discriminated union on `kind`)

```python
class HistoricalMeanSpec:   kind: Literal["historical"];  window: int = DEFAULT_SCENARIO_WINDOW   # 756
class EquilibriumSpec:      kind: Literal["equilibrium"]; prior: PriorSpec = PriorSpec()
class BlackLittermanSpec:   kind: Literal["black_litterman"]
                            prior: PriorSpec = PriorSpec()
                            tau: float | Literal["1/T"] = DEFAULT_BL_TAU                        # 0.05 (Q4)
                            views: tuple[ViewSpec | SignalViewSpec, ...] = ()
                            views_file: Path | None = None                                     # merged with `views`
                            default_uncertainty: Literal["he_litterman", "idzorek"] = "he_litterman"
                            on_ineligible: Literal["renormalize", "drop"] = "renormalize"    # Q7

class PriorSpec:            weights: Literal["reference", "equal", "inverse_vol", "erc"] = "reference"   # Q1
                            reference_weights: Mapping[str, float] | None = None               # None ⇒ REFERENCE_WEIGHTS (§5.2)
                            delta: float | Literal["target_sharpe"] = DEFAULT_RISK_AVERSION    # 2.5 (Q2)
                            target_sharpe: float = DEFAULT_TARGET_SHARPE                       # used only if delta="target_sharpe"
```

`EquilibriumSpec` is `BlackLittermanSpec(views=())` in all but name; it exists so the report and histories label the prior cleanly.

### 4.2 `ReturnModel` (frozen pydantic, arrays read-only, `float64`)

| Field | Type | Notes |
|---|---|---|
| `as_of` | `date` | |
| `kind` | `str` | `"historical" \| "equilibrium" \| "black_litterman"` |
| `assets` | `tuple[str, ...]` | `= cov.assets` (eligible, canonical order of the covariance) |
| `mu_excess` | `(N',)` | daily excess expected returns (`Π`, `μ_BL` or historical) |
| `rf_daily` | `float` | `r_f` at `t` |
| `cov_prior` | `(N', N')` | `Σ` |
| `cov_posterior` | `(N', N') \| None` | `Σ_BL = Σ + M` (BL / equilibrium only) |
| `bl` | `BLPosterior \| None` | full Black-Litterman object (§7.4) |
| `label` | `str` | e.g. `"bl[reference,δ=2.5,τ=0.05,he_litterman,K=3]"` |

### 4.3 `ViewSpec` and `SignalViewSpec`

```python
class Leg:            assets: tuple[str, ...]
                      weighting: Literal["equal", "equilibrium", "explicit"] = "equal"
                      weights: Mapping[str, float] | None = None          # only for "explicit"

class Uncertainty:    # exactly one of the three
                      HeLitterman()                                      # ω_k = p_k τΣ p_kᵀ
                      Idzorek(confidence: float)                         # C_k ∈ [0, 1]
                      Manual(std_ann: float)                             # σ_view, annualized, of the view's expected return

class ViewSpec:       name: str
                      kind: Literal["absolute", "relative"]
                      long: Leg
                      short: Leg | None = None                           # required iff kind == "relative"
                      q_ann: float                                       # annualized arithmetic EXCESS return (absolute) / spread (relative)
                      uncertainty: Uncertainty | None = None            # None ⇒ BlackLittermanSpec.default_uncertainty
                      effective_from: date                               # first decision date at which the view exists (PIT)
                      expires: date | None = None                        # last decision date (inclusive)
                      rationale: str = ""                                # free text, carried into diagnostics

class SignalViewSpec: name: str
                      signal: Literal["momentum_xs", "credit_carry", "term_carry"]   # §6.2
                      params: Mapping[str, float | int | str] = {}
                      uncertainty: Uncertainty | None = None
                      effective_from: date | None = None                 # None ⇒ first date the signal is computable
```

Pick-row construction (one row `p_k` per view, over the eligible set):

- **absolute:** `p_k` = long-leg weights, summing to `+1` (a single asset is the unit vector; a basket is a portfolio view).
- **relative:** long leg sums to `+1`, short leg to `−1`, so `p_k 1 = 0` and `q_k` is a spread (the risk-free rate cancels).
- Leg weighting: `equal` (`1/|leg|`), `equilibrium` (proportional to `w_eq` inside the leg — Idzorek's market-cap weighting), `explicit` (renormalized to `±1`).
- A ticker in both legs, an unknown ticker, or `q_ann` non-finite → `ValueError` at validation.

### 4.4 `MeanVarianceSpec` (new member of the Spec 06 `OptimizerSpec` union)

```python
class MeanVarianceSpec(_Spec):
    kind: Literal["mean_variance"] = "mean_variance"
    objective: Literal["utility", "min_variance", "max_sharpe"] = "utility"
    risk_aversion: float | None = None        # γ > 0; None ⇒ δ of the return model (BL / equilibrium), else ValueError
    target_return: float | None = None        # annualized arithmetic; required iff objective == "min_variance"
    target_basis: Literal["excess", "total"] = "excess"     # Q8
    cov_source: Literal["prior", "posterior"] = "posterior" # Σ or Σ_BL (Q5); "posterior" = Σ when the model has none
    turnover_penalty: float = 0.0             # κ ≥ 0, objective units per unit of ½‖Δw‖₁ (as CVaRSpec)
```

`label()` examples: `"mean_variance[utility,γ=2.5,Σ_BL]"`, `"mean_variance[max_sharpe,Σ]"`, `"mean_variance[min_variance,target=6.0%ex]"`. `allocate` raises `ValueError("mean_variance requires inputs.returns")` when no return model is present.

### 4.5 Spec 06 Rev 2 — additive contract changes (proposed together with this spec)

| # | Spec 06 section | Change | Compatibility |
|---|---|---|---|
| R1 | §4.1 | `OptimizationInputs.returns: ReturnModel \| None = None`. Validation: `returns.assets == cov.assets`, `returns.cov_prior` equals `cov.matrix` bitwise. When set, `inputs.mu` **must** equal `returns.mu_excess + returns.rf_daily` (the API fills both; a mismatch raises). | default `None` ⇒ every Spec 06 call unchanged |
| R2 | §4.4 | `AllocationResult.expected: ExpectedReturnReport \| None = None` — `mu_excess_ann` (N, full universe, NaN for ineligible), `portfolio_excess_ann = 252·μ^exᵀw`, `portfolio_total_ann`, `vol_ann` (on the Σ used by the optimizer), `sharpe_ex_ante = √252·μ^exᵀw / √(wᵀΣ_mv w)`, `return_model` label. Filled for **every** allocator when `inputs.returns` is set (so risk-based portfolios can be placed on the same frontier); `None` otherwise. | default `None` |
| R3 | §4.5 | `MeanVarianceSpec` added to the `OptimizerSpec` union (§4.4 here). | additive |
| R4 | §10 | `optimization_inputs(..., mu=...)` accepts `Literal["historical"] \| ReturnModelSpec \| None`; `"historical"` keeps its current meaning exactly (Spec 06 Q11). `allocation_histories(..., return_model=...)` builds the return model once per date, shared by every spec × preset (Spec 06 Rev 1 R7 pattern). | `"historical"` path bitwise unchanged |
| R5 | §5.6 table | Row added: **Mean-variance (utility, min-variance, max-Sharpe): all constraints native** (max-Sharpe via the homogenized `omega(y, rc, k)` already used by risk budgeting §7.2b). | additive |

## 5. Equilibrium prior

### 5.1 Reverse optimization

The equilibrium investor holds `w_eq` and maximizes `μ^exᵀw − (δ/2) wᵀΣw` without a budget constraint; the first-order condition gives the implied excess returns

```
Π = δ Σ w_eq                    (daily, excess)
```

Π inherits every property of `Σ`: estimator choice (sample default, LW-CC etc. via `estimator=`, Spec 04 Q10), 252-session window, eligible set. `is_singular=True` covariances are rejected (Spec 06 E6) — the detoned matrix is for clustering only.

### 5.2 Equilibrium weights `w_eq` (Q1)

No market-capitalization source exists in the data lake, and an ETF AUM snapshot is (a) look-ahead (today's AUM applied to 2006) and (b) not the market portfolio (AUM reflects product popularity, not outstanding supply). Four PIT-safe sources:

| `weights` | Definition at `t` | PIT | Comment |
|---|---|---|---|
| `reference` (**proposed default**) | constant `REFERENCE_WEIGHTS`, restricted to the eligible set and renormalized | yes (a policy constant, not data) | a "global multi-asset market portfolio" proxy in the spirit of Doeswijk, Lam & Swinkels (2014), rounded; owner to confirm values |
| `equal` | `1/N'` | yes | skfolio `EquilibriumMu` default; implies very high `Π` for SHY relative to its risk |
| `inverse_vol` | `σ_i⁻¹ / Σ σ_j⁻¹` from `Σ` | yes (from the same window) | with equal pairwise correlations it implies **equal Sharpe ratios** for every asset — a "no-information" prior |
| `erc` | Spec 06 §7.2a Newton on `Σ` | yes | "risk-parity prior" (Spec 06 §15 preview); `Π_i = δ σ²(w) b_i / w_i` — each asset's implied premium is inversely proportional to its weight |

Proposed `REFERENCE_WEIGHTS` (sum 1, chosen so that `w_eq ∈ 𝒲_policy` apart from turnover):

| Group | Weights | Group total |
|---|---|---|
| equity | SPY 0.25, IWM 0.05, EFA 0.14, EEM 0.06 | 0.50 |
| govt | SHY 0.05, IEF 0.10, TLT 0.06, TIP 0.04 | 0.25 |
| credit | LQD 0.12, HYG 0.03, EMB 0.03 | 0.18 |
| real_assets | VNQ 0.03, GLD 0.02, DBC 0.02 | 0.07 |

Eligibility: weights of ineligible assets are dropped and the rest renormalized (late entrants HYG/EMB/DBC before ≈ 2008–2010; Spec 06 E11); eligible assets missing from a user mapping get 0; if every positive reference weight is ineligible → `InsufficientDataError("equilibrium weights have no eligible support")`. Mapping values must be `≥ 0` and sum to a positive number (renormalized; a warning if the given sum differs from 1 by more than `1e-6`).

### 5.3 Risk aversion `δ` (Q2)

- `delta = 2.5` fixed (**proposed default**; He & Litterman 1999 use 2.5; Idzorek 2005 3.07). `δ` is **frequency-free**: `Π_ann = 252·Π_d = δ·(252 Σ_d) w_eq`.
- `delta = "target_sharpe"`: `δ = SR* / σ_eq` with `σ_eq = √(252 · w_eqᵀΣw_eq)` and `SR* = DEFAULT_TARGET_SHARPE` (annualized Sharpe of the equilibrium portfolio, proposal `0.35`). Then `w_eqᵀΠ·252 = SR*·σ_eq` exactly — the prior's Sharpe is pinned whatever the volatility regime, so `Π` scales with `σ_eq` instead of `σ_eq²`.
- Estimating `δ` from the realized excess return of `w_eq` over a window is **not offered**: the sample mean is too noisy (a negative `δ` in 2008 inverts the prior); it is listed in Q2 for completeness.
- `δ ≤ 0` or non-finite → `ValueError`.

## 6. Views

### 6.1 Static views (`config/views/*.toml`, versioned in git — Q6)

```toml
schema_version = 1
[[view]]
name = "gold_absolute"
kind = "absolute"
long = { assets = ["GLD"] }
q_ann = 0.02                       # +2% p.a. excess of T-bills
uncertainty = { idzorek = 0.25 }   # or { manual_std_ann = 0.05 } or "he_litterman"
effective_from = 2026-12-07
rationale = "illustrative: central-bank demand"

[[view]]
name = "em_over_dm"
kind = "relative"
long  = { assets = ["EEM"] }
short = { assets = ["EFA"], weighting = "equal" }
q_ann = 0.015
effective_from = 2026-12-07
```

**PIT rule:** a static view is active at `t` iff `effective_from ≤ t ≤ expires` (if set). A view file written today with `effective_from` in the past is the owner's explicit assertion that the view existed then; the report and the history **never** backdate the illustrative views (their `effective_from` is the report's `as_of`). A loader test rejects a file whose `effective_from` is later than the file's git-commit date only as a warning (git is outside `src/`; the rule is documented, not enforced in pure code).

### 6.2 Signal views (pure functions of PIT data — illustrative, Q9)

Each signal maps data `≤ t` to `(p_k, q_k)` and is a **pure** function of arrays passed in by the API (returns panel, macro panel as known at `t`). Magnitudes follow Grinold & Kahn's `alpha = IC · vol · score`: `q_k = κ · σ_ann(p_k) · s_k`, with `σ_ann(p_k) = √(252 · p_kΣp_kᵀ)`, `κ = VIEW_SIGNAL_IC = 0.10` (an information coefficient, owner to confirm) and `s_k` the signal score (z-score clipped to `[−3, 3]`, or `+1` for a sorted long/short). No signal is fitted to future returns; `κ` is a constant.

| `signal` | Construction at `t` | Data | Default uncertainty |
|---|---|---|---|
| `momentum_xs` (relative) | 12-1 month total return per eligible **risky** asset (excludes `rates_short`): `Σ` log returns over sessions `(t−252, t−21]`; long the top `n` (default 3), short the bottom `n`, equal weights; `s = +1` | `load_returns(kind="log", as_of=t)` | Idzorek 25 % |
| `credit_carry` (relative) | long `{LQD, HYG}` (equilibrium-weighted) vs short `IEF`; `s = z(BAA10Y)` over the trailing `MACRO_Z_WINDOW = 1260` sessions (5 years) of values **as known at `t`**; wide spreads ⇒ positive credit view | `load_macro("BAA10Y", as_of=t)` (release-date aligned, Spec 03; first usable `t+1` after release) | Idzorek 25 % |
| `term_carry` (relative) | long `TLT` vs short `SHY`; `s = z(T10Y2Y)` over the trailing 1260 sessions as known at `t`; steep curve ⇒ positive duration view | `load_macro("T10Y2Y", as_of=t)` | Idzorek 25 % |

Insufficient history for a signal (`< 252 + 21` sessions for momentum, `< ⌈0.95·1260⌉` macro observations for a z-score), an empty leg after eligibility, or `|s| < 1e-12` ⇒ the view is **inactive** at `t`, reason recorded (`"signal_insufficient_history"`, `"leg_ineligible"`, `"zero_signal"`). These are illustrative tilts to exercise the machinery, not research claims; the report labels them so.

### 6.3 Eligibility of views at `t` (Q7)

`P` is built on the eligible set of `Σ`. For each view:

- `on_ineligible = "renormalize"` (**proposed**): drop ineligible tickers from each leg and renormalize the leg to `±1`; if a leg becomes empty, the view is dropped (`"leg_ineligible"`). For `equilibrium` weighting the renormalization uses `w_eq` on the surviving tickers.
- `on_ineligible = "drop"`: any ineligible ticker drops the whole view.
- Dropped views never raise; they are listed in `BLPosterior.dropped` with the reason. A view with zero prior variance (`p_kΣp_kᵀ ≤ VAR_FLOOR · max diag Σ`) is dropped (`"degenerate_view_portfolio"`).

### 6.4 Units of `Q` and `Ω` (frequency consistency)

The posterior (§7) is **jointly homogeneous of degree 1** in `(Σ, Π, Q, Ω)`: multiplying all four by `c` multiplies `μ_BL`, `M` and `Σ_BL` by `c`. Hence `Ω` must be expressed in **the same units as `Σ`**, not as the variance of a daily mean:

```
q_k(daily)  = q_ann / 252
ω_k(daily)  = ω_k(ann) / 252        with  ω_k(ann) = σ_view,k²   (manual)
```

(`ω/252²` would be the variance of a daily mean, but `τΣ_d = τΣ_ann/252` is scaled by `1/252` too; only the `1/252` convention makes daily and annual computations agree, tested in BL6.) He-Litterman and Idzorek `Ω` are built from `τΣ` and are automatically consistent.

### 6.5 Uncertainty calibration `Ω = diag(ω_1, …, ω_K)` (Q3)

| Method | `ω_k` | Properties |
|---|---|---|
| He-Litterman (1999) — default | `p_k τΣ p_kᵀ` | view as uncertain as the prior of its own portfolio; `μ_BL` **independent of `τ`** (both terms scale with `τ`) |
| Idzorek (2005), closed form (Walters 2014) | `ω_k = (1/C_k − 1) · p_k τΣ p_kᵀ`, `C_k ∈ (0, 1)` | `C_k = 1` ⇒ `ω_k = 0` (certain view, §7.2); `C_k = 0` ⇒ view **removed** (exact limit `ω_k → ∞`, not an epsilon); `C = ½` ⇒ He-Litterman; `μ_BL` independent of `τ` |
| Manual | `ω_k = σ_view,k² / 252` | `σ_view` in annualized return units; depends on `τ` through the prior term |

**Idzorek identity (tested, BL4).** For a single view in isolation, with the unconstrained weights `w(ω) = (δΣ)⁻¹ μ_BL(ω)`, i.e. `w(ω) − w_eq = (τ/δ) p_kᵀ (q_k − p_kΠ) / (s_k + ω_k)` with `s_k = p_kτΣp_kᵀ`, the tilt ratio is `(w(ω) − w_eq) / (w(0) − w_eq) = s_k / (s_k + ω_k) = C_k`. So the closed form reproduces Idzorek's "percentage of the 100 %-confidence tilt" **exactly**, not approximately; the original step-by-step procedure (numerical root-find on `ω_k`) is kept only as a test oracle. Multi-view: each `ω_k` is calibrated on its view alone (Idzorek's procedure), so with correlated views the joint tilt differs from `C_k` — documented, shown in the confidence-sweep figure. skfolio's `view_confidences` uses this same closed form (parity test R1).

`Ω` is diagonal by construction (independent views). A full `Ω` is out of scope (Q12).

## 7. Posterior

### 7.1 Mean and covariance (update / "Kalman" form — the implemented form)

```
A      = P τΣ Pᵀ + Ω                                   (K × K)
λ      = A⁻¹ (Q − PΠ)                                  (scipy.linalg.solve, assume_a="pos")
μ_BL   = Π + τΣ Pᵀ λ                                   (daily, excess)
M      = τΣ − τΣ Pᵀ A⁻¹ P τΣ                           (posterior covariance of the mean; PSD)
Σ_BL   = Σ + M                                         (posterior predictive covariance)
```

- Requires only `A ≻ 0`, so certain views (`ω_k = 0`) are handled exactly whenever the certain rows of `P` are linearly independent and `Σ ≻ 0` on their span (§7.2). `Σ_BL` is re-symmetrized and PSD-checked (Spec 00 §5); `M` is computed as `τΣ − Vᵀ A⁻¹ V` with `V = PτΣ`, never by explicit inversion.
- **Equivalent precision form** (Theil mixed estimation; test oracle only, needs `Ω ≻ 0`): `μ_BL = [(τΣ)⁻¹ + PᵀΩ⁻¹P]⁻¹ [(τΣ)⁻¹Π + PᵀΩ⁻¹Q]`, `M = [(τΣ)⁻¹ + PᵀΩ⁻¹P]⁻¹`.
- **No views** (`K = 0`): `μ_BL = Π`, `M = τΣ`, `Σ_BL = (1 + τ)Σ`.
- **`τ` (Q4):** `0.05` (He-Litterman; skfolio default) or `"1/T"` with `T` = covariance window length (`1/252 ≈ 0.004`, Meucci/Walters "uncertainty of a sample mean"). With He-Litterman or Idzorek `Ω`, `τ` affects only `M` / `Σ_BL`, never `μ_BL`.

### 7.2 Certain views (`C_k = 1`)

With `ω_k = 0` for `k ∈ 𝒦₁`: the posterior satisfies `P_𝒦₁ μ_BL = Q_𝒦₁` exactly (to `1e-10` relative). If the rows `P_𝒦₁` are linearly dependent (rank `< |𝒦₁|`, checked by a pivoted QR with tolerance `1e-10·‖P‖`) → `ConfigurationError("certain views are linearly dependent")` — they are either redundant or contradictory, and the model cannot tell which. Dependent rows with `Ω ≻ 0` are allowed (two noisy opinions on the same portfolio average out).

### 7.3 View diagnostics

| Quantity | Formula | Use |
|---|---|---|
| per-view contribution | `μ_BL − Π = Σ_k τΣ p_kᵀ λ_k` (exact additive split) | view-impact figure |
| view consistency (Theil 1971; Fusai & Meucci 2003) | `χ²_views = 252 · (Q − PΠ)ᵀ A⁻¹ (Q − PΠ)` (annualized inputs, Rev 1 R9) ~ `χ²_K` under the prior; p-value `1 − F_{χ²_K}(χ²_views)` | flags views far from equilibrium (p < 0.05 marked in the report; no automatic action) |
| per-view sensitivity | `∂χ²/∂q_k = 2 (A⁻¹(Q − PΠ))_k = 2λ_k` | which view drives inconsistency |
| implied tilt | unconstrained `w_BL − w_eq = (1/δ) Pᵀ λ · τ` (He-Litterman's `Pᵀ Λ`) — reported as `tilt_weights_unconstrained` | "how the views move weights before constraints" |
| posterior uncertainty | `√diag(M)·252` (annualized standard error of `μ_BL`) | error bars in the prior/posterior figure |

### 7.4 `BLPosterior` (frozen pydantic, read-only arrays)

`as_of`, `assets`, `w_eq`, `w_eq_source`, `delta`, `tau`, `pi`, `mu_bl`, `sigma`, `m`, `sigma_bl`, `p (K×N')`, `q (K)`, `omega (K)`, `views` (active `ViewRecord`: name, kind, source static/signal, uncertainty method, `C_k` or `σ_view`, `q_ann`, signal score), `dropped` (name → reason), `contributions (K×N')`, `chi2`, `chi2_pvalue`, `lambda_ (K)`, `tilt_weights_unconstrained (N')`. Daily units; `*_ann` properties for display.

## 8. Mean-variance optimization (`quant_os.optimizers.mean_variance`)

All three objectives solve on the canonical sort of the eligible set and scatter back (Spec 06 §7); every constraint of `𝒲` is native; finalization is Spec 06 §5.7 / Rev 1 R5. `Σ_mv` = `Σ` or `Σ_BL` per `cov_source`; `μ` = `ReturnModel.mu_excess` (daily). Numerical scaling (Spec 06 R2/R13 lessons): solve on `Σ̂ = Σ_mv / s`, `s = mean diag Σ_mv`, and `μ̂ = μ / s` (utility, min-variance) or `μ̂ = μ / ‖μ‖_∞` (max-Sharpe); minimizers are unchanged by construction (tested, MV5).

### 8.1 Quadratic utility

```
maximize_{w ∈ 𝒲}   μ^exᵀ w − (γ/2) wᵀ Σ_mv w  − κ · ½ Σ_{i∈E} t_i ,    t ≥ |w − w̃|
solved as  minimize ½ wᵀΣ̂w − μ̂ᵀw / γ + (κ/(γ s)) · ½ 1ᵀt                     (QP, CLARABEL, psd_wrap)
```

- `γ = None` ⇒ `γ = δ` of the return model (`ValueError` for `historical`, which has no `δ`).
- **Cash invariance:** with `1ᵀw = 1`, replacing `μ^ex` by `μ^ex + c1` changes the objective by a constant; `r_f` never affects utility weights (MV4).
- Unconstrained budget-only closed form (test oracle): `w* = Σ⁻¹(μ − η1)/γ`, `η = (1ᵀΣ⁻¹μ − γ)/(1ᵀΣ⁻¹1)`.
- **No-view consistency (central property):** `μ = Π`, `γ = δ`, `cov_source="prior"`, `w_eq ∈ 𝒲` ⇒ `w* = w_eq` (η = 0, the budget constraint is slack at the equilibrium). With `cov_source="posterior"` (`Σ_BL = (1+τ)Σ`) the budget-only optimum is instead
  ```
  w* = (w_eq + τ · w_GMV) / (1 + τ),     w_GMV = Σ⁻¹1 / 1ᵀΣ⁻¹1
  ```
  — a `τ/(1+τ) ≈ 4.8 %` shift towards GMV (i.e. towards SHY on this universe). This is He & Litterman's `w_eq/(1+τ)` result once the budget is imposed; it is the crux of Q5.
- Extreme aversion: `γ → ∞` ⇒ `w* → GMV on 𝒲` (Spec 06 `gmv_long_only`); `γ → 0⁺` ⇒ `w*` → a maximizer of `μᵀw` on `𝒲` (LP; tie-broken by the quadratic term, hence unique). `γ ≤ 0` → `ValueError`. Tests use `γ ∈ {1e-4, 1e6}` (MV3) — the scaled form keeps both well conditioned.

### 8.2 Minimum variance with a return target

```
minimize_{w ∈ 𝒲}   wᵀ Σ_mv w         subject to   μ_bᵀ w ≥ r_target / 252
```

`μ_b = μ^ex` (`target_basis="excess"`, proposed) or `μ^ex + r_f 1` (`"total"`, the Spec 06 Mean-CVaR convention). `r_target > max_{w∈𝒲} μ_bᵀw` → `InfeasibleConstraintsError` (Spec 06 E8); `r_target ≤ μ_bᵀ w_GMV(𝒲)` ⇒ the constraint is slack and the result is GMV on `𝒲` (reported as non-binding). Unconstrained closed form (Merton 1972) with `a = 1ᵀΣ⁻¹1, b = 1ᵀΣ⁻¹μ, c = μᵀΣ⁻¹μ, d = ac − b²` is the test oracle.

### 8.3 Maximum Sharpe ratio (Charnes-Cooper)

```
maximize_{w ∈ 𝒲}   μ^exᵀ w / √(wᵀ Σ_mv w)
```

Valid iff `max_{w∈𝒲} μ^exᵀw > 0` (checked by LP first; otherwise `OptimizationError("no feasible portfolio has positive expected excess return; max-Sharpe undefined")`). With `y = k w`, `k > 0`:

```
minimize_{y, k}   yᵀ Σ̂ y
subject to        μ̂ᵀ y = 1 ,   k ≥ 0
                  omega(y, rc, k)          # 1ᵀy = k ;  k·l ≤ y ≤ k·u ;  k·L_g ≤ 1_gᵀy ≤ k·U_g ;  Σ_E |y − k w̃| ≤ k(2τ+s)
w = y / k
```

Exactly the homogenization Spec 06 §7.2b already implements (`omega(w, rc, k)`); every linear constraint stays linear, so the program is a convex QP. Positive homogeneity of the ratio makes the transformation exact. `k* ≤ 1e-12` (numerically unbounded `y`) → `OptimizationError`. The unconstrained (budget-only) tangency `w ∝ Σ⁻¹μ^ex / 1ᵀΣ⁻¹μ^ex` (requires `1ᵀΣ⁻¹μ^ex > 0`) is the test oracle. `turnover_penalty > 0` is **not** supported for max-Sharpe (the ratio is not additive in a penalty; `ValueError`) — the turnover *cap* is.

### 8.4 Frontier

`mv_frontier(inputs, spec, constraints, n_points=FRONTIER_POINTS) -> Frontier`: targets on an even grid from `μᵀw_GMV(𝒲)` to `max_{𝒲} μᵀw`, one §8.2 QP per point (loop ≤ 20, non-temporal), plus the max-Sharpe point. Output per point: `(vol_ann, excess_ann, sharpe_ann, w)`. Same `Frontier` container as Spec 06 `efficient_frontier`.

### 8.5 Uniqueness and conditioning

`Σ_mv ≻ 0` ⇒ unique optimum for all three objectives. `Σ_BL ⪰ Σ` is never less well conditioned than `Σ` in the minimum-eigenvalue sense. Singular `Σ` (`T' < N'`, not flagged) ⇒ non-unique optimum: `NumericalWarning` (Spec 06 R9d criterion), deterministic via canonical order and solver; tests compare objectives. Status other than `optimal` after the Spec 06 R3 second pass → `OptimizationError`.

## 9. SHY and the return model

Spec 06 §6 showed every minimum-risk allocator piles into SHY. Mean-variance with `μ` changes the mechanism: with `Π = δΣw_eq`, SHY's implied premium is `δ(Σw_eq)_SHY` — tiny, because SHY's covariance with everything is tiny — so MV(Π) holds SHY at roughly its reference weight (5 %), not at 85–97 %. Historical-mean MV, by contrast, is driven by noisy `μ` and swings between corners (Michaud 1989). The report measures both (median SHY weight, effective bets, turnover); the `policy` preset still caps `rates_short ≤ 10 %`.

## 10. Edge cases

| # | Case | Behaviour |
|---|---|---|
| E1 | No views (none configured, all inactive, or all dropped) | `μ_BL = Π`, `M = τΣ`, `Σ_BL = (1+τ)Σ`; label says `K=0`; utility with `γ = δ`, `cov_source="prior"`, `w_eq ∈ 𝒲` ⇒ `w = w_eq` (to `1e-8`); `"posterior"` ⇒ §8.1 mixture. |
| E2 | `C_k = 0` | view removed before building `P` (exact limit), recorded `"zero_confidence"`. |
| E3 | `C_k = 1` | `ω_k = 0`; `p_kμ_BL = q_k` exactly; dependent certain rows → `ConfigurationError` (§7.2). |
| E4 | View references an ineligible asset at `t` (late entrant, coverage) | §6.3: renormalize legs or drop; never raises; reason recorded. |
| E5 | `w_eq` support entirely ineligible | `InsufficientDataError`. Partly ineligible → renormalized. |
| E6 | `γ` extreme | `γ = 1e6` ⇒ GMV on `𝒲` (`1e-6`); `γ = 1e-4` ⇒ max-return LP objective (`1e-6`); `γ ≤ 0`, NaN → `ValueError`. |
| E7 | All `μ^ex ≤ 0` on `𝒲` | max-Sharpe → `OptimizationError` (§8.3); utility and min-variance still defined. |
| E8 | `r_target` above `max μᵀw` / below GMV return | `InfeasibleConstraintsError` / GMV with slack target (§8.2). |
| E9 | `is_singular=True` covariance | `OptimizationError` for BL prior and MV (Spec 06 E6). |
| E10 | Singular `Σ` not flagged (`T' < N'`) | `Π`, posterior defined (`A ≻ 0` if `Ω ≻ 0` or certain views span a PD subspace); MV non-unique → warning (§8.5). |
| E11 | Degenerate view portfolio (`p_kΣp_kᵀ ≈ 0`, e.g. identical assets on both legs) | view dropped, `"degenerate_view_portfolio"`. |
| E12 | Signal not computable at `t` | view inactive, reason (§6.2). |
| E13 | `r_f` unknown at `t` (DTB3 not yet published at the start of history) | last value known at `t` (Spec 03 realtime); none at all → `InsufficientDataError`. Only max-Sharpe and `target_basis="total"` depend on `r_f`. |
| E14 | `N' = 1` | `w = [1]` (if `u ≥ 1`); BL posterior still computed; max-Sharpe requires `μ^ex > 0` else E7. |
| E15 | Column permutation | exact invariance (canonical sort), including `P` columns and `w_eq`. |
| E16 | NaN / inf in `Q`, `Ω`, `w_eq`, `μ` | `ValueError` at validation (Spec 06 E17). |
| E17 | Static view with `effective_from > t` | inactive at `t` (never an error); a view file with duplicate names → `ValueError`. |
| E18 | Negative `Π_i` (asset negatively correlated with `w_eq`, e.g. TLT in some windows) | allowed and expected; documented in the report, no clipping. |

## 11. Public API

```python
# quant_os.optimizers.views  (pure)
load_view_file(path) -> tuple[ViewSpec, ...]                                  # TOML parsing only; I/O-free given bytes
active_views(views, t) -> tuple[ViewSpec | SignalViewSpec, ...]
momentum_view(log_returns, assets, t, spec) -> ResolvedView | Inactive
macro_carry_view(macro_values, assets, t, spec, cov) -> ResolvedView | Inactive
build_pick_matrix(views, eligible, w_eq, cov, tau, on_ineligible) -> PickSet   # P, Q, Ω, records, dropped

# quant_os.optimizers.black_litterman  (pure)
equilibrium_weights(prior: PriorSpec, cov: Covariance) -> FloatArray
implied_returns(cov, w_eq, delta) -> FloatArray                               # Π = δΣw
risk_aversion(prior: PriorSpec, cov, w_eq) -> float
black_litterman(cov, w_eq, delta, tau, pick: PickSet) -> BLPosterior          # §7
idzorek_omega(p, cov, tau, confidence) -> FloatArray                          # closed form §6.5

# quant_os.optimizers.mean_variance  (pure)
mean_variance_weights(mu, cov, rc, spec, w_prev=None) -> tuple[FloatArray, SolverReport]
max_sharpe_weights(mu, cov, rc, w_prev=None) -> tuple[FloatArray, SolverReport]
mv_frontier(inputs, spec, constraints, n_points=FRONTIER_POINTS) -> Frontier
# allocate(inputs, MeanVarianceSpec(...), constraints) via the Spec 06 dispatcher

# quant_os.api.allocation  (I/O at the edge; additive, Spec 06 Rev 2 R4)
return_model(assets, as_of, spec: ReturnModelSpec, *, cov=None, settings=None, **kw) -> ReturnModel
optimization_inputs(..., mu: Literal["historical"] | ReturnModelSpec | None = None) -> OptimizationInputs
allocation_histories(..., return_model: ReturnModelSpec | None = None, ...) -> dict[(spec, preset), AllocationHistory]
```

**New constants** (`quant_os.core.constants`, Spec 07 section): `DEFAULT_RISK_AVERSION = 2.5`, `DEFAULT_TARGET_SHARPE = 0.35`, `DEFAULT_BL_TAU = 0.05`, `VIEW_SIGNAL_IC = 0.10`, `MOMENTUM_LOOKBACK = TRADING_DAYS`, `MOMENTUM_SKIP = 21`, `MOMENTUM_N = 3`, `MACRO_Z_WINDOW = 5 * TRADING_DAYS`, `SIGNAL_Z_CLIP = 3.0`, `MAX_SHARPE_K_FLOOR = 1e-12`. `REFERENCE_WEIGHTS` lives in `quant_os.data.registry` (next to `ASSET_GROUPS`).

**New error:** `ConfigurationError` already exists (Spec 06 Q7) — reused for invalid view sets.

**Units:** as §2. All `float64`.

## 12. Diagnostic report (`quant_os.viz.black_litterman`, `scripts/run_black_litterman_phase3.py`)

### 12.1 Runs

- **Single date (`as_of`)**, both presets, sample `Σ` (plus LW-CC as a second panel): priors `reference`, `equal`, `inverse_vol`, `erc`; illustrative views = the three signal views of §6.2 + one static absolute view from `config/views/illustrative.toml` dated `as_of`; Ω methods He-Litterman / Idzorek. Optimizers: MV utility (`γ = δ`, both `cov_source`), max-Sharpe, min-variance at the equilibrium portfolio's expected excess return; Mean-CVaR (Spec 06) with `min_return` from `μ_BL`; Spec 06 allocators (ERC, HRP, GMV, EW) placed on the frontier via R2.
- **History** (month-ends 2006-01 → `as_of`, strict PIT, ≈ 251 dates): return models `equilibrium`, `black_litterman` with **signal views only** (no static view is backdated), `historical` (756-session mean, illustrative); optimizer MV utility; presets `long_only`, `policy`. Runtime estimate: 3 models × 2 presets × 251 dates QPs < 50 ms + PIT loads ⇒ a few minutes (Spec 06 report took 177 s for 4,500 solves).

### 12.2 Figures (pure: data in, `go.Figure` out; fixed asset colours, Spec 02 §8.1)

| Function | Shows | Question it answers |
|---|---|---|
| `prior_posterior_figure(bl)` | Per asset: `Π` and `μ_BL` (annualized excess, bars) with `±1.96·√diag M` error bars; view targets as markers on the view portfolios | How far do the views move expected returns, and how certain is the posterior? |
| `view_impact_figure(bl)` | Stacked bars of the exact per-view contributions `τΣp_kᵀλ_k` per asset; table of `q_k`, `p_kΠ`, `p_kμ_BL`, `C_k`, χ² p-value | Which view moves which asset (including assets not in any view, through correlation)? |
| `confidence_sweep_figure(...)` | For each view alone: `C ∈ [0, 1]` vs unconstrained tilt (straight line, Idzorek identity) and vs `long_only` / `policy` MV weights | Does "x % confidence" mean x % of the tilt, and what do constraints do to it? |
| `prior_comparison_figure(models)` | `Π` under the four `w_eq` sources, implied Sharpe per asset | How much does the choice of equilibrium drive the prior? |
| `bl_weights_figure(results)` | Grouped bars: `w_eq`, MV(Π), MV(μ_BL) with Σ and Σ_BL, max-Sharpe(μ_BL), Mean-CVaR(μ_BL), MV(historical); facet per preset | Where does each model put the money; how much do constraints bind? |
| `mv_frontier_figure(frontiers, results)` | Frontiers (prior, posterior, historical) in (vol, excess return); tangency points; Spec 06 allocators as points (R2) | Where do risk-based portfolios sit relative to the BL frontier? |
| `bl_history_figure(histories)` | Stacked weights per model; SHY weight; turnover; effective bets; χ² p-value of the active signal views over time | Is BL more stable than historical-mean MV? When are the signal views inconsistent with equilibrium? |

### 12.3 Outputs

```
uv run python scripts/run_black_litterman_phase3.py --as-of 2026-12-07 --out reports/
```

`reports/black_litterman_phase3.html` (self-contained), `reports/bl_posterior_asof.csv` (asset, Π, μ_BL, s.e., per-view contribution), `reports/bl_history.csv` (date, model, preset, asset, weight, μ, turnover, χ², active views), `reports/bl_summary.csv`. Stdout: per model × preset median SHY weight, effective bets, mean monthly turnover, median ex-ante vol and Sharpe. No realized performance (Phase 5).

## 13. Tests

Run only the active modules (CLAUDE.md rule 5): `uv run pytest tests/math_properties/test_black_litterman.py tests/math_properties/test_views.py tests/math_properties/test_mean_variance.py tests/integration/test_bl_pipeline.py -q`. Generators as Spec 06 §13 (random PSD `Σ` with vols across 3 orders of magnitude, SHY-like asset; `N ∈ 1..15`), plus random view sets (`K ∈ 0..5`, absolute and relative, random legs) and random `C ∈ (0, 1)`.

### 13.1 Black-Litterman (`test_black_litterman.py`)

| ID | Property |
|---|---|
| BL1 | **No views:** `μ_BL = Π`, `M = τΣ`, `Σ_BL = (1+τ)Σ` to `1e-12` relative; `C_k = 0` for every view ≡ no views. |
| BL2 | **Asymptotics in confidence:** as `C → 1`, `Pμ_BL → Q` (certain views met to `1e-10`); as `C → 0`, `μ_BL → Π`; `‖μ_BL(C) − Π‖` monotone in `C` for a single view. Same for manual `σ_view → 0 / ∞`. |
| BL3 | **Update form = precision form** (Theil) to `1e-10` when `Ω ≻ 0` (test-local inverses allowed). |
| BL4 | **Idzorek identity:** single view, unconstrained tilt ratio `= C_k` to `1e-10`; closed-form `ω_k` equals a test-local root-find of Idzorek's original procedure to `1e-8`; `C = ½` ⇒ He-Litterman `ω`. |
| BL5 | **`τ`-invariance of `μ_BL`** under He-Litterman and Idzorek `Ω` (`τ ∈ [1e-3, 1]`) to `1e-10`; with certain views `μ_BL` is `τ`-free. |
| BL6 | **Scale / frequency invariance:** `(Σ, Π, Q, Ω) → c·(…)`, `c ∈ [1e-3, 1e3]` (incl. `c = 252`) ⇒ `μ_BL, M, Σ_BL → c·(…)`; annual and daily computations agree after conversion (§6.4). |
| BL7 | `Π = δΣw_eq` and reverse optimization: unconstrained `argmax Πᵀw − (δ/2)wᵀΣw = w_eq` to `1e-10`; `target_sharpe` ⇒ `√252·w_eqᵀΠ / σ_eq(daily) = SR*` exactly. |
| BL8 | `M ⪰ 0`, `M ⪯ τΣ` (views never increase uncertainty), `Σ_BL` symmetric PSD; adding a view never increases any `diag M`. |
| BL9 | Per-view contributions sum to `μ_BL − Π` to `1e-12`; χ² equals `(Q − PΠ)ᵀA⁻¹(Q − PΠ)` and is `0` when `Q = PΠ` (views agree with equilibrium ⇒ `μ_BL = Π`). |
| BL10 | Inverse-vol prior with constant correlation ⇒ equal implied Sharpe ratios for every asset (to `1e-10`). |
| BL11 | Dependent certain views → `ConfigurationError`; dependent noisy views accepted and equivalent to one view with the combined precision (two identical views with `ω` ≡ one view with `ω/2`). |
| BL12 | Permutation invariance of `μ_BL`, `Σ_BL` (rows/cols of `Σ`, columns of `P`, `w_eq`). |

### 13.2 Views (`test_views.py`)

| ID | Property |
|---|---|
| VW1 | Pick rows: absolute sums to 1, relative sums to 0 with legs `±1`; `equilibrium` weighting proportional to `w_eq` inside the leg; invalid specs (ticker in both legs, unknown ticker, missing short leg) → `ValueError`. |
| VW2 | Eligibility: renormalize vs drop; empty leg ⇒ dropped with reason; never raises. |
| VW3 | Activity window: `effective_from`/`expires` inclusive boundaries. |
| VW4 | TOML loader round-trip; `schema_version` mismatch → `ValueError`; duplicate names → `ValueError`. |
| VW5 | Momentum signal equals a test-local transcription (12-1 window, top/bottom `n`, ties broken by canonical order); macro z-score uses only observations known at `t` (vintage fixture). |
| VW6 | Signal magnitude `q = κ·σ_ann(p)·s` with clipping at `|s| = 3`. |

### 13.3 Mean-variance (`test_mean_variance.py`)

| ID | Property |
|---|---|
| MV1 | **Closed forms (budget only):** utility `w* = Σ⁻¹(μ − η1)/γ`; Merton min-variance-target; tangency `Σ⁻¹μ/1ᵀΣ⁻¹μ`, each to `1e-8` (when the closed form is long-only). |
| MV2 | **No-view consistency:** `μ = Π`, `γ = δ`, `cov_source="prior"`, `w_eq ∈ 𝒲` ⇒ `w = w_eq` (`1e-8`) under `long_only` and `policy` (reference weights are in `𝒲_policy`); `"posterior"` ⇒ `(w_eq + τ w_GMV)/(1+τ)` when long-only-feasible (`1e-8`). |
| MV3 | **Extreme risk aversion:** `γ = 1e6` ⇒ Spec 06 GMV on `𝒲` (`1e-6`); `γ = 1e-4` ⇒ objective within `1e-6` of `max_{𝒲} μᵀw` (HiGHS LP). |
| MV4 | **Cash invariance:** `μ → μ + c1` leaves utility and excess-basis min-variance weights unchanged; max-Sharpe changes (as it must) — tested against the closed form with `r_f` shift. |
| MV5 | **Scale invariance:** `(μ, Σ) → (cμ, cΣ)` leaves utility (same `γ`), max-Sharpe and min-variance (target scaled) weights unchanged (`1e-8`); internal rescaling (§8) does not change minimizers. Max-Sharpe also invariant to `μ → cμ` alone (`c > 0`). |
| MV6 | **Strict constraint compliance:** every box, group and turnover limit within `1e-8` after finalization (Spec 06 G2), for all three objectives and random feasible `ConstraintSet`s; max-Sharpe homogenized turnover cap holds after `w = y/k`. |
| MV7 | **Optimality:** utility of `w*` ≥ utility of 200 random feasible `w` (hypothesis); max-Sharpe ratio ≥ ratio of every frontier point and of 200 random feasible `w`; frontier vol non-decreasing in target, Sharpe unimodal along it. |
| MV8 | Max-Sharpe ill-posed (all `μ^ex ≤ 0` on `𝒲`) → `OptimizationError`; target above max → `InfeasibleConstraintsError`; target below GMV return ⇒ GMV, target flagged non-binding. |
| MV9 | Turnover penalty `κ → ∞` ⇒ projection of `w̃` on `𝒲` (Spec 06 V5 analogue); `κ = 0` ⇒ unpenalized; max-Sharpe with `κ > 0` → `ValueError`. |
| MV10 | Spec 06 G1, G3 (permutation), G5 (constraint neutrality), G6 (tight box ⇒ EW) for `MeanVarianceSpec` × objectives (added to the `test_allocate.py` parametrization). |

### 13.4 Dirty data (CLAUDE.md rule 4)

D1 NaN panels through the API windows (Σ, momentum, macro z-score); D2 identical assets (BL contributions split equally; relative view between twins dropped as degenerate, E11); D3 near-collinear pair (MV weights finite, warning); D4 `T' < N'` singular Σ and `is_singular` (E9, E10); D5 short history (signals inactive, E12); D6 `N' = 1, 2` (E14; two-asset closed forms); D7 constant series (Spec 04 guard upstream); D8 SHY-like asset (MV(Π) SHY weight ≈ reference, not dominant — §9 asserted on a synthetic panel); D9 inf / NaN in views (E16); D10 infeasible constraints and infeasible targets (E8).

### 13.5 Point-in-time and integration (`tests/integration/test_bl_pipeline.py`)

| ID | Test |
|---|---|
| I1 | **Look-ahead guard** (Spec 00 §7 fixture): perturbing returns **and macro vintages** after `t` leaves `return_model(as_of=t)` (`Π`, signal views, `μ_BL`, `Σ_BL`), `allocation(as_of=t)` for MV × presets, and every row `≤ t` of the histories unchanged. A macro value released at `t` is not used at `t` (first usable `t+1`, Spec 00 §4.4). |
| I2 | Static view with `effective_from = t₀`: absent in every history row `< t₀`, present from `t₀`. |
| I3 | Late entrants: `w_eq` renormalized, views on HYG/EMB/DBC renormalized/dropped before eligibility, with the right reasons. |
| I4 | Backward compatibility: every Spec 06 test passes untouched; `optimization_inputs(mu="historical")` bitwise unchanged; `AllocationResult.expected is None` without a return model. |
| I5 | Mean-CVaR (Spec 06) with `min_return` from a BL `ReturnModel`: `inputs.mu = μ_BL + r_f` and the frontier's first point equals Min-CVaR. |

### 13.6 Reference cross-checks (`tests/reference/test_bl_mv_vs_references.py`, dev-only)

| Ours | Reference | Tolerance |
|---|---|---|
| `Π`, `μ_BL`, `Σ_BL` (He-Litterman Ω) | `skfolio.prior.BlackLitterman(views, tau, prior_estimator=EmpiricalPrior(mu_estimator=EquilibriumMu(risk_aversion=δ, weights=w_eq), covariance_estimator=<test-local FixedCovariance returning our Σ>))`; skfolio's posterior covariance is `Σ + M` and its `μ` adds `risk_free_rate` (set to 0) | `1e-10` |
| Idzorek `Ω` | same, `view_confidences=C` (skfolio implements the §6.5 closed form; at `C = 0` skfolio uses an epsilon, so the parity test uses `C ∈ [0.01, 0.99]`) | `1e-10` (`μ_BL`), `1e-8` (`Σ_BL`) |
| MV utility | `skfolio.optimization.MeanRisk(objective_function=MAXIMIZE_UTILITY, risk_measure=VARIANCE, risk_aversion=γ/2)` (skfolio's utility is `μᵀw − λ·wᵀΣw`, no ½) with our `μ`, `Σ` via a fixed prior | weights `5e-5` + objective dominance (Spec 06 R11) |
| Max-Sharpe | `MeanRisk(MAXIMIZE_RATIO, STANDARD_DEVIATION, risk_free_rate=0)` on excess `μ` | `5e-5` + ratio dominance |
| Min-variance target | `MeanRisk(MINIMIZE_RISK, VARIANCE, min_return=r)` | `5e-5` + objective dominance |
| All MV, budget-only | closed forms (MV1) | `1e-8` |
| Constraints | skfolio `min_weights`/`max_weights`/`groups`+`linear_constraints` (turnover compared as in Spec 06 R11) | objective `1e-6` |

Riskfolio-Lib stays out (Q11). Any disagreement beyond tolerance is a bug until explained in a revision.

## 14. Vectorization & look-ahead compliance

| Rule | How |
|---|---|
| No loops over dates | BL is `K × N'` linear algebra; momentum is a window sum of the log-return panel; macro z-score is a vectorized rolling statistic of the vintage-aligned panel as known at `t`. |
| Allowed loops | rebalance dates (API/script), views (≤ ~10, building rows), frontier points (≤ 20), confidence-sweep grid (report only, ≤ 21 points), models × presets (script). Each justified in a comment. |
| Point-in-time | `Σ`, `w_eq` (Σ-derived sources), signals and `r_f` are pure functions of data `≤ t`; macro by release date; static views gated by `effective_from`; guard tests I1–I2. |

## 15. Implementation plan and acceptance

Files: `optimizers/views.py`, `optimizers/black_litterman.py`, `optimizers/mean_variance.py`; additive changes to `optimizers/base.py` (Rev 2 R1–R3), `optimizers/engine.py` (dispatcher branch, `expected` report), `api/allocation.py` (R4, `return_model`), `core/constants.py`, `data/registry/__init__.py` (`REFERENCE_WEIGHTS`), `viz/black_litterman.py`, `scripts/run_black_litterman_phase3.py`, `config/views/illustrative.toml`. No new runtime dependency (`tomllib` is stdlib; cvxpy/scipy present).

Acceptance: (1) all §13 tests green, references within tolerance, Spec 02/04/05/06 suites untouched and green; (2) the script runs on the production DuckDB and writes the report; (3) `ROADMAP.md` Phase 3 item 2 ticked, a "Mean-variance / max-Sharpe" line added, Phase 3 closed; `CHANGELOG.md` updated.

## 16. Open questions (owner to decide)

| # | Question | Proposal |
|---|---|---|
| Q1 | Source of `w_eq`. | **`reference`** constant weights (§5.2 table, global-market-portfolio proxy, inside `policy`), with `equal`, `inverse_vol` and `erc` selectable and compared in the report. No AUM snapshot (look-ahead, not market cap). Owner to confirm the reference values. |
| Q2 | `δ`. | **Fixed 2.5**; `target_sharpe` (SR* = 0.35) as an option. No historically estimated `δ`. |
| Q3 | Default `Ω`. | **He-Litterman** for views without explicit uncertainty; Idzorek confidences for the illustrative views (25 %); manual `σ_view` available. `C = 0` removes the view exactly. |
| Q4 | `τ`. | **0.05** (He-Litterman, skfolio parity); `"1/T"` selectable. With HL/Idzorek `Ω` it only moves `Σ_BL`. |
| Q5 | Covariance fed to MV: `Σ` or `Σ_BL`. | **`Σ_BL` (posterior predictive, theoretically correct, skfolio parity)**, accepting that no-view MV is `(w_eq + τ w_GMV)/(1+τ)` rather than `w_eq` (≈ 4.8 % towards GMV ≈ SHY). Alternative: `Σ` by default (exact `w_eq` recovery, Idzorek practice). Both tested and shown in the report. |
| Q6 | Where static views live. | `config/views/*.toml`, git-versioned, `schema_version = 1`, mandatory `effective_from`. Illustrative file dated at the report's `as_of`; never backdated. |
| Q7 | Views touching ineligible assets. | **`renormalize`** legs over eligible members; drop when a leg empties; never raise. |
| Q8 | Basis of `target_return` for min-variance. | **Excess** of `r_f` (stable across 0 % and 5 % T-bill eras); `total` selectable for consistency with Spec 06 Mean-CVaR `min_return` (which stays total). |
| Q9 | Illustrative signal views. | `momentum_xs` (12-1, top-3 vs bottom-3 risky), `credit_carry` (BAA10Y z-score: LQD+HYG vs IEF), `term_carry` (T10Y2Y z-score: TLT vs SHY), `q = κ·σ·s` with `κ = 0.10`, Idzorek 25 %. Plus one static absolute view at `as_of` (GLD +2 % ex., 25 %). Labelled illustrative; they are not research claims and are not evaluated for performance (Phase 5). |
| Q10 | Optimizers in the history. | MV utility only (`γ = δ`) for `equilibrium`, `black_litterman` (signal views) and `historical`, × `long_only`/`policy`. Max-Sharpe and min-variance only at `as_of` (max-Sharpe on historical means is a known corner generator; it adds nothing a frontier does not show). |
| Q11 | Riskfolio-Lib (Spec 06 Q12 deferred it here). | **No.** skfolio covers the BL posterior (both Ω forms) and all three MV objectives; closed forms cover the rest. |
| Q12 | Extensions (full `Ω`, entropy pooling, factor views, BL on regime-conditional `Σ`). | Out of scope; regime-conditional prior is a Phase 4 candidate. |
| Q13 | Turnover penalty in MV. | Keep `turnover_penalty` for utility and min-variance (objective units, default 0); cap via `policy` as in Spec 06. Not for max-Sharpe. |

## 17. Decisions log

All open questions of §16 resolved by the project owner on 2026-12-08, **each proposal accepted as written**:

| # | Decision |
|---|---|
| Q1 | `w_eq` source `reference` (§5.2 table) by default; `equal`, `inverse_vol`, `erc` selectable and compared in the report. No AUM snapshot. |
| Q2 | `δ = 2.5` fixed; `target_sharpe` (SR* = 0.35) optional; no historically estimated `δ`. |
| Q3 | He-Litterman `Ω` by default; Idzorek confidences (25 %) for the illustrative views; manual `σ_view` available; `C = 0` removes the view exactly. |
| Q4 | `τ = 0.05`; `"1/T"` selectable. |
| Q5 | MV uses **`Σ_BL` by default** (`cov_source="posterior"`); `cov_source="prior"` stays an explicit option. |
| Q6 | Static views in `config/views/*.toml`, `schema_version = 1`, mandatory `effective_from`, never backdated. |
| Q7 | `on_ineligible="renormalize"` by default. |
| Q8 | `target_basis="excess"` by default; `"total"` selectable; Spec 06 Mean-CVaR `min_return` stays total. |
| Q9 | Illustrative views: `momentum_xs`, `credit_carry`, `term_carry` (`κ = 0.10`, Idzorek 25 %) + static GLD +2 % at `as_of`. |
| Q10 | History: MV utility (`γ = δ`) for `equilibrium`, `black_litterman` (signal views), `historical` × `long_only` / `policy`; max-Sharpe and min-variance at `as_of` only. |
| Q11 | No Riskfolio-Lib. |
| Q12 | Extensions out of scope. |
| Q13 | `turnover_penalty` for utility and min-variance only. |

Also approved: Spec 06 Rev 2 (§4.5, R1–R5).


## 18. Revision 1 — APPROVED (2026-12-08)

Deviations found while implementing and running the Phase 3 report. R1–R8 describe what the code already does; R9 was a change, approved and implemented (test BL9b); R10 is a reporting note. All approved by the project owner on 2026-12-08.

| # | Section | Change | Rationale |
|---|---|---|---|
| R1 | §6, §11 labels | Spec and return-model labels are ASCII (`bl[reference,delta=2.5,tau=0.05,he_litterman,K=3]`, `mean_variance[utility,gamma=delta,Sigma_BL]`). The report uses Greek letters only in display strings. | Windows consoles (cp1252) raise `UnicodeEncodeError` on Greek labels in logs and CSVs. |
| R2 | §7 numerics | `polish_qp`: after CLARABEL, the utility and target-return min-variance QPs are refined on the active set (KKT solve, `ACTIVE_TOL = 1e-8`). The polish is accepted only if it is feasible to `1e-12` and its objective is no worse. It is skipped when a turnover cap or turnover penalty is present. | MV2 (BL recovers `w_eq` under `policy`) missed the target by 2e-5: `w_eq` sits exactly on the SPY 0.25 bound with a zero multiplier, a degenerate case for interior-point methods. |
| R3 | §11 modules | `BLPosterior` and `ReturnModel` live in the leaf module `quant_os.optimizers.return_model`, re-exported from `quant_os.optimizers`. | Avoids an import cycle between `base` (`OptimizationInputs.returns`) and `black_litterman`. |
| R4 | §4.5 / Spec 06 Rev 2 R4 | `optimization_inputs(..., mu, returns_required=True)`; `_Spec.needs_returns`. `allocation_histories(..., return_model=...)` builds the model at each date and skips specs that need returns until a model exists. | Makes the "model required" check explicit without breaking Spec 06 callers. |
| R5 | §11 api | Public helper `risk_free_at(t, settings, sessions)`: mean DTB3 over the last 30 sessions, in daily units. | Used by every return model and the report. A single definition prevents drift. |
| R6 | §8 results | MV `AllocationResult.extras` also carry `bl_chi2`, `bl_chi2_pvalue`, `bl_views`, `bl_dropped` when the return model is BL. | Lets the χ² history come from `AllocationHistory` with no recomputation. |
| R7 | §5.4–§5.5 views | Adds the helpers `parse_views(text)`, `load_view_file(path)` and `default_signal_views(confidence=0.25)`, plus an extra inactive reason, `"signal_data_unavailable"` (macro or price file missing, or the PIT loader raises `InsufficientDataError`). | Report and tests share one definition of the illustrative views. A missing FRED file must deactivate the view, not abort the history. |
| R8 | §12 report | `bl_history_figure` is split into `view_consistency_figure` and `stability_figure`, which reuse Spec 06's `weights_history_figure`, `turnover_figure` and `concentration_figure`. Also added: `confidence_sweep_figure`, `prior_comparison_figure`, `mv_frontier_figure`. `bl_history.csv` uses the Spec 06 `AllocationHistory.frame()` schema (weights, risk contributions, turnover). The per-date χ² is shown in the figure, not written to the CSV. | Reuse over duplication; one long schema for all histories. |
| R9 | §5.7 χ² | Compute `χ²_views` on **annualized** quantities: `χ²_ann = 252 · χ²_daily`. The p-value then comes from `χ²_K(χ²_ann)`. | The statistic is homogeneous of degree 1 in the return horizon (`(Q−PΠ)²` scales h², `A` scales h), so the daily value is 252× too small, unlike the posterior, which is horizon-invariant. The literature applies the test to annual inputs. Effect at `as_of`: χ² goes from 0.0008 to 0.20 (p stays ≈ 0.995). Historical minimum: p ≈ 0.55. The conclusion is unchanged. |
| R10 | §12 report note | `HistoricalMeanSpec` (756 sessions on all 14 assets) first produces weights on 2010-10-29. Equilibrium and BL histories start 2006-01-31. The stability table states each model's first date. | Honest comparison; the turnover gap is large enough that the sample difference does not change the conclusion. |

## 19. Revision 2 — regime-conditional prior and `regime_tilt` (APPROVED 2026-12-09, with Spec 08)

Additive (Spec 08 §8.1, §8.3); every existing result unchanged.

| # | Section | Change |
|---|---|---|
| R11 | §4.3, §6.2 | `SignalViewSpec.signal` gains `"regime_tilt"`: absolute views on the four asset groups, `q = p μ_mix^ex`, `ω = 252·Σ_k q_k² pΣ_kpᵀ/(n_eff,k + κ_0)`. |
| R12 | §5.1 | With `inputs.cov = Σ_mix` the equilibrium prior is `Π = δΣ_mix w_eq` (closes Q12, regime-conditional prior); no change to `black_litterman`. |
