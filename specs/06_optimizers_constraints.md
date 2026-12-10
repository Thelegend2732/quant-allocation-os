# Spec 06 — Risk-Based Optimizers, Mean-CVaR & Common Constraint Engine

| Field | Value |
|---|---|
| Status | **APPROVED — 2026-12-08** (decisions in §17) · together with Spec 00 Rev 2 · Rev 1 (§18) **APPROVED — 2026-12-08** · Rev 2 (§19) **APPROVED — 2026-12-08** · Rev 3 (§20) **APPROVED — 2026-12-09** |
| Packages | `quant_os.optimizers` (common contract, constraint engine, baselines, risk budgeting, HERC, NCO, CVaR, HRP adapter), `quant_os.viz.optimizers` (comparison figures), `quant_os.api.allocation` (single date + history), `scripts/` (Phase 3 optimizer report) |
| Depends on | Spec 00 (conventions), Spec 01/03 (`load_returns`, asset registry with `asset_class`), Spec 02 (`estimation_window`, `Covariance`, `hrp_weights`, `HRPResult`/`HRPHistory`, Rev 2 `clustering_corr`), Spec 04 (`estimate_covariance`, `CovarianceSpec`, `is_singular`, `turnover`), Spec 05 (`historical_var_es`, `component_es`, `fit_copula`/`simulate_returns`) |
| Delivery | **Phase 3**, roadmap items 1 (NCO), 3 (Mean-CVaR), 4 (Risk Parity / ERC) and 5 (common constraint layer). Item 2 (Black-Litterman) → **Spec 07** (Q1). Also delivers HERC (deferred here by Spec 02 Q3) and ES risk budgeting (announced by Spec 05 §8.5). |
| References | Maillard, Roncalli & Teiletche (2010) *The properties of equally weighted risk contribution portfolios*, JPM 36(4); Roncalli (2013) *Introduction to Risk Parity and Budgeting*; Spinu (2013) *An algorithm for computing risk parity weights*, SSRN 2297383; Griveau-Billion, Richard & Roncalli (2013) *A fast algorithm for computing high-dimensional risk parity portfolios*; Richard & Roncalli (2019) *Constrained risk budgeting portfolios*; Mausser & Romanko (2018) *Long-only equal risk contribution portfolios for CVaR under discrete distributions*, Quant. Finance 18; Raffinot (2017) *Hierarchical clustering-based asset allocation*, JPM 44(2); Raffinot (2018) *The Hierarchical Equal Risk Contribution portfolio*, SSRN 3237540; Yue, Wang & Wei (2009) *Application of two-order difference to gap statistic*; López de Prado (2019) *A robust estimator of the efficient frontier*, SSRN 3469961 (NCO); López de Prado (2020) MLAM ch. 7; Rockafellar & Uryasev (2000) *Optimization of conditional value-at-risk*, J. Risk 2; Rockafellar & Uryasev (2002) *Conditional value-at-risk for general loss distributions*, JBF 26; Meucci (2009) *Managing diversification*, Risk 22 |

---

## 1. Purpose and scope

Phase 2 delivered better risk inputs — robust covariances (Spec 04), a detoned correlation for clustering (Spec 02 Rev 2), tail dependence and ES with Euler contributions (Spec 05) — but the only allocator is HRP. This spec delivers:

1. a **common contract** so every allocator (HRP included) takes the same inputs and returns the same container, history and diagnostics;
2. a **constraint engine** shared by every allocator: long-only, box bounds per asset, group limits by asset class, turnover cap, plus a feasibility checker and a projection fallback for allocators that cannot embed constraints;
3. the **risk-based allocators** that need no expected returns: Equal Risk Contribution / Risk Budgeting (variance and ES), HERC, NCO, Minimum-CVaR, plus baselines (equal weight, inverse volatility, GMV);
4. **Mean-CVaR** with an explicit, caller-supplied `μ` (the return input arrives properly with Black-Litterman in Spec 07);
5. a Plotly **diagnostic report** comparing weights, variance and ES contributions, concentration and turnover across allocators on the 14 ETFs.

**Non-goals:** expected-return models and Black-Litterman (Spec 07); mean-variance max-Sharpe (needs `μ`, Spec 07); transaction-cost models, P&L, Sharpe, walk-forward/CPCV (Phase 5 — this spec reports turnover, never performance); regime-conditional inputs (Phase 4); volatility targeting / leverage (Q6); ONC k-means clustering (Q8); tail-dependence-based trees (Q9).

## 2. Notation

| Symbol | Meaning |
|---|---|
| `N`, `N'` | requested universe size; eligible assets at the decision date (intersection rule §4.3) |
| `Σ` | `N' × N'` daily covariance of simple returns (`Covariance.matrix`, Spec 02/04), unbiased scale |
| `σ_i = √Σ_ii` | daily volatility |
| `R` | `M × N'` scenario matrix of **simple** daily returns (historical window or copula simulation, §4.2) |
| `w` | weights, fractions of NAV, `1ᵀw = 1` |
| `w̃` | **pre-trade** weights at the decision date: previous decision drifted by realized returns (§5.5) |
| `RC_i(w) = w_i (Σw)_i / √(wᵀΣw)` | Euler contribution to volatility; `Σ_i RC_i = σ(w)` |
| `%RC_i = w_i (Σw)_i / wᵀΣw` | percentage variance contribution (the `risk_contributions` field of `HRPResult`) |
| `CES_i(w)` | Euler contribution to `ES_α` (Spec 05 §8.5); `Σ_i CES_i = ES_α(w)` |
| `b` | risk budgets, `b_i > 0`, `1ᵀb = 1`; ERC is `b = 1/N'` |
| `Ω` | feasible set defined by a `ConstraintSet` (§5) |
| `α` | CVaR/ES confidence level, default `DEFAULT_CVAR_ALPHA = 0.95` |
| `μ` | daily expected simple returns (only Mean-CVaR, §7.6) |

## 3. Pipeline

```
load_returns(kind="simple", as_of=t)                                 Spec 01
   ├─ estimation_window(L = 252)  ─▶ estimate_covariance(·, estimator)        → Σ        (Spec 02/04)
   │                               └▶ estimate_covariance(·, cluster_estimator) → clustering_corr (optional, Spec 02 Rev 2)
   └─ estimation_window(L = 756)  ─▶ scenarios R (historical)                  (Spec 05 window length)
                                   └▶ [optional] fit_copula + fit_margins → simulate_returns → exp(·)−1  (Spec 05)
                           │
                           ▼
          OptimizationInputs (Σ, clustering_corr, R, μ, asset_classes, w̃, eligibility)   §4
                           │
          ConstraintSet ──▶ check_feasibility ──▶ InfeasibleConstraintsError | ok          §5
                           │
                           ▼
          allocate(inputs, spec: OptimizerSpec, constraints) ──▶ native solve | heuristic + projection
                           │
                           ▼
          finalize_weights (Spec 00 §5 clean-up + strict re-check)                      §5.7
                           │
                           ▼
          AllocationResult  (weights, %RC, CES, ex-ante risk, constraint report, solver report)   §4.4
```

Every optimizer is a **pure function of `OptimizationInputs`**; only `quant_os.api.allocation` loads data, the registry and previous weights.

## 4. Common contract (`quant_os.optimizers.base`)

### 4.1 `OptimizationInputs` (frozen pydantic, arrays read-only, `float64`)

| Field | Type | Notes |
|---|---|---|
| `as_of` | `date` | decision date `t` |
| `universe` | `tuple[str, ...]` | full requested universe, caller order |
| `cov` | `Covariance` | Spec 02/04; `assets` = eligible set of the covariance window |
| `clustering_corr` | `(N'_c, N'_c) \| None` | indexed like `cov.assets`; used only to build trees (HRP, HERC, NCO) |
| `scenarios` | `ScenarioSet \| None` | `values (M × N'_s)` simple returns, `assets`, `kind: "historical" \| "copula"`, `n_obs`, `seed` |
| `mu` | `(N'_c,) \| None` | daily simple expected returns; required only by Mean-CVaR with a return floor |
| `asset_classes` | `Mapping[str, str]` | asset → `asset_class` (registry, Spec 01); needed for group constraints |
| `w_prev` | `(N,) \| None` | **pre-trade** weights on the full universe (§5.5); `None` = first allocation |
| `excluded` | `dict[str, str]` | asset → reason, merged from every window |

### 4.2 Two windows, one eligible set

| Input | Window | Why |
|---|---|---|
| `Σ`, `clustering_corr` | 252 sessions, simple (Spec 02 default) | unchanged from HRP: comparable allocations, bitwise HRP backward compatibility |
| historical scenarios `R` | **756 sessions**, simple (`estimation_window(kind="simple", length=DEFAULT_SCENARIO_WINDOW)`) | at `α = 0.95` a 252-row window leaves 12.6 tail rows — the same objection Spec 05 Q2 raised for tail estimators; 756 rows leave 37.8 |
| copula scenarios | 756-session log window → `simulate_returns` → `exp(r) − 1` per asset (Spec 05 §3) | optional, single-date use in the report (Q4) |

### 4.3 Eligibility rule across windows

- **Σ-only allocators** (EW, IV, GMV, ERC-variance, HRP, HERC-variance, NCO): eligible set = `cov.assets` (Spec 02 §3.1). Identical to HRP today.
- **Scenario allocators** (Min/Mean-CVaR, ES risk budgeting, HERC-ES): eligible set = `cov.assets ∩ scenarios.assets`. Assets eligible in the 252 window but not in the 756 window get weight 0 with reason `"scenario_window_coverage"`. With the production data this affects **DBC until ≈ 2009-01, HYG until ≈ 2010-03, EMB until ≈ 2010-11** (Spec 05 E9). Documented, not hidden: the report plots `N'_t` per allocator.
- **Ex-post diagnostics** (CES of a Σ-only allocator) follow Spec 05 Rev 1 R8: weights on assets missing from the scenario window are dropped, the rest renormalized, `weight_dropped` recorded.

### 4.4 `AllocationResult` (frozen pydantic)

Homogeneous with `HRPResult` — same names for the shared fields, so figures and the dashboard can consume either.

| Field | Type | Notes |
|---|---|---|
| `as_of` | `date` | |
| `method` | `str` | `OptimizerSpec.label()`, e.g. `"risk_budgeting[variance,erc]"` |
| `assets` | `tuple[str, ...]` | full universe, caller order |
| `weights` | `(N,)` | ineligible assets exactly 0 |
| `eligible` | `tuple[str, ...]` | |
| `excluded` | `dict[str, str]` | |
| `covariance` | `(N', N')` | the `Σ` used (daily) — as in `HRPResult` |
| `risk_contributions` | `(N,)` | `%RC` (variance), sums to 1 — as in `HRPResult` |
| `es_contributions` | `(N,) \| None` | `CES_i / ES_α` on the input scenarios (historical by default); `None` without scenarios |
| `ex_ante` | `ExAnteRisk` | `vol_daily`, `vol_ann = √252·vol_daily`, `es_95`, `es_99` (historical, Spec 05 §8.2), `effective_n = 1/Σw²`, `effective_bets = exp(−Σ p_i ln p_i)` with `p = %RC` clipped at 0 and renormalized (Meucci 2009 entropy form on Euler contributions), `max_weight` |
| `turnover` | `float \| None` | `½ Σ |w − w̃|` over the full universe; `None` when `w_prev is None` |
| `constraints` | `ConstraintReport` | per constraint: value, bound, slack, `binding: bool` (slack ≤ `BINDING_TOL = 1e-7`); `projection_distance` (0 if native); `turnover_cap_relaxed: bool` |
| `solver` | `SolverReport \| None` | `solver`, `status`, `objective`, `iterations`, `solve_time_s`, tolerances (Spec 00 §5) |
| `params` | `dict` | estimator labels, windows, `α`, budgets, preset name |
| `extras` | `dict` | method-specific read-only payload: `linkage`, `order`, `cluster_labels`, `n_clusters`, `inner_weights (N'×K)`, `rb_deviation`, `cvar_var` (ζ*) … |

`AllocationHistory`: `dates (K,)`, `assets (N,)`, `weights (K, N)`, `results: tuple[AllocationResult, ...]`, `turnover (K,)` (NaN at k = 0), plus `frame()` (long polars DataFrame for CSV). Field names match `HRPHistory`.

**HRP compatibility:** `HRPResult`/`HRPHistory` and `hrp_weights` are **unchanged** (bitwise, Spec 04 I3). A pure adapter `as_allocation(hrp: HRPResult, inputs) -> AllocationResult` fills the new fields; `allocate(inputs, HRPSpec())` calls `hrp_weights` and the adapter.

### 4.5 `OptimizerSpec` (frozen pydantic discriminated union on `kind`)

```python
class EqualWeightSpec:   kind: Literal["equal_weight"]
class InverseVolSpec:    kind: Literal["inverse_vol"]
class GMVSpec:           kind: Literal["gmv"]
class HRPSpec:           kind: Literal["hrp"];  linkage_method="single"; linkage_input="distance_of_distances"
class HERCSpec:          kind: Literal["herc"]; risk_measure: Literal["variance","es"]="variance"
                         linkage_method="ward"; linkage_input="distance_of_distances"; n_clusters: int | None = None
class RiskBudgetSpec:    kind: Literal["risk_budgeting"]; risk_measure: Literal["variance","es"]="variance"
                         budgets: Mapping[str, float] | None = None          # None ⇒ ERC; renormalized over eligible
class NCOSpec:           kind: Literal["nco"]; inner: Literal["gmv","erc"]="gmv"; outer: Literal["gmv","erc"]="gmv"
                         linkage_method="ward"; linkage_input="distance_of_distances"; n_clusters: int | None = None
class CVaRSpec:          kind: Literal["cvar"]; alpha: float = DEFAULT_CVAR_ALPHA
                         min_return: float | None = None                    # annualized arithmetic; needs μ
                         turnover_penalty: float = 0.0                      # κ ≥ 0, per unit of ½‖Δw‖₁
```

Each optimizer advertises which constraint types it embeds natively (§5.6); everything else goes through projection.

## 5. Constraint engine (`quant_os.optimizers.constraints`)

### 5.1 `ConstraintSet` (frozen pydantic)

| Field | Default | Meaning |
|---|---|---|
| `long_only` | `True` | `w ≥ 0`. `False` is accepted by the engine but **no allocator in this spec supports shorting**; `allocate` raises `ConfigurationError` (Q7). |
| `budget` | `1.0` | `1ᵀw = 1` (fully invested; always on) |
| `default_bounds` | `(0.0, 1.0)` | `[l, u]` for every asset not listed below |
| `bounds` | `{}` | asset → `(l_i, u_i)`, `0 ≤ l_i ≤ u_i ≤ 1` |
| `groups` | `{}` | group name → `GroupLimit(members: GroupMembership, lower=0.0, upper=1.0)` |
| `max_turnover` | `None` | `τ`: `½ Σ_{i∈E} |w_i − w̃_i| ≤ τ + ½ s` (§5.5) |
| `name` | `"long_only"` | preset label carried into `params` |

`GroupMembership` is one of: `{"by": "asset_class", "value": "rates_short"}`, `{"by": "asset_group", "value": "equity"}`, or an explicit tuple of tickers.

### 5.2 Asset groups

The registry's `asset_class` is too fine for policy limits — 14 classes for 14 ETFs, so a class limit *is* a per-asset limit. New constant `ASSET_GROUPS` (in `quant_os.data.registry`, no schema change; Q3):

| `asset_group` | `asset_class` members | ETFs |
|---|---|---|
| `equity` | `equity_us`, `equity_us_small`, `equity_dm_ex_us`, `equity_em` | SPY, IWM, EFA, EEM |
| `govt` | `rates_short`, `rates_intermediate`, `rates_long`, `inflation_linked` | SHY, IEF, TLT, TIP |
| `credit` | `credit_ig`, `credit_hy`, `credit_em` | LQD, HYG, EMB |
| `real_assets` | `real_estate`, `commodity_gold`, `commodity_broad` | VNQ, GLD, DBC |

A registry test asserts every `ASSET_CLASSES` member maps to exactly one group.

### 5.3 Canonical linear form

Over the eligible set `E` (size `N'`), `Ω = { w ∈ ℝ^{N'} : 1ᵀw = 1, l ≤ w ≤ u, L_g ≤ 1_gᵀw ≤ U_g ∀g, turnover }`.

- Bounds of ineligible assets are dropped. A group's limits apply to its **eligible members**; a group with **no** eligible member is dropped and recorded in `ConstraintReport.dropped` (late entrants are routine, not an error). A group with eligible members keeps its limits as stated (Q3).
- Turnover is represented with auxiliary `t ≥ |w − w̃_E|` (two linear inequalities per asset), so `Ω` is a polyhedron and every allocator's problem stays LP / QP / SOCP / exponential-cone.

### 5.4 Feasibility checker — `check_feasibility(constraints, eligible, asset_classes, w_prev) -> FeasibilityReport`

Analytic necessary conditions first (each failure names the offending constraint):

```
Σ_i l_i ≤ 1 ≤ Σ_i u_i                                    (budget vs box)
Σ_{i∈g} l_i ≤ U_g   and   Σ_{i∈g} u_i ≥ L_g              (group vs box)
L_g ≤ U_g
```

then an exact **phase-1 LP** (`min 0 s.t. w ∈ Ω`, cvxpy) because overlapping groups make the analytic test incomplete. Infeasible → `InfeasibleConstraintsError(diagnosis=...)` listing the analytic violations if any, else `"group/box/turnover combination infeasible (phase-1 LP)"`. Never a silent fallback.

### 5.5 Turnover reference, forced trades and drift

- `w̃` is the **pre-trade** portfolio at `t`: the previous decision `w_{k−1}` executed at the close of `t_{k−1}+1` (Spec 00 §4.4) and drifted by realized simple returns up to the close of `t`:
  `w̃_i = w_{k−1,i}(1 + G_i) / Σ_j w_{k−1,j}(1 + G_j)`, `G_i` = cumulative simple return of asset `i` over `(t_{k−1}+1, t]`. Uses only data `≤ t` (no look-ahead). Computed in `api` (it needs returns), passed as `w_prev` (Q5).
- **Forced trades are exempt from the cap.** If assets held in `w̃` are no longer eligible, their weight `s = Σ_{i∉E} w̃_i` must be sold; the cap is `Σ_{i∈E} |w_i − w̃_i| ≤ 2τ + s`. Reported turnover always includes forced trades.
- **Cap relaxation:** drift can push `w̃` outside the box/group limits, and restoring them can need more than `τ`. The checker computes `τ_min = min { ½Σ_E|w − w̃| : w ∈ Ω without turnover }` (LP). If `τ_min > τ`, the cap for that date becomes `τ_min`, `turnover_cap_relaxed = True` and a `NumericalWarning` is emitted (Q5). All other infeasibilities raise.
- First allocation (`w_prev is None`): no turnover constraint.

### 5.6 Enforcement: native vs projection

| Allocator | Native constraints | Rest |
|---|---|---|
| GMV, Min/Mean-CVaR | all (`Ω` is linear; convex objective) | — |
| Risk budgeting (variance, ES) | all, via homogenization (§7.2) | — |
| EW, IV, HRP, HERC, NCO | long-only, budget | **projection** |

**Projection** (heuristic allocators): given unconstrained `w⁰ > 0` on `E`,

```
w = argmin_{w ∈ Ω} ‖ (w − w⁰) ⊘ w⁰ ‖₂          (relative deviation; skfolio parity for HERC)
```

SOCP; keeps the heuristic's proportions as far as possible and never resurrects a zero weight unless a lower bound demands it. If `w⁰ ∈ Ω` the projection returns `w⁰` **exactly** (short-circuit before calling the solver, so unconstrained results stay bitwise identical). `projection_distance = ‖w − w⁰‖₁` is reported. If any `w⁰_i = 0` on `E` (possible only after Spec 00 zeroing), those entries use absolute deviation.

Constraining *inside* the HRP bisection (Pfitzinger & Katzke 2019) is not adopted: it does not extend to groups or turnover, and projection gives one mechanism for all heuristics (Q2).

### 5.7 Finalization — `finalize_weights(w, constraints) -> w`

Codified as **Spec 00 Rev 2 (§10)**. The original Spec 00 §5 clean-up can break a binding bound (renormalizing after zeroing `|w_i| < 1e-6` scales a weight sitting at `u_i` above it). Rule, applied once at the output stage:

1. scatter to the full universe (ineligible = 0);
2. set `|w_i| < WEIGHT_ZERO_THRESHOLD` to 0 **unless** `l_i > 0`;
3. clip to `[l_i, u_i]`, then redistribute the residual `1 − Σw` **proportionally among assets with slack** in the direction needed (closed form, no solver);
4. verify every constraint within `CONSTRAINT_TOL = 1e-8` (budget, bounds, groups, turnover) and `w ≥ 0`; failure → `OptimizationError` (no silent repair).

Residuals at step 3 are `O(1e-6)` at most, so group and turnover constraints move by `< 1e-8` (asserted).

## 6. SHY dominance (cash-like asset)

**Evidence (Phase 2, `reports/risk_estimators_history.csv`, 251 month-ends):** HRP puts a **median 85% in SHY** (range 58–99%) with the sample covariance, and essentially the same with LW-CC, OAS, EWMA, denoised and detoned-tree variants; only identity-target LW (which pulls every variance toward the mean) lowers it to 60%. Cause: SHY's volatility (~1.5–2% annualized) is an order of magnitude below every other asset's, and inverse-variance logic scales as `σ⁻²`. Spec 05 adds an aggravating factor: SHY has **8.5% exact-zero daily returns** (stale prices), which biases its variance and ES further down.

This is structural, not an estimator bug, and every minimum-risk allocator inherits it:

| Allocator | Expected SHY behaviour | Why |
|---|---|---|
| HRP, HERC-variance, IV | dominant (∝ `σ⁻²` or `σ⁻¹`) | inverse-risk splits |
| GMV, Min-CVaR | dominant (corner near 100% SHY) | minimum risk |
| ERC | largest weight but bounded: unconstrained ERC gives each asset `1/N'` of the **risk**, so SHY's weight ≈ `σ⁻¹`-share (≈ 35–45% expected, to be measured) | budgets, not risk minimization |
| EW, NCO-ERC | moderate | — |

The spec handles it with **three tools, all already in the engine**, and measures them in the report rather than picking a fudge:

1. **Box cap** on the cash-like asset (`bounds = {"SHY": (0, u)}`) or on the `rates_short` class.
2. **Group limits** on `govt` (SHY+IEF+TLT+TIP), which stops the optimizer substituting IEF for SHY once SHY is capped.
3. **Risk budgets** (`RiskBudgetSpec(budgets=...)`): give SHY an explicit, small share of risk — the only option that states the intent ("SHY is a liquidity sleeve, not a risk bearer") in risk terms.

Proposed presets (Q6):

| Preset | Content |
|---|---|
| `long_only` | long-only, fully invested, `[0, 1]` — the literature definitions; reproduces HRP bitwise |
| `policy` | box `[0, 0.25]` all assets; `rates_short ≤ 0.10`; groups `equity ≤ 0.60`, `govt ≤ 0.60`, `credit ≤ 0.35`, `real_assets ≤ 0.25`; `max_turnover = 0.20` per monthly rebalance |

Feasibility of `policy` in the worst case (2006, 11 eligible assets, no HYG/EMB/DBC): box sum 2.75 ≥ 1; group upper sums ≥ 1; checked by a test on the production eligibility path.

A cash-sleeve + volatility-target overlay (optimize the risky assets, then mix with SHY to hit a target vol) is the cleaner institutional answer but introduces leverage/vol-target policy that belongs with regimes and backtests — deferred (Q6).

## 7. Allocators

All solve on the **canonically sorted** eligible set (by `asset_id`, Spec 02 E8) and scatter back, so outputs are exactly invariant to the caller's column order, including degenerate/tied LPs.

### 7.1 Baselines (`quant_os.optimizers.baselines`)

```
EW:   w_i = 1/N'
IV:   w_i = σ_i⁻¹ / Σ_j σ_j⁻¹                     (inverse volatility; "naive risk parity")
GMV:  w = argmin_{w ∈ Ω} wᵀΣw                      (QP, cvxpy, objective via psd_wrap(Σ))
```

Unconstrained GMV has the closed form `Σ⁻¹1 / 1ᵀΣ⁻¹1` (Spec 04 `gmv_weights`, `scipy.linalg.solve`), used as a test oracle. GMV is the "what minimum variance would do" benchmark; with `long_only` it is expected to sit near 100% SHY (§6).

### 7.2 Risk budgeting / ERC (`quant_os.optimizers.risk_budgeting`)

Target: `RC_i(w) / ρ(w) = b_i` for a positively homogeneous convex risk measure `ρ` — volatility `σ(w) = √(wᵀΣw)` or `ES_α(w)`.

**(a) Unconstrained (long-only, budget only), variance — exact Newton solver (Spinu 2013):**

```
y* = argmin_{y > 0}  f(y) = ½ yᵀΣy − Σ_i b_i ln y_i
∇f = Σy − b ⊘ y ,     ∇²f = Σ + diag(b ⊘ y²)  ≻ 0      (strictly convex ⇒ unique)
FOC:  y_i (Σy)_i = b_i   ⇒   %RC_i(w) = b_i  for  w = y*/1ᵀy*
```

Damped Newton with backtracking line search from `y₀ = √b ⊘ σ` (the exact solution for diagonal `Σ`; positive); stop when `max_i |%RC_i − b_i| ≤ RB_TOL = 1e-12` or `RB_MAX_ITER = 100` (solver iterations, not dates) → else `OptimizationError`. Pure numpy/scipy (`scipy.linalg.solve` for the Newton step; never `inv`). Unique solution even when `Σ` is PSD-singular, because the log-barrier is strictly convex on `y > 0`.

**(b) Constrained (any `Ω`) and ES — homogenized convex program (Richard & Roncalli 2019; skfolio `RiskBudgeting` formulation):**

```
minimize_{y ≥ 0, k ≥ 0}   ρ(y)
subject to                Σ_i b_i ln y_i ≥ 0            (exponential cone)
                          1ᵀy = k
                          k·l ≤ y ≤ k·u ,   k·L_g ≤ 1_gᵀy ≤ k·U_g
                          Σ_{i∈E} |y_i − k w̃_i| ≤ k(2τ + s)        (turnover, homogenized)
w = y / k
```

Every linear constraint on `w = y/k` becomes linear in `(y, k)` by multiplying by `k > 0`; `ρ` is positively homogeneous of degree 1, so the program is convex. `ρ(y) = ‖Σ^{½} y‖₂` (SOC, via Cholesky of `Σ` or `psd_wrap`) for variance; for ES the Rockafellar–Uryasev representation of §7.6 on the scenario matrix. Solver: CLARABEL (cvxpy). When no constraint beyond long-only/budget binds, KKT gives `RC_i ∝ b_i` and the solution equals (a); when constraints bind, exact budget equality is **impossible by construction** — the result is the risk-budgeting portfolio closest in the homogenized sense, and `extras["rb_deviation"] = max_i |RC_i/ρ − b_i|` is reported.

Dispatch: variance + no active constraint beyond long-only/budget → (a) (exact, fast); otherwise (b). The two must agree to `1e-7` where both apply (test RB4).

**ES risk budgeting caveat:** on `M` discrete scenarios `ES_α` is piecewise linear; contributions `CES_i` are well defined (Spec 05 §8.5) but equal-contribution holds only up to the scenario granularity (Mausser & Romanko 2018). Tests use a documented tolerance (§13.3); the report shows the achieved CES dispersion.

**Budgets:** `budgets=None` ⇒ ERC (`b = 1/N'`); a mapping is restricted to eligible assets and renormalized; missing eligible assets → `ValueError`; non-positive budgets → `ValueError` (a zero budget forces `w_i → 0`, which the log-barrier cannot represent).

### 7.3 HRP (adapter)

`allocate(inputs, HRPSpec(...))` → `hrp_weights(cov, ..., clustering_corr=inputs.clustering_corr)` (Spec 02, unchanged) → projection if `Ω` binds → `as_allocation`. With `long_only` the result equals `hrp_weights` bitwise.

### 7.4 HERC (`quant_os.optimizers.herc`; Raffinot 2018, skfolio parity)

1. **Tree:** linkage on the distance built from `clustering_corr` if given, else `corr(Σ)` — same machinery as HRP (`D` or `D̃`, Spec 02 §3.4). Default `ward` on `D̃` (Raffinot uses Ward; Spec 02 already restricts Ward to `D̃`).
2. **Number of clusters** `k`: explicit `n_clusters`, or the **two-order difference to gap** rule (Yue et al. 2009; skfolio `compute_optimal_n_clusters`):
   ```
   W_k = Σ_{c ∈ cut_k, |c| ≥ 2} mean_{u<v ∈ c} d(u, v)        (within-cluster dispersion of the k-cluster cut)
   K_max = min(N', max(8, round(√N')))
   k* = argmax_{k ∈ {2,…,K_max−1}} ( W_{k+1} + W_{k−1} − 2 W_k ) ;   N' = 2 ⇒ k* = 2 ;  N' = 1 ⇒ k* = 1
   ```
   `d` is the distance matrix fed to the linkage. With `N' = 14`, `K_max = 8`.
3. **Intra-cluster (naive risk parity):** asset risk `ρ_i = σ_i²` (`variance`) or `ES_α` of asset `i` alone (`es`, historical on `R`); `w_i^c = ρ_i⁻¹ / Σ_{j∈c} ρ_j⁻¹`.
4. **Cluster risk:** `R_c = ρ(w^c)` — variance `w^cᵀ Σ_cc w^c`, or ES of the cluster portfolio.
5. **Top-down along the dendrogram** (not by list halves — that is HRP, Spec 02 Q3): at each internal node above the cut with subtrees `Lt`, `Rt`,
   ```
   R_L = Σ_{c ⊆ Lt} R_c ,   R_R = Σ_{c ⊆ Rt} R_c ,   α = 1 − R_L / (R_L + R_R)
   W_c ← W_c · α  (c ⊆ Lt),   W_c ← W_c · (1 − α)  (c ⊆ Rt)
   ```
6. `w_i = w_i^c · W_c`. Loop over ≤ `N'−1` tree nodes (non-temporal, justified).

Closed forms used as tests: `k = 1` ⇒ inverse-risk portfolio; diagonal `Σ` with `k = 2` ⇒ IVP exactly; two assets ⇒ `w₁ = σ₂²/(σ₁²+σ₂²)` (same as HRP P6). The `R_L` sum of cluster *risks* (not the risk of the union) follows Raffinot/skfolio; it is a heuristic, stated as such.

### 7.5 NCO (`quant_os.optimizers.nco`; López de Prado 2019, MLAM ch. 7)

1. **Clusters:** same tree and `k*` rule as HERC (§7.4 steps 1–2) on `clustering_corr` (MLAM's intended use of the detoned correlation) — deterministic; ONC k-means deferred (Q8).
2. **Intra-cluster:** for each cluster `c`, `w^c = opt_inner(Σ_cc)` with `opt ∈ {gmv, erc}` (long-only, budget; GMV via QP, ERC via §7.2a). Singletons get `1`.
3. **Reduction:** `W ∈ ℝ^{N'×k}` with `W_{i,c} = w_i^c` (zero outside the cluster); `Σ_red = Wᵀ Σ W` (`k × k`).
4. **Inter-cluster:** `v = opt_outer(Σ_red)`.
5. `w = W v`; then projection if `Ω` binds.

Closed forms used as tests: `k = 1` ⇒ `w = opt_inner(Σ)`; `k = N'` ⇒ `w = opt_outer(Σ)`; **block-diagonal `Σ` whose blocks are the clusters, GMV/GMV ⇒ `w = GMV(Σ)` exactly** (the block GMVs combined by inverse block-GMV variance). NCO **rejects `is_singular` covariances** (GMV inverts `Σ_cc`); the detoned matrix enters only as `clustering_corr`.

### 7.6 Minimum-CVaR and Mean-CVaR (`quant_os.optimizers.cvar`; Rockafellar & Uryasev 2000/2002)

Losses `ℓ_m(w) = −R_m w`, `m = 1…M`.

```
minimize_{w, ζ, u}   ζ + (1 / ((1−α) M)) Σ_m u_m  +  κ · ½ Σ_{i∈E} t_i
subject to           u_m ≥ −R_m w − ζ ,   u_m ≥ 0                         (m = 1…M)
                     t_i ≥ |w_i − w̃_i|                                    (only if κ > 0 or τ set)
                     w ∈ Ω
                     [ μᵀw ≥ r_min / 252 ]                                 (Mean-CVaR; r_min annualized arithmetic → daily, Spec 00 §2 exception stated here)
```

- LP with `M + N' + 1` (+`N'`) variables; `M = 756` historical rows by default. Solver CLARABEL (HiGHS if installed, Q10).
- **Identity used as a test:** at the optimum, `ζ* + (1/((1−α)M)) Σ u*_m` equals `historical_var_es(R w*, α).es` of Spec 05 §8.2 (fractional estimator) to `1e-8`; `ζ*` is a VaR (any point of the VaR interval when `(1−α)M` is an integer).
- **Non-unique optima:** the LP can have a face of optimal `w`. The objective is unique; weights are made deterministic by the canonical order + a fixed solver; tests compare **objective values**, and weights only where the optimum is unique.
- `min_return` requires `inputs.mu` (`ValueError` otherwise); `r_min > max_{w∈Ω} μᵀw` → `InfeasibleConstraintsError`. In this spec `μ` comes from the caller; the report uses the 756-session historical mean **only to draw an illustrative frontier**, labelled as such (Q11). Spec 07 supplies a proper `μ`.
- `efficient_frontier(inputs, spec, n_points=FRONTIER_POINTS)`: `r_min` on an even grid from `μᵀw_minCVaR` to `max_{Ω} μᵀw`; loop over ≤ 20 points (non-temporal). Output: `(ES_α, μ, w)` per point.
- **Minimum scenarios:** `(1−α)M ≥ TAIL_MIN_COUNT = 25` (Spec 05), else `InsufficientDataError` (`α = 0.95` needs `M ≥ 500`; `α = 0.99` needs `M ≥ 2500` ⇒ copula scenarios).

## 8. How Phase 2 outputs are consumed

| Phase 2 output | Consumer | How |
|---|---|---|
| `Covariance` (any `CovarianceSpec`, Spec 04) | GMV, IV, ERC/RB-variance, HRP, HERC-variance, NCO, `%RC`, ex-ante vol | `estimator=` kwarg in the API, default **sample** (Spec 04 Q10); `is_singular=True` rejected by `allocate` for every allocator except EW (`OptimizationError`, E6) — HRP included at the `allocate` level, while `hrp_weights` itself stays unchanged (Spec 02) |
| detoned correlation (Spec 04 §6.4 / Spec 02 Rev 2) | HRP, HERC, NCO trees | `cluster_estimator=` kwarg → `clustering_corr`; never used for weights |
| `historical_var_es`, `component_es` (Spec 05 §8.2/8.5) | CVaR objective check, ES-RB, HERC-ES, `es_contributions`, `ex_ante.es_*` | same estimator, same fractional tail weights |
| `fit_copula` + `fit_margins` + `simulate_returns` (Spec 05 §5–6) | optional copula scenario set for CVaR / ES-RB / ES99 | single-date in the report, `M = OPT_SCENARIO_PATHS = 20_000`, seed 42 (Q4) |
| tail-dependence matrices (Spec 05 §7) | none (Q9) | stays diagnostic |

## 9. Edge cases

| # | Case | Behaviour |
|---|---|---|
| E1 | `N' = 0` | `InsufficientDataError` (as Spec 02). |
| E2 | `N' = 1` | `w = [1]` for every allocator if `u_i ≥ 1`; else `InfeasibleConstraintsError` (checker). No clustering, no solver call. |
| E3 | `N' = 2` | Closed forms: ERC `w_i ∝ σ_i⁻¹` (any `ρ`); HRP/HERC `w_i ∝ σ_i⁻²`; GMV closed form (clipped to long-only). Tested. |
| E4 | Constant (zero-variance) series | Degenerate guard of Spec 04 §4 upstream (`raise` default / `exclude`); allocators also assert `Σ_ii > VAR_FLOOR` and that no scenario column is constant (`ES` of a constant asset is `−R`, inverse-risk would divide by ≤ 0). |
| E5 | Singular `Σ` from `T' < N'` or exact collinearity (not flagged `is_singular`) | GMV: QP still solvable but non-unique → `NumericalWarning`, deterministic via canonical order; ERC: unique (log-barrier); HRP/HERC: unaffected; NCO: `Σ_cc` solve uses QP form, singular blocks warn. |
| E6 | `is_singular=True` (detoned covariance) passed as `cov` | `OptimizationError("singular covariance (detoned) is for clustering only")` for every allocator except EW. |
| E7 | Identical assets (`ρ = 1`) | ERC: equal weights for the pair (symmetry + uniqueness; tested); GMV/CVaR: non-unique split, tests on objective; HRP/HERC as Spec 02 E4. |
| E8 | Infeasible constraints | §5.4: `InfeasibleConstraintsError` with diagnosis, before any optimization. Mean-CVaR target above max return: same error. |
| E9 | Turnover cap unreachable after drift | §5.5: cap relaxed to `τ_min`, flag + warning. |
| E10 | Asset leaves the universe (delisting / coverage) while held | Forced sale exempt from the cap (§5.5); reported turnover includes it. |
| E11 | Late entrant | Σ-window rule unchanged (weight 0, `"coverage"`); scenario allocators wait for the 756 window (`"scenario_window_coverage"`, §4.3). Entry month → turnover spike, visible in the report and capped under `policy`. |
| E12 | Solver status ≠ `optimal` (incl. `optimal_inaccurate`) | `OptimizationError` with status, objective and solver (Spec 00 §5). No retry with another solver unless the caller asks. |
| E13 | Too few scenarios for `α` | `InsufficientDataError` (§7.6). |
| E14 | Negative `μ` everywhere with `min_return > 0` | infeasible → E8. |
| E15 | Ties in scenarios (SHY zero returns) | No special treatment; LP degeneracy handled as non-unique optimum (§7.6). |
| E16 | Column permutation | Exact invariance via canonical sort (Spec 02 E8 pattern). |
| E17 | NaN / inf in any input array | `ValueError` at `OptimizationInputs` validation. |

## 10. Public API

```python
# quant_os.optimizers  (pure)
allocate(inputs: OptimizationInputs, spec: OptimizerSpec,
         constraints: ConstraintSet = ConstraintSet()) -> AllocationResult
check_feasibility(constraints, eligible, asset_classes, w_prev=None) -> FeasibilityReport
project_weights(w0, constraints, eligible, asset_classes, w_prev=None) -> tuple[FloatArray, float]
finalize_weights(w, constraints, ...) -> FloatArray
risk_budgeting_newton(cov: FloatArray, budgets: FloatArray) -> RBSolution            # §7.2a, low level
herc_weights(...), nco_weights(...), cvar_weights(...), gmv_long_only(...)          # low level, array in/out
efficient_frontier(inputs, spec: CVaRSpec, constraints, n_points=FRONTIER_POINTS) -> Frontier
as_allocation(hrp: HRPResult, inputs: OptimizationInputs) -> AllocationResult
constraint_preset(name: Literal["long_only", "policy"]) -> ConstraintSet

# quant_os.api.allocation  (I/O at the edge)
optimization_inputs(assets, as_of, *, window=DEFAULT_COV_WINDOW, estimator=CovarianceSpec(),
                    cluster_estimator=None, scenarios: Literal["none","historical","copula"]="historical",
                    scenario_window=DEFAULT_SCENARIO_WINDOW, w_prev=None) -> OptimizationInputs
allocation(assets, as_of, spec, constraints=ConstraintSet(), **input_kwargs) -> AllocationResult
allocation_history(assets, start, end, spec, constraints=ConstraintSet(), *, rebalance="M",
                   **input_kwargs) -> AllocationHistory
```

`allocation_history` loops over rebalance dates (≈ 250, discrete; justified), loads `load_returns(as_of=t_k)` per date (strict PIT, Spec 02 Q8), and passes the drifted `w̃` of §5.5 as `w_prev`. Optimizer × preset loops live in the script.

**New errors** (`quant_os.core.errors`): `OptimizationError(QuantOSError)` (named in Spec 00 §5, not yet defined) and `InfeasibleConstraintsError(OptimizationError)` with a `diagnosis: tuple[str, ...]` attribute.

**New constants** (`quant_os.core.constants`, Spec 06 section): `DEFAULT_CVAR_ALPHA = 0.95`, `DEFAULT_SCENARIO_WINDOW = DEFAULT_COPULA_WINDOW` (756), `CONSTRAINT_TOL = WEIGHT_SUM_TOL` (1e-8), `BINDING_TOL = 1e-7`, `RB_TOL = 1e-12`, `RB_MAX_ITER = 100`, `FRONTIER_POINTS = 20`, `OPT_SCENARIO_PATHS = 20_000`, `DEFAULT_SOLVER = "CLARABEL"`. `ASSET_GROUPS` lives in `quant_os.data.registry`.

**Units:** `Σ` daily; scenarios daily simple decimals; `μ` daily simple (API accepts annualized `r_min`, divides by 252); weights fractions of NAV; ES positive daily loss. All `float64`. Weights of risk-only allocators are invariant to the annualization of `Σ` (scale invariance, §13.1 G4).

## 11. Diagnostic report (`quant_os.viz.optimizers`, `scripts/run_optimizers_phase3.py`)

### 11.1 Runs

Universe: the 14 ETFs; month-ends 2006-01 → `as_of` (scenario allocators start when the 756 window is available, ≈ 2008-01, Spec 05 Rev 1 R6). Allocators: **EW, IV, GMV, HRP, HERC (variance), ERC (variance), RB-ES (equal ES₉₅ contributions), NCO (GMV/GMV), Min-CVaR₉₅**. Presets: `long_only` and `policy`. Estimator: sample (API default) for the history; at `as_of` only, a second panel with LW-CC + detoned tree, and copula-scenario Min-CVaR/ES99. Estimated runtime: ≈ 250 dates × 9 allocators × 2 presets ≈ 4,500 solves, most < 50 ms, ES-RB ≈ 0.2–0.5 s → a few minutes.

### 11.2 Figures (pure: data in, `go.Figure` out)

| Function | Shows | Question it answers |
|---|---|---|
| `weights_comparison_figure(results)` | Grouped bars of current weights per allocator, facet per preset; fixed asset colours (Spec 02 §8.1). | Where does each method put the money today, and how much do constraints change it? |
| `risk_decomposition_figure(results)` | Per allocator, two 100%-stacked bars side by side: variance `%RC` and ES₉₉ `CES/ES` (historical); dashed line at `1/N'`; SHY highlighted. | Does "equal risk" in variance mean equal risk in the tail? Who actually drives risk? |
| `weights_history_figure(histories)` | Small multiples of stacked-area weights, one per allocator, shared asset colours. | How stable is each allocation through 2008, 2020, 2022? |
| `turnover_figure(histories)` | Monthly one-way turnover per allocator (lines), cumulative turnover, bar of mean annualized turnover; markers where `turnover_cap_relaxed`. | Which methods are tradable? What did the cap cost? |
| `concentration_figure(histories)` | Over time: SHY weight, `effective_n`, `effective_bets`, max weight per allocator. | Is SHY dominance solved, and at what diversification cost? |
| `ex_ante_risk_figure(histories)` | Ex-ante annualized vol and ES₉₉ (historical) per allocator over time; ERC/RB `rb_deviation` on a secondary axis. | What risk level does each method imply? |
| `constraint_activity_figure(history)` | Heatmap date × constraint (binding = 1) for `policy`, one panel per allocator. | Which limits actually drive the `policy` portfolios? |
| `cvar_frontier_figure(frontier, results)` | Mean-CVaR frontier at `as_of` (historical μ, **labelled illustrative**), allocators as points (ES₉₅ vs μ); copula-scenario frontier overlaid. | Where do risk-based portfolios sit relative to the CVaR frontier? |

### 11.3 Ex-post evaluation (isolated, look-ahead by design)

As Spec 04 §10.2: for each `t_k`, realized volatility of each allocation over the next `EVAL_HORIZON = 21` sessions and the variance-forecast ratio; next-session ES₉₅ exceedances (Spec 05 Q12 helpers). Lives only in `risk.evaluation` and the script; guard test I1. **No P&L, Sharpe or drawdown** — Phase 5.

### 11.4 Outputs

```
uv run python scripts/run_optimizers_phase3.py --as-of 2026-12-07 --out reports/
```

`reports/optimizers_phase3.html` (self-contained), `reports/optimizers_history.csv` (date, allocator, preset, asset, weight, %RC, CES share, turnover, binding constraints), `reports/optimizers_summary.csv`. Stdout: table per allocator × preset of median SHY weight, median `effective_bets`, mean annual turnover, median ex-ante vol and ES₉₉, fraction of dates with relaxed turnover cap.

## 12. Vectorization & look-ahead compliance

| Rule | How |
|---|---|
| No loops over dates | Inputs are matrix algebra on windows; CVaR builds the `M` scenario constraints as one matrix inequality `u ≥ −Rw − ζ1`; drift `w̃` via cumulative products of the inter-rebalance block. |
| Allowed loops | rebalance dates (API/script), allocators × presets (script), dendrogram nodes (HERC, ≤ `N'−1`), clusters (NCO, ≤ `K_max`), Newton iterations, frontier points (≤ 20). Each justified in a comment. |
| Point-in-time | Every input is a pure function of windows ending at `t`; `w̃` uses returns `≤ t`; ex-post scoring isolated; guard tests I1/I2. |

## 13. Tests

Run only the active modules (CLAUDE.md rule 5), e.g. `uv run pytest tests/math_properties/test_constraints.py tests/math_properties/test_risk_budgeting.py tests/math_properties/test_herc.py tests/math_properties/test_nco.py tests/math_properties/test_cvar.py tests/math_properties/test_allocate.py -q`. Generators: random PSD `Σ = AᵀA + εI` with volatilities spanning 3 orders of magnitude (SHY-like asset included), `N ∈ 1..15`; scenario panels from Gaussian / t(4) copulas, `M ∈ 500..3000`; random feasible `ConstraintSet`s built by sampling a feasible point first and bounds around it; seeds from `DEFAULT_SEED`.

### 13.1 Properties of every allocator (`test_allocate.py`, parametrized over specs × presets)

| ID | Property |
|---|---|
| G1 | `|Σw − 1| ≤ 1e-8`, all finite, `w ≥ 0`, ineligible assets exactly 0. |
| G2 | **Strict constraint compliance:** every box, group and turnover constraint holds within `1e-8` after `finalize_weights` — including the case where step 2 zeroes weights next to a binding upper bound (regression test for §5.7). |
| G3 | **Permutation invariance:** `allocate(PΣPᵀ, …) = P·allocate(Σ, …)` exactly (canonical sort). |
| G4 | **Scale invariance:** `Σ → cΣ`, `R → cR` (`c ∈ [1e-3, 1e3]`) leaves weights unchanged for EW, IV, GMV, HRP, HERC, ERC, RB-ES, NCO, Min-CVaR (positive homogeneity); `rtol 1e-8` (solver paths) / exact (closed forms). |
| G5 | **Constraint neutrality:** if the unconstrained optimum lies in `Ω`, the constrained result equals it (bitwise for projection allocators via the short-circuit; `1e-8` for native ones). `long_only` HRP equals `hrp_weights` **bitwise**. |
| G6 | **Tight box ⇒ EW:** `l_i = u_i = 1/N'` for all `i` ⇒ every allocator returns `1/N'`. |
| G7 | `risk_contributions` sum to 1; `es_contributions` sum to 1 (Spec 05 R5); `ex_ante.es_99 ≥ es_95`. |
| G8 | Ex-ante vol ordering (Maillard et al. 2010) on unconstrained long-only: `σ(GMV) ≤ σ(ERC) ≤ σ(EW)`. |

### 13.2 Constraint engine (`test_constraints.py`)

| ID | Property |
|---|---|
| C1 | Feasibility checker agrees with a phase-1 LP on random constraint sets (hypothesis), and its analytic diagnosis names the right constraint on hand-built infeasible cases (box sum < 1, group lower > member uppers, `L_g > U_g`, overlapping groups that only the LP catches). |
| C2 | Projection: output ∈ `Ω`; idempotent; identity on feasible inputs (exact); KKT optimality of the relative-deviation SOCP checked against a test-local `scipy.optimize.minimize(SLSQP)`. |
| C3 | Turnover: `τ = 0` ⇒ `w = w̃` when `w̃ ∈ Ω`; `τ ≥ 1` ⇒ same as uncapped; forced-sale exemption: an asset leaving the universe with weight `s` never makes `τ ≥ 0` infeasible on its own. |
| C4 | Cap relaxation: drifted `w̃` violating a box by more than `τ` ⇒ result at turnover `τ_min`, flag set, warning emitted. |
| C5 | Drift formula: `w̃` from a hand example (3 assets, 2 sessions) to `1e-15`; `w̃` sums to 1; zero returns ⇒ `w̃ = w_prev`. |
| C6 | Groups: membership by class / group / explicit tickers resolve identically; empty-after-eligibility groups dropped and reported; `ASSET_GROUPS` covers `ASSET_CLASSES` exactly once. |
| C7 | `policy` preset feasible for every eligible set that occurs on the production calendar 2006 → today (integration, opt-in marker). |

### 13.3 Risk budgeting (`test_risk_budgeting.py`)

| ID | Property |
|---|---|
| RB1 | Unconstrained Newton: `max_i |%RC_i − b_i| ≤ 1e-10`; ERC ⇒ `RC_i` equal to `1e-10` relative. |
| RB2 | Closed forms: diagonal `Σ` ⇒ `w_i ∝ √b_i / σ_i`; constant-correlation `Σ` with ERC ⇒ `w_i ∝ σ_i⁻¹` (Maillard et al. 2010); `N = 2` ⇒ `w₁ = σ₂/(σ₁+σ₂)` for every `ρ`. |
| RB3 | Identical assets get identical weights; budgets `b ↦ Pb` permute weights. |
| RB4 | Homogenized cvxpy path (§7.2b) equals the Newton path to `1e-7` when no constraint binds. |
| RB5 | With a binding box, all other constraints hold and `rb_deviation > 0` is reported (no false claim of equality). |
| RB6 | ES-RB on smooth scenarios (Gaussian copula, `M = 5000`): `|CES_i/ES − b_i| ≤ 0.02` (scenario-granularity tolerance, §7.2) and `Σ CES_i = ES` to `1e-10`. |
| RB7 | Newton non-convergence (monkeypatched max_iter = 1) → `OptimizationError`. |

### 13.4 HERC and NCO (`test_herc.py`, `test_nco.py`)

| ID | Property |
|---|---|
| H1 | `k = 1` ⇒ inverse-risk portfolio; diagonal `Σ`, `k = 2` ⇒ IVP; `N = 2` ⇒ `σ₂²/(σ₁²+σ₂²)`. |
| H2 | Two-order-difference `k*` equals a test-local transcription of the formula and skfolio's `compute_optimal_n_clusters` on random distance matrices. |
| H3 | Hand 4-asset example (two blocks, `k = 2`), weights derived in the docstring, to `1e-12`. |
| H4 | `clustering_corr = corr(Σ)` ⇒ identical result to default; a different tree changes `order` but keeps G1–G4. |
| N1 | `k = 1` ⇒ `opt_inner(Σ)`; `k = N'` ⇒ `opt_outer(Σ)`. |
| N2 | Block-diagonal `Σ` with blocks = clusters, GMV/GMV ⇒ `w = GMV(Σ)` to `1e-10`. |
| N3 | `Σ_red = WᵀΣW` is PSD and `wᵀΣw = vᵀΣ_red v` to `1e-12`. |
| N4 | `is_singular` covariance rejected (E6). |

### 13.5 CVaR (`test_cvar.py`)

| ID | Property |
|---|---|
| V1 | LP optimum objective = `historical_var_es(R w*, α).es` (Spec 05) to `1e-8`. |
| V2 | Optimality: `ES_α(w*) ≤ ES_α(w)` for 200 random feasible `w` (hypothesis). |
| V3 | `α = 1 − 1/M` ⇒ minimax (worst-scenario loss minimized); single asset ⇒ `w = 1`. |
| V4 | Frontier: `μ` increasing and `ES` non-decreasing along the points; first point = Min-CVaR; `r_min` above max ⇒ `InfeasibleConstraintsError`. |
| V5 | Turnover penalty `κ → ∞` ⇒ `w → projection of w̃ onto Ω`; `κ = 0` ⇒ unpenalized. |
| V6 | `(1−α)M < 25` ⇒ `InsufficientDataError`. |
| V7 | Translation: adding a riskless-like constant `c` to all scenario rows shifts the objective by `−c` and leaves `w` unchanged (cash invariance of ES). |

### 13.6 Dirty data (CLAUDE.md rule 4), every public function

D1 leading/trailing/interior NaN panels through the API windows; D2 identical pair (E7); D3 near-collinear pair; D4 singular `Σ` (`T' < N'`, E5) and `is_singular` (E6); D5 short window and too few scenarios (E13); D6 single asset (E2) and two assets (E3); D7 constant series (E4, raise/exclude); D8 SHY-like asset with 10% zero returns and 1/10 the volatility; D9 inf (E17); D10 infeasible constraint sets (E8).

### 13.7 Point-in-time and integration (`tests/integration/test_allocation_pipeline.py`)

| ID | Test |
|---|---|
| I1 | **Look-ahead guard** (Spec 00 §7 fixture): perturbing returns after `t` leaves `allocation(as_of=t)` for every spec × preset, and every row `≤ t` of `allocation_history`, unchanged — including `w̃` (drift uses `≤ t`) and turnover. |
| I2 | Late entrants on the fixture DB: Σ-allocators include the asset from its 252-window eligibility, scenario allocators from its 756-window eligibility, with the right reasons. |
| I3 | Backward compatibility: `allocation(..., HRPSpec(), long_only)` weights equal `hrp_allocation(...)` bitwise; all Spec 02/04/05 tests pass untouched. |
| I4 | Seeded reproducibility of the copula-scenario path (bitwise across runs). |

### 13.8 Reference cross-checks (`tests/reference/test_optimizers_vs_references.py`, dev-only)

| Ours | Reference | Tolerance |
|---|---|---|
| ERC / RB variance (Newton) | `skfolio.optimization.RiskBudgeting(risk_measure=VARIANCE, risk_budget=b)`; test-local cyclical coordinate descent (Griveau-Billion et al. 2013) in pure numpy | `1e-6` (skfolio solver tolerance) / `1e-10` (CCD) |
| RB-ES | `RiskBudgeting(risk_measure=CVAR, cvar_beta=α)` on the same scenarios | `1e-5` |
| Min-CVaR | `skfolio.optimization.MeanRisk(objective_function=MINIMIZE_RISK, risk_measure=CVAR, cvar_beta=α)`; objective cross-checked with `scipy.optimize.linprog(method="highs")` on the same LP | objective `1e-8`; weights `1e-6` where unique |
| GMV long-only | `MeanRisk(MINIMIZE_RISK, VARIANCE)` | `1e-6` |
| HERC | `HierarchicalEqualRiskContribution` (Ward, `PearsonDistance`, same `k`, risk measure variance and CVaR), returns in canonical order; exact config pinned in a revision if defaults differ (as Spec 02 Rev 1 R2) | `1e-8` |
| NCO | `NestedClustersOptimization(inner_estimator=MeanRisk(min variance), outer_estimator=same, clustering_estimator=HierarchicalClustering(ward), cv="ignore")` | `1e-6` |
| Box / group / turnover constraints | skfolio `min_weights`, `max_weights`, `groups` + `linear_constraints`, `max_turnover` + `previous_weights` on `MeanRisk(CVaR)` | objective `1e-6` |

Any disagreement beyond tolerance is a bug until explained in a revision (ARCHITECTURE.md).

## 14. Implementation plan and acceptance

Files: `optimizers/base.py` (inputs, results, specs, `allocate` dispatcher), `optimizers/constraints.py`, `optimizers/baselines.py`, `optimizers/risk_budgeting.py`, `optimizers/herc.py`, `optimizers/nco.py`, `optimizers/cvar.py`, `optimizers/clustering.py` (tree + `k*`, shared by HERC/NCO; HRP's tree code reused, not duplicated), additive `core/errors.py`, `core/constants.py`, `data/registry/__init__.py` (`ASSET_GROUPS`), new `api/allocation.py`, `viz/optimizers.py`, `scripts/run_optimizers_phase3.py`.

Dependencies: **runtime `uv add cvxpy`** (in the CLAUDE.md stack but not yet in `pyproject.toml`; currently present only transitively through skfolio, dev-only; brings CLARABEL, OSQP, SCS). Optional `highspy` (Q10). No Riskfolio-Lib in this spec (Q12).

Acceptance: (1) all §13 tests green, references within tolerance; (2) the script runs on the production DuckDB and writes the report; (3) `ROADMAP.md` Phase 3 items 1, 3, 4, 5 ticked (item 2 with Spec 07) and HERC / ES risk budgeting added as delivered lines; `CHANGELOG.md` updated.

## 15. Spec 07 preview (not part of this approval)

**Spec 07 — Black-Litterman with view confidence.** Prior `π = δ Σ w_eq` (equilibrium weights source to decide: static AUM snapshot of the 14 ETFs, a policy portfolio, or the ERC portfolio as a "risk-parity prior"); views `P, Q` from a versioned config file; confidence via Idzorek (2005) percentages → `Ω`; `τ` convention; posterior `μ_BL`, `Σ_BL`; feeds Mean-CVaR's `min_return` and a max-Sharpe / mean-variance allocator with the same constraint engine. Cross-check: skfolio `BlackLitterman` prior and, if approved, Riskfolio-Lib. Drafted after this spec is approved.

## 16. Open questions (owner to decide)

| # | Question | Proposal |
|---|---|---|
| Q1 | One spec or two? Black-Litterman needs a return model, an equilibrium-weights source and a views file — a different contract from risk-based allocation. | **Split:** Spec 06 (this: contract, constraints, ERC/RB, HERC, NCO, CVaR, report) and **Spec 07** (Black-Litterman + mean-variance), drafted after 06 is approved. Phase 3 closes when both are delivered. |
| Q2 | How heuristics (HRP, HERC, NCO, IV, EW) honour box/group/turnover. | **Projection** with relative deviation (§5.6; skfolio parity for HERC), short-circuited when already feasible. Not constrained bisection (Pfitzinger & Katzke): HRP-only, no groups/turnover. |
| Q3 | Group definition. | New `ASSET_GROUPS` (equity / govt / credit / real_assets) over the registry's `asset_class`; class-level limits remain available. TIP in `govt` and VNQ in `real_assets` — owner to confirm. Groups with no eligible member are dropped and reported. |
| Q4 | Scenario source for CVaR / ES-RB. | **Historical 756-session simple returns** by default (37.8 tail rows at 95%); copula scenarios (`M = 20,000`) only at `as_of` in the report. Assets missing from the 756 window → weight 0, `"scenario_window_coverage"`. |
| Q5 | Turnover reference and infeasibility. | Drifted pre-trade weights `w̃` (§5.5); forced sales exempt; cap relaxed to `τ_min` with a flag when drift makes `τ` unreachable. |
| Q6 | SHY dominance. | Measure, don't hide: presets `long_only` (literature) and `policy` (box 25%, `rates_short ≤ 10%`, `equity ≤ 60%`, `govt ≤ 60%`, `credit ≤ 35%`, `real_assets ≤ 25%`, turnover ≤ 20%/month). Risk budgets as the explicit-intent alternative. Cash sleeve + vol target deferred to Phase 4/5. Owner to confirm the limit values. |
| Q7 | Long/short. | **Long-only only** in Phase 3 (all ETFs, no borrow model); `long_only=False` raises `ConfigurationError`. |
| Q8 | NCO clustering: MLAM's ONC (k-means + silhouette, stochastic) or hierarchical? | **Hierarchical** (Ward on `D̃`, two-order-difference `k*`), shared with HERC, deterministic, skfolio parity. ONC deferred. |
| Q9 | Use Spec 05's tail-dependence matrix for trees (Spec 05 Q8 deferred it to Phase 3). | **No.** `Λ̂_L` is not PSD, is noisy at `k ≈ 38`, and lives on a 756 window while trees use 252. HERC-ES covers tail awareness in the allocation step instead. Revisit with evidence from this report. |
| Q10 | Solver. | CLARABEL (bundled with cvxpy, handles LP/QP/SOCP/exp-cone) for everything; `optimal_inaccurate` is an error (Spec 00 §5). Optional `highspy` dev dependency only for the `linprog` cross-check. |
| Q11 | `μ` for the Mean-CVaR frontier in the report. | 756-session historical mean, **labelled illustrative**; no allocator in the history uses `μ` until Spec 07. |
| Q12 | Riskfolio-Lib (deferred by Spec 04 Q11). | **Not in Spec 06** — skfolio covers RB (variance, CVaR), HERC, NCO, Min-CVaR and constraints. Reconsider for Spec 07 (BL variants). |
| Q13 | Default covariance for optimizers that invert `Σ` (GMV, NCO). | Keep the **sample** default (Spec 04 Q10, `q ≈ 18`); report shows LW-CC at `as_of`. Revisit after the report. |
| Q14 | Default `α` and report levels. | Optimize at `α = 0.95` (`M = 756` ⇒ 37.8 tail rows); report ES₉₅ and ES₉₉ (historical) as diagnostics; `α = 0.99` optimization only on copula scenarios. |

## 17. Decisions log

All open questions of §16 resolved by the project owner on 2026-12-08, **each proposal accepted as written**:

| # | Decision |
|---|---|
| Q1 | Phase 3 split: Spec 06 (this) and **Spec 07** (Black-Litterman + mean-variance). Phase 3 closes when both are delivered. |
| Q2 | Heuristic allocators honour box / group / turnover limits by relative-deviation projection, short-circuited when already feasible. |
| Q3 | `ASSET_GROUPS` = equity / govt / credit / real_assets (TIP in `govt`, VNQ in `real_assets`); class-level limits remain available; empty groups dropped and reported. |
| Q4 | Scenario allocators use 756-session historical simple returns; copula scenarios (`M = 20,000`) only at `as_of` in the report; reason `"scenario_window_coverage"`. |
| Q5 | Turnover measured against drifted pre-trade weights; forced sales exempt; cap relaxed to `τ_min` with a flag when unreachable. |
| Q6 | Presets `long_only` and `policy` (box 25%, `rates_short ≤ 10%`, `equity ≤ 60%`, `govt ≤ 60%`, `credit ≤ 35%`, `real_assets ≤ 25%`, turnover ≤ 20% per month); cash sleeve + vol target deferred to Phase 4/5. |
| Q7 | Long-only only in Phase 3. |
| Q8 | NCO uses the hierarchical tree (Ward on `D̃`, two-order-difference `k*`); ONC deferred. |
| Q9 | Tail-dependence matrices stay diagnostic; not used for trees. |
| Q10 | CLARABEL for every cvxpy problem; `optimal_inaccurate` is an error. |
| Q11 | Historical-mean `μ` only for the illustrative frontier in the report. |
| Q12 | No Riskfolio-Lib in Spec 06. |
| Q13 | Sample covariance stays the default; LW-CC shown at `as_of`. |
| Q14 | Optimize at `α = 0.95`; report ES₉₅ and ES₉₉. |

Also approved: the §5.7 finalization rule (Spec 00 Rev 2), runtime dependency `cvxpy`, and the ROADMAP update adding HERC and ES risk budgeting to Phase 3.

## 18. Revision 1 — implementation findings (APPROVED 2026-12-08)

Raised while implementing the approved spec, running the §13 battery and the §11 report on the 14 ETFs (2006-01 → 2026-11, 251 month-ends). No change to any allocator's mathematics, to the presets or to a §17 decision. R1, R3, R4, R6, R7 and R8 restate the six deviations the owner accepted in principle on 2026-12-08; R2, R5 and R9–R14 are new, found by the test battery and the full report run.

| # | Section | Change | Evidence |
|---|---|---|---|
| R1 | §5.6 | **Projection denominator floor.** The relative deviation uses `s_i = max(w⁰_i, 1e-4)` (`PROJECTION_FLOOR`, 1 bp) instead of `w⁰_i` (and the "absolute deviation for zero entries" clause is superseded). Moving a near-zero heuristic weight stays strongly penalized. | NCO-GMV corners at 1e-9…1e-22 made the problem `optimal_inaccurate` (smoke test; production 2006-2026, NCO × `policy`). |
| R2 | §5.6 | **Projection as a rescaled QP.** Solved as the equivalent `min ‖d ⊙ (w − w⁰)‖₂²`, `d = min(s)/s ∈ (0,1]`, with a second solve after dividing `d` by `√f*` when the first-pass optimum `f*` is outside `[0.1, 10]` (same minimizer; the objective is O(1) at the solution so CLARABEL's absolute gap tolerance is also relative). Replaces the SOCP `‖·‖₂` form. | SOCP form: `optimal_inaccurate` on IV × `policy` (2006–2026 run). Raw `1/s²` weights (≤ 1e8): budget row violated by 1e-7. Unscaled `d`: objective 1.6e-6 above an SLSQP reference on a random 8-asset case (C2). With R2: C2 holds on 30 hypothesis cases. |
| R3 | §5.4, E12, Q10 | **Second solver pass.** If CLARABEL returns `optimal_inaccurate` at the tight settings (`1e-10`), the problem is re-solved **once**, as a fresh `cvxpy.Problem` (re-solving the same object keeps the cached settings), at CLARABEL's defaults (`1e-8`). Same solver, same problem; only status `optimal` is accepted and finalization re-verifies every constraint at `1e-8`. The tolerances used are stored in `SolverReport.tolerances`. | HERC × `policy` (2025 smoke test) and RB-ES on scenarios scaled by 37 (RB6): tight pass `optimal_inaccurate`; a fresh default solve `optimal`; re-solving the same object stays `optimal_inaccurate`. |
| R4 | §5.4 | **Phase-1 LP only when group limits exist.** Box + budget feasibility is decided exactly by the analytic test (`Σl ≤ 1 ≤ Σu`); the LP runs only with groups (it is what catches overlapping-group infeasibility, C1). | C1 agrees with a scipy HiGHS phase-1 LP on 30 random sets. |
| R5 | §5.7 (Spec 00 Rev 2 R1 step 3) | **Finalization fallback.** Proportional redistribution respects boxes but can push a *binding group or turnover cap* over its limit; the §5.7 sentence "group and turnover constraints move by < 1e-8 (asserted)" is false. Step 3 becomes: redistribute proportionally; if that breaks a group or turnover limit, place the residual (≤ N′·1e-6) by the QP `min ‖w − x‖₂² s.t. w ∈ Ω, w_Z = 0` (`Z` = the zeroed assets). Step 4 unchanged; still never a silent repair beyond step 3. Spec 00 §10 R1 is amended accordingly. | GMV × `policy`, 2006–2026 run: `OptimizationError` "violate group:rates_short, govt, credit" after zeroing dust next to binding caps. Regression test `test_finalize_respects_binding_groups_and_turnover`. |
| R6 | §4.4 | New field `AllocationResult.es99_contributions` (CES shares at 99%, Spec 05 R8 renormalization) next to `es_contributions` (95%), for the variance-vs-ES99 comparison in the report. | Owner request (report step 5). |
| R7 | §10 | Additive API **`allocation_histories(assets, start, end, specs, presets, …)`**: one PIT input build per date shared by every spec × preset (the report would otherwise rebuild Σ and scenarios 18×). `allocation_history` is a thin wrapper. In the drift, a NaN return (no price) is a **frozen price** (`G = 0`). | Report runtime; drift guard I1. |
| R8 | §11.3 | **Ex-post reduced** to realized volatility and VFR over the next 21 sessions; next-session ES₉₅ exceedances are not computed (they belong to the Spec 05 tail report). | Owner-accepted. |
| R9 | §7.2a, E5 | **Newton details.** (a) Inside the quadratic-convergence region (Newton decrement `λ² = gᵀH⁻¹g < 0.5`) the full step is taken without Armijo, which cannot resolve `f`-decreases below machine precision. (b) If the Newton system is numerically singular (rank-deficient Σ, E5), the engine falls back to the homogenized program (§7.2b). (c) Ex-ante vol is `√max(wᵀΣw, 0)` (a `−1e-20` rounding residue on singular Σ). (d) E5's GMV `NumericalWarning` is emitted when `λ_min(Σ/mean diag Σ) ≤ 1e-12 λ_max`. | (a) ERC history: Newton stopped at residual 1.55e-10 on an ill-conditioned month; with (a) every month reaches `RB_TOL`. (b) D3/D4 (`T′ = 6 < N′ = 8`): `LinAlgError` in Cholesky. |
| R10 | §13.3 RB4/RB6, §13.1 G4 | **Exponential-cone accuracy.** The homogenized risk-budgeting program (variance with binding constraints, and ES) reproduces the Newton/scaled solutions to **~1e-6 in weights** (error ~ √gap), not 1e-7. RB4 tolerance → `2e-6`; RB6 scale invariance → `2e-6`; G4 tolerance for ERC × `policy` and RB-ES → `3e-6`. Unconstrained ERC keeps the Newton path (`1e-10`). | RB4 on 3 seeds: max diff 5e-7…1e-6 at CLARABEL 1e-10. |
| R11 | §13.8 | **skfolio cross-check tolerances.** Variance QPs (GMV, RB-variance, NCO) differ from skfolio by 4e-6…2e-5 even with tight `solver_params`, while ours have the lower objective (GMV variance; RB deviation 5e-16 vs 9e-5) and match the exact references (test-local CCD 1e-10, HiGHS LP 1e-8). Weight tolerance vs skfolio → `5e-5` **plus objective dominance**. HERC matches to `1e-8` (variance and CVaR) on skfolio's tree: Ward on the Pearson distance `√(½(1−ρ))`, which the reference test builds directly because `build_tree` refuses Ward on a plain correlation distance (Spec 02 guard). Min-CVaR matches HiGHS to 1e-8 and skfolio's ES to 1e-7; RB-ES matches to 1e-5. skfolio's `max_turnover` caps each `|w_i − w̃_i|` (ours caps the sum), so the turnover cross-check compares objectives only when skfolio's point is feasible for ours. | `tests/reference/test_optimizers_vs_references.py`, 25 cases. |
| R12 | §13.7 | Fixture-DB settings: the 2-year fixture uses `scenario_window = 300` and `α = 0.9` for scenario allocators (`(1−α)M = 30 ≥ 25`); the copula reproducibility test (I4) uses 400 sessions because GPD margins need ≥ 30 exceedances per tail (Spec 05). | I1–I4 green. |
| R13 | §7.2b | **Diagonal rescaling of the homogenized program.** Solve in `z = σ ⊙ y` (`σ` = per-asset vol of `Σ/mean diag Σ`, or column std of the scaled scenarios): `b·log y = b·log z − b·log σ` is a constant shift, `Ω` stays linear in `z`, so the minimizer is unchanged; it removes the 1:20 SHY-vs-equity spread that stalls CLARABEL. | RB-ES × `long_only` on the 20,000-path t-copula at 2026-11-30: `optimal_inaccurate` at both tolerance sets and under any global rescaling; with R13 `optimal` in 48 iterations, identical weights to 4 decimals, CES deviation 1.1e-7. Regression test with 20,000 t(4) scenarios. |
| R14 | §5.4 (impl.) | The second pass of R3 builds the fresh problem **before** solving and reports the second-pass status (`optimal_inaccurate` → `OptimizationError` as E12), never an unsolved object. | First report run: status `None` surfaced instead of `optimal_inaccurate`. |

Tests after R1–R14: 325 new tests green (`tests/math_properties/test_{constraints,risk_budgeting,herc,nco,cvar,allocate}.py`, `tests/integration/test_allocation_pipeline.py`, `tests/reference/test_optimizers_vs_references.py`); Phase 2 HRP / registry suites unchanged and green.

### 18.1 Report findings (informational; F3 and F4 decided below)

Full run 2026-12-08: 9 allocators × 2 presets × 251 month-ends in 177 s; report in 217 s. No turnover-cap relaxation on any date (`cap_relaxed_share = 0`).

- **F1 — SHY dominance confirmed and contained.** `long_only` median SHY weight: GMV 97%, Min-CVaR 98%, NCO 97%, HRP 85%, HERC 77%, RB-ES 51%, ERC 46%, IV 41%, EW 7%; effective bets 1.15 (GMV/NCO/Min-CVaR) to 14 (ERC). Under `policy` every allocator except EW sits at the 10% `rates_short` cap at the median and last date; effective bets rise to 5.2 (GMV, Min-CVaR) – 6.7 (HRP, HERC), 12.5–13.3 for IV/ERC/RB-ES.
- **F2 — Variance understates equity tail risk.** ES₉₉ shares vs variance shares (median, `long_only`): SHY falls (ERC 7.1% → 5.3%, HERC 49.5% → 41.6%, HRP 62.5% → 60.3%) and equity rises (IV 31.3% → 34.3%, ERC 28.6% → 29.3%; HERC × `policy` 8.6% → 14.2%). RB-ES, which budgets ES₉₅, keeps equity at 29.3% / 28.6%.
- **F3 — HERC turnover.** `long_only` mean monthly turnover 10.8% (median 1.7%, p90 34%, max 90%); 71% of it occurs in the 40% of months where the cluster cut changes. Mechanism (2021-12-31): the dendrogram pairs `(GLD | SHY)`; when `k*` splits them into singletons, the parent split scores the GLD+SHY branch by the **sum** of cluster risks (`R_GLD + R_SHY ≈ R_GLD`), so SHY gets 1–10%; when SHY falls in a bond cluster (TIP/EMB) its inverse-variance cluster risk is tiny and SHY gets ~90%. This is the published rule (skfolio parity holds to 1e-8). Under `policy` the 20% cap binds in ≥ 10% of months (mean 9.5%). **Decision for the owner:** keep as is (documented), fix `k` (e.g. `n_clusters=5`), or score a branch by the risk of its inverse-risk portfolio instead of the sum (a documented departure from skfolio parity).
- **F4 — Projection of corner heuristics.** NCO-GMV (`long_only` ≈ 97% SHY, near-zero elsewhere) projected onto `policy` becomes almost equal weight on the other 90% (vol 7.8% vs EW 8.0%; equity 47% of variance) because the relative-deviation objective with the 1 bp floor scales every near-zero weight alike. The constraint engine works as specified; the result says that NCO-GMV carries no information beyond "hold SHY" on this universe. **Decision for the owner:** accept, or use NCO with `inner="erc"` in the comparison runs.
- **F5 — Ex-post.** Median variance-forecast ratio 0.71–0.91 for every allocator (ex-ante Σ over-forecasts next-21-session variance on average, as in Spec 04).

### 18.2 Decisions (owner, 2026-12-08)

Revision 1 (R1–R14) approved in full. Open points of §18.1:

| # | Decision |
|---|---|
| F3 | HERC keeps the Raffinot / skfolio default — dynamic two-order-gap cut and **sum** of cluster risks — to preserve exact reference parity; `HERCSpec.n_clusters` stays configurable for a fixed cut. The SHY flip and the resulting turnover are documented behaviour, contained by the `policy` turnover cap. |
| F4 | NCO under `policy` with `inner="gmv"`: the projection result is accepted as is. `NCOSpec(inner="erc")` is the documented alternative when a less concentrated inner allocation is wanted. |

## 19. Revision 2 — return-model contract for Spec 07 (APPROVED 2026-12-08)

Raised by Spec 07 (§4.5 there, which holds the full text). Additive only: every default is `None` / unchanged, so all Spec 06 results stay bitwise identical.

| # | Section | Change |
|---|---|---|
| R1 | §4.1 | `OptimizationInputs.returns: ReturnModel \| None = None`; when set, `returns.assets == cov.assets`, `returns.cov_prior == cov.matrix` and `inputs.mu == returns.mu_excess + returns.rf_daily`. |
| R2 | §4.4 | `AllocationResult.expected: ExpectedReturnReport \| None = None`, filled for every allocator when `inputs.returns` is set. |
| R3 | §4.5 | `MeanVarianceSpec` joins the `OptimizerSpec` union. |
| R4 | §10 | `optimization_inputs(mu=...)` also accepts a `ReturnModelSpec` (`"historical"` unchanged); `allocation_histories(..., return_model=...)`. |
| R5 | §5.6 | Mean-variance (utility, min-variance, max-Sharpe) embeds every constraint natively. |


## 20. Revision 3 — regime inputs and dynamic policies (APPROVED 2026-12-09, with Spec 08)

Additive only (Spec 08 §8.1, §9): with `regime=None` and `policy=None` every result is bitwise unchanged.

| # | Section | Change |
|---|---|---|
| R1 | §4.1 | `OptimizationInputs.regime: RegimeContext \| None = None`; with `regime_cov="mixture"`, `inputs.cov.matrix = Σ_mix`. |
| R2 | §10 | `optimization_inputs(..., regime=None, regime_cov="mixture", regime_required=True)`. |
| R3 | §4.4 | `params["regime"]`, `extras["regime_filtered" / "regime_predicted" / "vt_scale" …]`. |
| R4 | §10 | `allocation(..., policy=None)`, `allocation_histories(..., regime=None, policy=None)`; `regime_blend` and `vol_target` policies. Closes Q6 (cash sleeve + vol target). |

## 21. Revision 4 — regime Monte Carlo scenarios (APPROVED 2026-12-10, with Spec 09)

Additive only (Spec 09 §10.3, Q14): with the default `scenarios="historical"` every result is bitwise unchanged.

| # | Section | Change |
|---|---|---|
| R1 | §4.1 | `ScenarioSet.kind` gains `"regime_mc"`: `M` one-session **simple** returns simulated by Spec 09 (FHS kernel, regime drawn from `q_{t+1|t}`, variance `σ²_{t+1|t}`), `n_obs` = complete-case sessions of the pools, `seed` recorded. |
| R2 | §4.1 | Scenarios stay **equally weighted**: the regime enters by sampling (`P(row) = q_k/|Z_k|` is realized by drawing the regime first), so no probability field is added and Mean-CVaR, ES risk budgeting and component ES consume it unchanged. |
| R3 | §10 | `optimization_inputs(..., scenarios="regime_mc")` (opt-in) calls `quant_os.api.stress.regime_mc_scenarios` with the PIT regime history; `n_paths` / `seed` reuse the existing `copula` arguments. No Phase 4/5 history is re-run with it. |
