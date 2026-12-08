# Spec 00 — Global Conventions

| Field | Value |
|---|---|
| Status | **APPROVED — 2026-12-07** · Rev 1 (§9) **APPROVED — 2026-12-07** · Rev 2 (§10) **APPROVED — 2026-12-08** |
| Scope | Every module in `src/quant_os/` |
| Precedence | Overrides any module spec that contradicts it, unless that spec explicitly states a reviewed exception |

---

## 1. Base currency

- **Base currency: USD.** All prices, returns, P&L and risk figures are expressed in USD unless a function explicitly takes a `currency` argument.
- Phase 0–1 universe is US-listed ETFs, so no FX conversion is needed.
- When a non-USD asset is added, its local-currency price is converted at the **same-timestamp** FX rate (WM/Reuters 4pm London or the vendor's close, documented in the data spec), giving an **unhedged** USD return:
  `r_USD = (1 + r_local) · (1 + r_FX) − 1` (simple returns), where `r_FX` is the return of USD per unit of local currency.
- Hedged returns are out of scope until a dedicated spec defines the hedge model.

## 2. Time and annualization

- **Trading days per year: `A = 252`.** Defined once as `quant_os.core.constants.TRADING_DAYS = 252`; never written as a literal elsewhere.
- Annualization rules (daily inputs):

| Quantity | Formula |
|---|---|
| Mean log return | `μ_ann = 252 · μ_daily` |
| Mean simple return (geometric) | `(1 + R_cum)^(252 / T) − 1` |
| Volatility | `σ_ann = σ_daily · √252` |
| Covariance | `Σ_ann = 252 · Σ_daily` |
| Sharpe ratio | `SR_ann = √252 · mean(r − r_f) / std(r − r_f)` |

- Arithmetic annualization of the mean simple return (`252 · mean(R)`) is **not** used for reporting; it may only appear inside an optimizer whose spec says so.
- Other frequencies: weekly = 52, monthly = 12, quarterly = 4. A series' frequency is carried in its metadata, never inferred from row counts.

## 3. Returns: log vs simple

Both are used, each where it is mathematically correct:

| Use | Return type | Reason |
|---|---|---|
| Storage (canonical form in DuckDB) | **log** `r_t = ln(P_t / P_{t−1})` | Additive over time; aggregation across periods is a sum |
| Time aggregation (daily → monthly, cumulative) | **log** | `r_{t,t+k} = Σ r` |
| Statistical models (HMM, copulas, regime features) | **log** | Closer to symmetric; additive |
| Portfolio aggregation across assets | **simple** `R_t = P_t / P_{t−1} − 1` | `R_p = wᵀR` holds only for simple returns |
| Covariance fed to optimizers | **simple** | Portfolio variance `wᵀΣw` is exact only for simple returns |
| Backtest P&L, wealth curves | **simple** | `W_t = W_{t−1} · (1 + R_{p,t})` |

- Conversion is explicit and centralized: `R = exp(r) − 1`, `r = ln(1 + R)`. Functions declare in their signature/docstring which type they accept; a typed wrapper (`LogReturns` / `SimpleReturns`) prevents mixing them silently.
- Prices are **total-return adjusted closes** (splits and dividends reinvested). Unadjusted prices are never used to compute returns.
- Returns are **decimals** (0.01 = 1%), never percent. Rates downloaded in percent (e.g. FRED yields) are divided by 100 at ingestion.
- **Risk-free rate:** 3-month T-bill (FRED `DTB3`), converted to a daily simple rate as `r_f,daily = (1 + y/100)^(1/252) − 1`, using the value published at or before `t` (see §5).

## 4. Calendar, holidays and missing data

### 4.1 Calendar
- Master calendar: **NYSE trading days** (holidays and weekends have **no row**; they are not zero-return days).
- Dates are `polars.Date` (no time zone). A row dated `t` means "as of the official close on `t`".
- If multiple exchange calendars are ever combined, the master calendar is the **NYSE** calendar and other markets are aligned to it per §4.2.

### 4.2 Missing prices
| Case | Treatment |
|---|---|
| Asset not yet listed (leading NaNs) | Keep as NaN. Never back-fill. |
| Asset delisted / data ends (trailing NaNs) | Keep as NaN. Asset leaves the eligible universe from that date. |
| Interior gap (market holiday in a foreign market, vendor glitch) | **Forward-fill price** for at most `MAX_FFILL_DAYS = 5` trading days; the resulting return over the gap is 0 on filled days and the full move on the first real print. Gaps longer than 5 days stay NaN and are logged in the data-quality report. |
| Returns | **Never** imputed with 0, mean, interpolation or model values. |

### 4.3 Eligibility in estimation windows
- An asset is eligible for an estimation window ending at `t` only if it has **≥ `MIN_COVERAGE = 0.95`** of non-NaN returns in that window **and** at least `MIN_OBS` observations (set by each risk spec; default 252).
- Covariance is estimated on the **complete-case** panel of eligible assets within the window. Pairwise-deletion covariances are forbidden (not guaranteed PSD).
- Series shorter than the required window raise a typed `InsufficientDataError`; they never silently return partial results.

### 4.4 Point-in-time and execution timing (no look-ahead)
- A decision taken at date `t` uses data up to and including the close of `t`.
- **Execution:** trades decided at `t` are filled at the **close of `t+1`** (conservative default; the backtest spec may add an open-of-`t+1` variant with explicit slippage).
- Macro data is keyed by its **release date** (vintage), not its reference period. A series released at `t` is first usable at `t+1`.

## 5. Numerical precision and stability

| Item | Convention |
|---|---|
| Float type | `float64` everywhere in computation. `float32` is forbidden in `src/`. |
| Equality in tests | `np.testing.assert_allclose(..., rtol=1e-9, atol=1e-12)` for deterministic identities; looser tolerances must be justified in the test. |
| Weights | Must satisfy `|Σw − 1| ≤ 1e-8` (fully invested) and bounds within `1e-8`. Weights with `|w| < 1e-6` are set to 0 and renormalized **only** at the final output stage. |
| PSD check | A covariance is valid if `min eigenvalue ≥ −1e-10 · max eigenvalue`. Small negative eigenvalues are clipped to 0 and the matrix re-symmetrized `Σ ← (Σ + Σᵀ)/2`; larger violations raise. |
| Variance floor | A series with sample variance `σ² ≤ VAR_FLOOR = 1e-14` (daily, decimals) is **degenerate** (zero-variance): correlation is undefined and inverse-variance weighting diverges. Modules must raise or exclude it explicitly, never silently. |
| Conditioning | Condition number `> 1e10` emits a `NumericalWarning`; inversions use `scipy.linalg.solve` / Cholesky, never `np.linalg.inv`. |
| Solvers | `cvxpy` problems record solver, status and tolerances; any status other than `optimal` raises `OptimizationError`. |
| Randomness | Every stochastic function takes a `seed` or `numpy.random.Generator`; no global RNG state. Default seed for examples/tests: `42`. |
| Display | 4 decimals for weights, 2 decimals in % for returns/vol in UI only; never round internally. |

## 6. Data shapes and naming

- **Storage (DuckDB/Parquet): long format** — `date | asset | field | value`.
- **Computation: wide format** — `T × N` numpy arrays with an accompanying ordered `dates` and `assets` index; asset order is preserved end to end.
- Column names: `snake_case`. Asset identifiers: vendor ticker upper-case (e.g. `SPY`).
- All constants of this spec live in `quant_os.core.constants` and are imported, never redefined.

## 7. Tests this spec implies

- `R ↔ r` round-trip conversion is exact to `1e-12` (hypothesis, random returns in `(−0.99, 10)`).
- Annualization helpers match the table in §2 on known inputs.
- Forward-fill stops after exactly 5 days; leading NaNs are never filled.
- Eligibility filter excludes an asset at 94% coverage and includes it at 95%.
- Changing any data after `t` does not change any output at `t` (look-ahead guard, reusable fixture).
- PSD repair clips tiny negatives and raises on large ones.

## 8. Decisions log

Open questions raised in the draft, resolved by the project owner on 2026-12-07:

| # | Question | Decision |
|---|---|---|
| 1 | Base currency | **USD** (§1) |
| 2 | Execution timing | **Close of `t+1`** (§4.4) |
| 3 | Missing-data thresholds | **`MAX_FFILL_DAYS = 5`, `MIN_COVERAGE = 0.95`** (§4.2, §4.3) |
| 4 | Return type for optimizer covariance | **Simple returns** (§3) |
| 5 | Phase 0 ETF universe | **SPY, TLT, GLD, EFA, VNQ** |

Any change to these decisions requires a new revision of this spec and re-approval.

## 9. Revision 1 — constants for risk estimation (APPROVED 2026-12-07)

Raised by Spec 02 (Q7). Minor revision: adds constants, changes no existing rule.

| # | Section | Change |
|---|---|---|
| R1 | §5 | New constant `VAR_FLOOR = 1e-14`: a series whose daily sample variance is `≤ VAR_FLOOR` is degenerate (constant); consumers raise or exclude it explicitly. |
| R2 | §4.3 | New constant `DEFAULT_COV_WINDOW = TRADING_DAYS` (252 sessions): default length of covariance estimation windows. `MIN_OBS` defaults to `⌈DEFAULT_COV_WINDOW · MIN_COVERAGE⌉` in Spec 02. |

Both live in `quant_os.core.constants`.

## 10. Revision 2 — weight finalization under constraints (APPROVED 2026-12-08)

Raised by Spec 06 (§5.7). Clarifies the §5 "Weights" rule; unconstrained outputs are unchanged.

| # | Section | Change |
|---|---|---|
| R1 | §5 | The clean-up "set `|w| < 1e-6` to 0 and renormalize" applies as written when the only constraints are long-only and full investment. When box, group or turnover constraints are present, plain renormalization can push a weight sitting at its upper bound above it. Then the clean-up is: (1) zero `|w_i| < 1e-6` unless `w_i` has a positive lower bound; (2) clip to `[l_i, u_i]`; (3) redistribute the residual `1 − Σw` proportionally among assets with slack in the needed direction; (4) verify every constraint within `1e-8`, else raise `OptimizationError`. Never a silent repair beyond step 3. |

> **Amendment APPROVED 2026-12-08** (Spec 06 Rev 1 R5): in step (3), when proportional redistribution would break a binding group or turnover limit, the residual is placed by the QP `min ‖w − x‖₂² s.t. w ∈ Ω, w_Z = 0` (`Z` = assets zeroed in step 1).
