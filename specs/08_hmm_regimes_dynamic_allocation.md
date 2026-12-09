# Spec 08 — Macro Regimes (PIT Features + Gaussian HMM), Regime-Conditional Moments & Dynamic Allocation Policies

| Field | Value |
|---|---|
| Status | **IMPLEMENTED — 2026-12-09** · APPROVED 2026-12-09 (decisions in §19) · **Rev 1 APPROVED 2026-12-09 (§20)** · together with Spec 03 Rev 3, Spec 06 Rev 3, Spec 07 Rev 2 (§18) |
| Packages | `quant_os.core.macro_pit` (additive: derived vintages), `quant_os.data` (additive loader), `quant_os.regimes` (features, HMM, labels, moments), `quant_os.optimizers` (additive: regime inputs, `regime_tilt` view, policies), `quant_os.viz.regimes`, `quant_os.api.regimes`, `scripts/run_regimes_phase4.py` |
| Depends on | Spec 00 (+ Rev 1–2), Spec 01/03 (+ Rev 1–2: vintages, visibility `κ(t)`, `late_release`, `is_lag_assumed`, staleness), Spec 02/04 (`estimation_window`, `Covariance`, `CovarianceSpec`, EWMA), Spec 06 (+ Rev 1–2: `OptimizationInputs`, `allocate`, `ConstraintSet`, `finalize_weights`, `ASSET_GROUPS`, drift), Spec 07 (+ Rev 1: `ReturnModel`, `SignalViewSpec`, Ω units, `risk_free_at`) |
| Delivery | **Phase 4, part 1 of 2** — roadmap items 1 ("Gaussian HMM … filtered probabilities only") and 2 ("Regime-conditional moments feeding the optimizers"), plus deferred items: Spec 03 R2 note (INDPRO rebasing), Spec 06 Q6 (cash sleeve + vol target), Spec 07 Q12 (regime-conditional prior). Items 3–4 (stress, regime-switching Monte Carlo) and Spec 05 Q9/Q10 (GARCH filtering, multi-day ES) go to **Spec 09** (preview §16). |
| References | Hamilton (1989) *A new approach to the economic analysis of nonstationary time series and the business cycle*, Econometrica 57; Baum, Petrie, Soules & Weiss (1970) *A maximization technique occurring in the statistical analysis of probabilistic functions of Markov chains*, AMS 41; Rabiner (1989) *A tutorial on hidden Markov models*, Proc. IEEE 77; Dempster, Laird & Rubin (1977) EM, JRSS-B 39; Ghahramani & Jordan (1994) *Supervised learning from incomplete data via an EM approach*, NIPS 6; Little & Rubin (2019) *Statistical Analysis with Missing Data* 3rd ed.; Särkkä & García-Fernández (2021) *Temporal parallelization of Bayesian smoothers*, IEEE TAC 66; Blelloch (1990) *Prefix sums and their applications*; Ang & Bekaert (2002) *International asset allocation with regime shifts*, RFS 15; Guidolin & Timmermann (2007) *Asset allocation under multivariate regime switching*, JEDC 31; Kritzman, Page & Turkington (2012) *Regime shifts: implications for dynamic strategies*, FAJ 68(3); Nystrup, Madsen & Lindström (2018) *Dynamic portfolio optimization across hidden market regimes*, Quant. Finance 18; Chauvet & Piger (2008) *A comparison of the real-time performance of business cycle dating methods*, JBES 26; Croushore (2011) *Frontiers of real-time data analysis*, JEL 49; Sahm (2019) *Direct stimulus payments to individuals*, Brookings; Stephens (2000) *Dealing with label switching in mixture models*, JRSS-B 62; Moreira & Muir (2017) *Volatility-managed portfolios*, JF 72; Harvey et al. (2018) *The impact of volatility targeting*, JPM 45(1); Schwarz (1978) BIC, Ann. Stat. 6 |

---

## 1. Purpose and scope

Phases 0–3 allocate with **unconditional** inputs: Σ from a trailing window, μ from an equilibrium prior. This spec makes the inputs **state-dependent, strictly point-in-time**:

1. **PIT macro/market features** from the 10 FRED/ALFRED series, built so that every transform (YoY, moving averages, Sahm gap) is **vintage-consistent**. This solves INDPRO's rebasing between vintages, the 2025 shutdown (`late_release`, Oct-2025 null observations), and backfilled history (`is_lag_assumed`) once, in `core`.
2. A **Gaussian hidden Markov model** fitted by EM on those features. Its output to the rest of the system is **filtered** probabilities `P(S_t | y_{1:t})` and the one-step **predicted** probabilities `P(S_{t+1} | y_{1:t})`, never smoothed ones. Missing features are marginalized exactly. States get a deterministic canonical labelling.
3. **Regime-conditional moments** of the 14 ETFs (μ_k, Σ_k, shrunk towards the unconditional estimate) and their **predictive mixture** under the predicted probabilities.
4. **Connection to Phase 3, additive only:** the mixture Σ as the covariance of any Spec 06 allocator and of the Spec 07 equilibrium prior (regime-conditional BL prior). A `regime_tilt` BL signal view whose confidence comes from the sampling error of the regime means. Two **dynamic policies**: a probability-weighted blend of per-regime portfolios, and the volatility-target / cash-sleeve overlay deferred by Spec 06 Q6.
5. A Plotly **diagnostic report**: PIT probability path vs hindsight paths, state profiles, transition dynamics, regime-conditional correlations (incl. stock–bond sign flips), and allocations with and without regime inputs.

**Non-goals (this spec):** historical/hypothetical stress, Monte Carlo, GARCH, multi-day ES, regime-weighted CVaR scenarios (Spec 09). Realized performance and Sharpe (Phase 5: this spec reports ex-ante quantities and turnover only). Leverage (the overlay only de-risks, `s ≤ 1`). Non-Gaussian emissions, HSMMs, time-varying transition probabilities, Markov-switching VARs (Q16). Nowcasting and non-FRED data.

## 2. Notation

| Symbol | Meaning |
|---|---|
| `t` | decision date (NYSE session); `κ(t) = t − 1 day` its knowledge date (Spec 03 §3.1) |
| `τ_1 < … < τ_n` | **regime dates**: last NYSE session of each month (plus `as_of` if it is not a month-end, §5.5) |
| `y_j ∈ ℝ^d` | feature vector at regime date `τ_j`, entries possibly NaN; `o_j ⊆ {1..d}` its observed coordinates |
| `K` | number of hidden states; `S_j ∈ {0..K−1}` |
| `A` | `K × K` transition matrix, `A_ab = P(S_{j+1}=b | S_j=a)`, rows sum to 1 |
| `π` | initial distribution |
| `m_k`, `V_k` | emission mean (`d`) and covariance (`d × d`, diagonal by default) of state `k` |
| `θ̂_t` | parameters fitted on `y_{1:j(t)}`, i.e. data known at `t` only |
| `p_{j|j}` | filtered probabilities `P(S_j | y_{1:j}; θ)` (`K`) |
| `q_{j+h|j}` | predicted probabilities `(Aᵀ)^h p_{j|j}` |
| `γ_{j|n}` | smoothed probabilities `P(S_j | y_{1:n}; θ)`, **internal to EM and hindsight diagnostics only** |
| `r_d` | daily simple returns of eligible assets at session `d` (`N'`) |
| `μ_k`, `Σ_k` | regime-`k` daily mean / covariance of simple returns; `μ_k^ex` excess of `r_f` |
| `Σ_0` | unconditional covariance on the same regime window |
| `Σ_mix`, `μ_mix` | predictive mixture moments (§7.4) |

## 3. Pipeline

```
ALFRED vintage rows (Spec 03)                 load_macro_rows(series, as_of=t)   ← NEW loader, realtime_end censored at κ(t)   §4.2
        │
        ├─ derive_vintages: YoY, MA3, Sahm gap → derived vintage tables (intervals = intersections)   §4.3
        ├─ long_panel(mode="realtime") per raw/derived series (Spec 03 §6.1 machinery, staleness)       §4.4
        └─ monthly sampling at τ_j: month-average (D series) / latest (W, M)                            §5
                         │
                         ▼
          FeatureMatrix  (n × d, NaN allowed, is_lag_assumed, age)          prefix-invariant in as_of     §5.6
                         │
          fit_hmm (EM, multi-start + warm start, missing marginalized)  on y_{1:j(t)}                   §6.3
          canonicalize labels (stress score)                                                            §6.4
          hmm_filter (prefix scan) → p_{j|j}, q_{j+1|j}, log-lik                                        §6.2
                         │
                         ▼
          RegimeState(t)  ── filtered in-sample path (weights) ──▶ regime_moments(returns ≤ t) → μ_k, Σ_k   §7
                         │                                         mixture(q_{·+1|·}) → Σ_mix, μ_mix
                         ▼
          RegimeContext ──▶ optimization_inputs(..., regime=RegimeSpec)                                 §8
                            ├─ cov = Σ_mix  → every Spec 06 allocator, Spec 07 prior Π = δΣ_mix w_eq
                            ├─ SignalViewSpec(signal="regime_tilt") → Spec 07 BL                          §8.3
                            └─ policies: regime_blend | vol_target overlay                               §9
```

Every function in `core`, `regimes` and `optimizers` is pure. Only `quant_os.data` and `quant_os.api` touch DuckDB.

## 4. Point-in-time macro transforms (`quant_os.core.macro_pit`, additive)

### 4.1 The problem, with production evidence

Spec 03 §3.4 forbids mixing vintages inside a transform. The production database (2026-12-07 build) shows why each case matters:

| Case | Evidence in `macro_observations` | Naive failure |
|---|---|---|
| **INDPRO rebasing** | Vintage 2025-11-24 moves Aug-2025 from 103.92 to 101.27. Vintage 2026-11-24 rewrites every month again (Dec-2025: 101.49 → 100.71). Spec 03 R2 note: up to 80 index points between first release and latest. | YoY on a `mode="realtime"` panel divides a new-base level by an old-base level → a spurious ±2–3 % "growth" around every rebase. |
| **Shutdown, late releases** (`late_release`, Spec 03 R6) | UNRATE Sep-2025 first visible 2025-11-20 (51 d). INDPRO Sep/Oct-2025 53–64 d. | None if visibility is respected. The risk is "fixing" the lag. Rule: ALFRED dates are authoritative; staleness grows; beyond `max_staleness_sessions` the cell is NaN (§6.5 marginalizes it). |
| **Missing observations** | CPIAUCSL and UNRATE **Oct-2025 are null rows** (FRED `"."`, published 2025-12-18 / 2025-12-16 together with Nov-2025). They are never collected. | YoY for **Oct-2026** needs Oct-2025 → undefined. CPI Oct-2026 (released 2026-11-10) is the latest CPI known at `as_of = 2026-12-09`, so **today's CPI-YoY feature is NaN**. Interpolating would invent a datum the BLS does not have. |
| **Backfilled history** (`is_lag_assumed`, Spec 03 §3.3 / Q4) | Pre-archive observations carry the earliest archived value (may embed revisions). Share inside 2005+: BAA10Y 41 %, T10Y2Y 40 %, NFCI 29 %, VIXCLS 26 %. Pre-2005 (HMM training): higher. | Silent hindsight in training data. Rule: propagate the flag and measure it (§5.6, report). |

### 4.2 Censored vintage rows — `load_macro_rows(series_ids, *, as_of)` (Spec 03 Rev 3, additive)

This returns every vintage row with `realtime_start ≤ κ(as_of)` (schema `VINTAGE_SCHEMA`, synthetic backfill rows included), **with `realtime_end` censored**:

```
realtime_end' = realtime_end   if realtime_end < κ(as_of)
              = OPEN (9999-12-31)  otherwise
```

A closing date after `κ(as_of)` would reveal that a revision happened later. That is look-ahead even though the row's value was visible. `visible_at` only compares `κ` with the interval, so Spec 03 outputs are unchanged. Interval arithmetic (§4.3) would leak without this censoring. `load_macro_vintage` stays as is.

### 4.3 Derived vintages — `derive_vintages(rows, transform) -> rows`

A transform `g` of one series uses lags `L = {0, ℓ_1, …, ℓ_m}` (months) and maps observations `(x_ref, x_{ref−ℓ_1}, …)` to a value. For each `ref`, the **derived vintage table** is

```
{ (ref, g(v_0, …, v_m), [max_i a_i, min_i b_i], OR_i f_i)  :  row_i of ref−ℓ_i with interval [a_i, b_i], flag f_i,
                                                              max_i a_i ≤ min_i b_i }
```

i.e. one derived row for every combination of source rows whose real-time intervals intersect, valid on the intersection.

**Proposition (tested, D1).** For every knowledge date `κ`: `visible_at(derive(R), κ) = g(visible_at(R, κ))`. The derived value visible at `κ` is `g` applied to the source values **all visible at that same `κ`**. That is exactly Spec 03 §3.4 vintage consistency, and every downstream tool (visibility, `mode="realtime" | "vintage"`, staleness, `is_lag_assumed`) works unchanged on derived series.

Consequences:

- **Rebase invariance (D2).** If a vintage multiplies all levels by `c`, any ratio `x_ref / x_{ref−12}` taken inside one vintage is unchanged. `ln(IP_ref / IP_{ref−12})` is computed **inside one vintage**, so INDPRO rebasing cannot leak into the feature.
- **Size.** For each `ref`, source intervals partition time (Spec 03 §5.4 non-overlap check). The intersections are a common refinement with at most `Σ_i |rows of ref−ℓ_i|` elements, linear in the number of rows, not a product. Implementation: successive polars joins on `ref − ℓ_i` filtered by interval overlap (no date loop). A loop over the `m ≤ 15` lags is allowed and commented.
- **Nulls.** `g` is **null-propagating** for point transforms (any null input → null). Window aggregates (§4.5) use an explicit minimum-count rule. Nothing is interpolated, back-filled or zero-filled (Spec 03 §7).
- **Flags.** `is_lag_assumed` is the OR of the inputs. A derived row built from a synthetic backfill row is flagged.

### 4.4 Session panel of a derived series

`long_panel(derived_rows, …, mode="realtime")` (existing `core.macro_pit`, Spec 03 §6.1) gives, at each session `s`, the derived value of the **latest reference period known at `κ(s)`**. A null latest value gives NaN, with no fallback to an older period (Spec 03 R4). Staleness limit of a derived series = the minimum `max_staleness_sessions` of its sources.

### 4.5 Transform catalogue

| Name | `g` | Lags | Null rule |
|---|---|---|---|
| `log_yoy` | `ln(x_ref) − ln(x_{ref−12})` | {0, 12} | strict (both non-null, both > 0) |
| `ma3` | `mean(x_ref, x_{ref−1}, x_{ref−2})` | {0,1,2} | anchor `x_ref` non-null **and** ≥ 2 of 3 non-null (`FEATURE_MIN_COUNT_SHARE = 2/3`, rounded up) |
| `sahm_gap` | `ma3_ref − min_{j=1..12} ma3_{ref−j}` | {0..14} | `ma3_ref` non-null and ≥ 8 of the 12 lagged `ma3` non-null |
| `level` | `x_ref` | {0} | strict |

Oct-2025 under these rules:

- `log_yoy(CPI)` and `log_yoy(INDPRO)`: null for Oct-2025 (CPI only, own value null) and for **Oct-2026** (lag null).
- `ma3(UNRATE)`: null for Oct-2025 (anchor null). Nov-2025 = mean(Sep, Nov), Dec-2025 = mean(Nov, Dec).
- `sahm_gap`: defined whenever ≥ 8 of 12 lagged `ma3` exist, so the single missing month never blanks the feature for 12 months.

## 5. Feature set `macro_market_v1` (`quant_os.regimes.features`)

### 5.1 Features (d = 8)

| # | Feature | Source (registry) | Construction at regime date `τ_j` | Economic role |
|---|---|---|---|---|
| 1 | `ip_yoy` | INDPRO (M, revised, rebased) | `log_yoy` derived vintages → realtime panel value at `τ_j` | growth |
| 2 | `unemp_gap` | UNRATE (M, revised) | `sahm_gap` derived vintages → realtime value at `τ_j` | labor slack / recession onset |
| 3 | `cpi_yoy` | CPIAUCSL (M, revised) | `log_yoy` derived vintages → realtime value at `τ_j` | inflation |
| 4 | `curve` | T10Y2Y (D) | mean over sessions `s` of month(τ_j), `s ≤ τ_j`, of realtime panel values | term structure |
| 5 | `rates_chg12` | DGS10 (D) | `curve`-style month average minus the same average 12 months earlier (feature history, §5.3) | rate shocks (2022) |
| 6 | `credit` | BAA10Y (D) | month average | credit risk |
| 7 | `ln_vix` | VIXCLS (D) | month average of `ln VIX` | equity volatility |
| 8 | `nfci` | NFCI (W, revised weekly) | realtime value at `τ_j` (latest week known at `κ(τ_j)`) | financial conditions |

**All 10 series are accounted for:**

- DTB3 gives the risk-free rate for excess returns in §7 (`load_risk_free`, realtime).
- DGS2 is **not** a feature: T10Y2Y ≈ DGS10 − DGS2 is checked to 1e-4 (Spec 03 §5.4), so adding DGS2 would make three nearly collinear inputs. It stays in the lake for the Spec 03 cross-check.

**ETF prices are not HMM features by default.** The data lake starts in 2005 (`HISTORY_START`), while the macro history starts in 1990. A model trained from 1991 must therefore get its "market" block from FRED market series (VIX, spreads, curve, rates), which cover 1990-2026 including the 1990-91 and 2001 recessions. Option `macro_market_v1+spy` (Q4) adds `spy_rvol = ln √(252·mean r²)` of SPY daily log returns over the month (`load_returns(as_of=τ_j)`, Spec 01 R4 recomputation). It is NaN before 2005 and marginalized there (§6.5). Its state parameters are then estimated on 2005+ only.

### 5.2 Daily series to monthly

A month average uses sessions `s ∈ month(τ_j), s ≤ τ_j` with a non-NaN realtime value, requiring at least `⌈½ · #sessions⌉`, else NaN. Every value averaged is visible at `κ(s) ≤ κ(τ_j)`. Registry `revised=false` for the daily series is asserted by a test. If FRED ever revises one, it must go through §4.3 instead of month averages of the realtime panel.

### 5.3 Feature history is a function of `as_of` only through truncation

`rates_chg12` at `τ_j` uses the month average at `τ_{j−12}`, a value already computed with data `≤ τ_{j−12}`. So it is a deterministic function of the feature history. No full-sample statistic enters a feature. **Standardization happens inside the fit** (§6.3), using training-window moments only.

### 5.4 Mode (Q5)

Default `mode="realtime"`: row `j` holds what a forecaster saw at `τ_j`, typically first or early releases. Train and inference then use **the same kind of data**. Option `"vintage"` uses the revised history known at `κ(t)` for all rows. The derived tables of §4.3 support it, with `long_panel(mode="vintage")`. It improves training data quality, but the model then filters a first release at `t` with parameters learnt on revised data, and past rows change with `as_of`.

### 5.5 Regime dates

`τ_j` = last NYSE session of each month from `REGIME_FEATURE_START = 1991-01-31` (12 months after the 1990 history start, for `log_yoy`; `sahm_gap` needs 15 and is NaN in Jan–Mar 1991, then marginalized) to `as_of`. If `as_of` is not a month-end, a final partial-month row is added at `τ_n = as_of`, with month averages over the sessions elapsed so far.

### 5.6 `FeatureMatrix` (frozen pydantic, read-only arrays)

`dates (n,)` datetime64[D], `columns (d,)`, `values (n × d)` float64 NaN allowed, `is_lag_assumed (n × d)` bool, `age_sessions (n × d)` int64, `ref_dates (n × d)` (monthly features), `mode`, `as_of`, `spec_label`.

Diagnostic properties:

- `missing_share` per column;
- `lag_assumed_share` per column, overall and inside the 2005+ window;
- `rows_all_missing`.

**Prefix invariance (F6).** In `mode="realtime"`, `build_features(as_of=t)` equals the first rows of `build_features(as_of=T)` for `t < T`, bitwise. The only exceptions are cells flagged `is_lag_assumed`, the channel accepted in Spec 03 R1. The partial-month row is excluded from the comparison.

## 6. Gaussian HMM (`quant_os.regimes.hmm`)

### 6.1 Model

```
S_1 ~ π,     P(S_{j+1} = b | S_j = a) = A_ab
y_j | S_j = k  ~  N(m_k, V_k)     (observed coordinates only, §6.5)
```

- Default `covariance_type="diag"`: `V_k = diag(v_k)`, so `2Kd + K(K−1) + (K−1)` free parameters (K=3, d=8 → 56).
- `"full"`: `V_k` unrestricted PSD (K=3, d=8 → 140; Q6).
- Estimation units are **standardized features** `ỹ = (y − c)/s`, with `c`, `s` the NaN-aware mean/std over the training rows. For diag and full emissions the filtered probabilities are invariant to any per-coordinate affine map with the parameters mapped accordingly (property H6). Standardization only affects initialization, the variance floor and numerics.

### 6.2 Filtering by prefix scan (vectorized, CLAUDE.md rule 2)

Emission likelihoods `b_j(k) = N(ỹ_{j,o_j}; m_{k,o_j}, V_{k,o_j o_j})`, computed as a `(n × K)` array in log space. With `B_j = diag(b_j)`:

```
α_1 = B_1 π,   α_j = B_j Aᵀ α_{j−1}       ⇒   α_j = M_j M_{j−1} ⋯ M_2 α_1,   M_j = B_j Aᵀ
p_{j|j} = α_j / 1ᵀα_j,       log L_j = log 1ᵀα_j
```

The recursion is a product of non-negative `K × K` matrices. **Prefix products are computed with a Hillis–Steele scan** (Blelloch 1990; Särkkä & García-Fernández 2021): `⌈log₂ n⌉` passes (≈ 9 for 420 months), each a batched `np.matmul` over all `j`. Each partial product is rescaled by its largest entry and the log scale is accumulated, so there is no underflow. Log-likelihood = log of the normalizer plus the accumulated log scales.

- The loop is over **doubling levels**, not dates. It is justified in a comment and satisfies rule 2.
- The backward pass (`β`, for EM and hindsight diagnostics) is the mirrored suffix scan.
- A plain sequential recursion exists **only in tests** as the oracle (H1, tolerance `1e-10`).

Prediction: `q_{j+h|j} = (Aᵀ)^h p_{j|j}` (`np.linalg.matrix_power`, `h` small).

### 6.3 Estimation — EM (Baum-Welch) with missing coordinates

E-step: smoothed `γ_{j|n}` and pairwise `ξ_j(a,b) ∝ α_{j}(a) A_ab b_{j+1}(b) β_{j+1}(b)` (vectorized over `j`) on the **training window only** (data known at `t`). Using smoothed quantities *inside* EM is standard and look-ahead free: they condition on `y_{1:n(t)}`, never on data after `t`. They never leave the fitting routine (§6.6).

M-step (MAP, diag):

```
A_ab  ∝ Σ_j ξ_j(a,b) + c_A                          c_A = HMM_TRANS_PSEUDOCOUNT = 1.0 (Dirichlet, no zero transitions)
π     = γ_{1|n}
m_k,i = Σ_j γ_jk 1[i∈o_j] ỹ_ji / Σ_j γ_jk 1[i∈o_j]
v_k,i = max( Σ_j γ_jk 1[i∈o_j] (ỹ_ji − m_k,i)² / Σ_j γ_jk 1[i∈o_j] ,  HMM_VAR_FLOOR = 1e-3 )
```

- With diagonal `V_k`, ignoring missing coordinates is the **exact** EM update under MAR.
- `"full"`: ECM with conditional expectations (Ghahramani & Jordan 1994). For each missing pattern (loop over distinct patterns, few, justified):
  - `ŷ_{jk} = ỹ` with `ỹ_mis ← m_mis + V_mo V_oo⁻¹(ỹ_o − m_o)`, conditional covariance `C_jk` on the missing block;
  - `m_k = Σγ ŷ / Σγ`, `V_k = Σγ[(ŷ − m_k)(ŷ − m_k)ᵀ + C_jk]/Σγ`;
  - eigenvalue floor `HMM_VAR_FLOOR`.
- Convergence: relative change in log-likelihood `< HMM_TOL = 1e-6` or `HMM_MAX_ITER = 500`. EM iterations are non-temporal loops (justified). The log-likelihood is monotone non-decreasing up to `1e-8` relative (H8). Non-convergence → `ConvergenceWarning` recorded, never silent.
- **Multi-start.** `n_init = HMM_N_INIT = 5` random starts (`Generator(seed + i)`):
  - means = `K` distinct complete rows sampled from the training set;
  - `v = 1`;
  - `A = 0.9 I + 0.1/K`.
  
  Plus a **warm start** from the canonicalized `θ̂` of the previous regime date, when it exists. Highest log-likelihood wins, ties broken by the lowest start index (deterministic).
- **Training window:** expanding from `REGIME_FEATURE_START` (Q7). Minimum `HMM_MIN_TRAIN = 120` rows (10 years) with at least `⌈0.8 d⌉` observed features, else `InsufficientDataError`. First possible regime date ≈ 2001-01, before the first allocation date (2006-01).
- **Refit cadence:** every regime date (`refit="monthly"`, default) or `"annual"` (January refit, monthly filtering with fixed `θ̂`). Both are PIT.
- **Model size diagnostics:** `BIC = −2 log L + p ln n_obs` and AIC for `K ∈ {2, 3, 4}` at `as_of` in the report. `K` itself is fixed by the spec (Q6). Choosing `K` per date by BIC would add a discrete source of instability.

### 6.4 Canonical labelling (label switching)

EM states are exchangeable. Each fit is relabelled by a **stress score** on standardized means:

```
z_k = w_sᵀ m_k ,   w_s = (+ln_vix, +credit, +nfci, +unemp_gap, −ip_yoy) / 5 ,  0 on other features
```

States are sorted by ascending `z_k`. State `0` is the calmest and state `K−1` the most stressed. Ties within `1e-9` are broken by the `ln_vix` mean. Display names for `K = 3` are `calm`, `intermediate`, `stress`, as ordering labels only (no economic claim is enforced).

Continuity diagnostic: Hungarian matching (`scipy.optimize.linear_sum_assignment` on mean distances) between consecutive fits. A disagreement with the canonical order is recorded as `label_flip` and plotted. It never re-orders the output, because the canonical rule is the contract.

### 6.5 Missing data in filtering (exact marginalization)

A Gaussian density marginalizes to the observed sub-vector:

- `b_j(k)` uses only `o_j`;
- if `o_j = ∅` then `b_j ≡ 1`, so the step is a pure prediction, `p_{j|j} = Aᵀ p_{j−1|j−1}` (H5).

This handles:

- Oct-2026 CPI-YoY and today's NaN (§4.1);
- stale cells (`age > max_staleness`);
- `sahm_gap` in early 1991;
- `spy_rvol` before 2005.

Zero-filling or carrying forward would be imputation: forbidden, and a test (H5b) shows they give different probabilities.

### 6.6 Filtered vs smoothed — the outward contract

| Quantity | Conditioning | May feed a decision at `t`? | Where |
|---|---|---|---|
| `p_{t|t}`, `q_{t+1|t}` from `θ̂_t` | `y_{1:t}` | **yes**, the only regime signal | `RegimeState.filtered`, `.predicted` |
| **PIT path** `{p_{τ_j|τ_j}(θ̂_{τ_j})}` | each row on its own data and own fit | yes (history of past decisions) | `RegimeHistory` |
| in-sample filtered path `{p_{j|j}(θ̂_t)}, j ≤ t` | `y_{1:j}` and `θ̂_t` (data `≤ t`) | only as **weights for moment estimation at `t`** (§7.2) | `RegimeState.filtered_path` |
| smoothed path `{γ_{j|n}(θ̂_t)}` | `y_{1:t}` incl. data after `τ_j` | **never** | report only, labelled "hindsight" |

The contrast between the PIT path and the smoothed path at `as_of` is plotted. Their gap measures how much hindsight a smoothed backtest would have bought.

### 6.7 Containers

- **`HMMParams`**: `means (K×d)`, `covars (K×d | K×d×d)`, `transmat (K×K)`, `startprob (K)`, `center (d)`, `scale (d)`, `loglik`, `n_iter`, `converged`, `n_obs`, `bic`, `aic`, `stress_scores (K)`, `covariance_type`, `seed`, `start_index`.
- **`RegimeState`**: `as_of`, `params`, `features` (FeatureMatrix), `filtered (K)`, `predicted (K)`, `horizon`, `filtered_path (n×K)`, `observed_mask_t (d)`, `label_flip: bool`, `expected_durations (K) = 1/(1 − A_kk)` (months), `stationary (K)`, `label`.
- **`RegimeHistory`**: `dates (J)`, `filtered (J×K)`, `predicted (J×K)`, `loglik (J)`, `label_flips (J)`, `n_iter (J)`, `frame()`.

## 7. Regime-conditional moments (`quant_os.regimes.moments`)

### 7.1 Regime window

Spec 00 §4.3 needs ≥ 95 % coverage. An expanding window back to 2005 would exclude HYG, EMB and DBC (listed 2006–07) for years. Rule:

- **eligible set** = `cov.assets` of the Spec 06 252-session window at `t` (unchanged Σ-only rule);
- **regime window** = sessions `[max(first valid session of each eligible asset), t]`, optionally capped to the last `L` sessions (`window="expanding"` default, or an int, Q10). The window is complete-case **by construction**, so the 95 % rule holds. It starts in late 2007 when all 14 assets are eligible; with `REGIME_MIN_OBS = 756` sessions the **first regime-conditional decision is the 2010-12 month-end** (Rev 1 R2). The window still contains the GFC, 2020 and 2022 as estimation data.
- minimum length `REGIME_MIN_OBS = 756` sessions, else `InsufficientDataError` (then `optimization_inputs` falls back, §8.1).

### 7.2 Weights

Each session `d` gets the in-sample filtered probability of its month under the current fit:

```
w_{d,k} = p_{j(d)|j(d)}(k; θ̂_t)        j(d) = regime date of d's month  (the partial row τ_n for the current month)
```

This conditions on data `≤ τ_{j(d)} ≤ t`, so there is no look-ahead. It uses filtered, not smoothed, weights (roadmap item 1, Q13).

```
n_k = Σ_d w_{d,k},   n_eff,k = n_k² / Σ_d w_{d,k}²        Σ_k n_k = n (property M1)
```

### 7.3 Per-regime estimates with conjugate shrinkage

```
μ̂_k = Σ_d w_{d,k} r_d / n_k
Ŝ_k = Σ_d w_{d,k} (r_d − μ̂_k)(r_d − μ̂_k)ᵀ / (n_k − Σ_d w_{d,k}²/n_k)          (reliability-weighted, unbiased)
Σ_k = (ν_0 Σ_0 + n_eff,k Ŝ_k) / (ν_0 + n_eff,k)                                  (normal–inverse-Wishart posterior mean)
μ_k = (κ_0 μ_0 + n_eff,k μ̂_k) / (κ_0 + n_eff,k)
```

- `Σ_0` and `μ_0` are the unweighted sample covariance and mean on the same window.
- `ν_0 = κ_0 = REGIME_PRIOR_OBS = 126` sessions (Q10).
- `μ^ex` is the same construction on `r_d − r_f,d`, with `r_f,d` from `load_risk_free` (realtime, known at `d`).
- Every `Σ_k` is PSD, as a convex combination of PSD matrices. It passes `ensure_psd` (Spec 00 §5).

**`K = 1` consistency (M1):** `w ≡ 1` ⇒ `Ŝ_1 = Σ_0` ⇒ `Σ_1 = Σ_0` and `Σ_mix = Σ_0`. Every allocator then reproduces its unconditional result on the regime window.

Illustrative magnitudes: a 15-month stress spell gives `n_eff ≈ 300` sessions, so the shrinkage weight on `Σ_0` is `126/426 ≈ 30 %`.

### 7.4 Predictive mixture (one-month horizon)

With `q = q_{t+1|t}` (Q8):

```
μ_mix = Σ_k q_k μ_k
Σ_mix = Σ_k q_k Σ_k + Σ_k q_k (μ_k − μ_mix)(μ_k − μ_mix)ᵀ           (law of total covariance)
```

This is the daily predictive distribution under the assumption that the regime is constant within the coming month, which is the rebalancing period. The between-regime term is tiny for daily means, but it is kept for exactness. One-hot `q` ⇒ `Σ_mix = Σ_k` (M3).

### 7.5 `RegimeMoments` (frozen pydantic)

`as_of`, `assets (N')`, `window (start, end, n)`, `weights_summary` (n_k, n_eff,k), `mu (K×N')`, `mu_excess (K×N')`, `cov (K×N'×N')`, `cov_uncond`, `mu_uncond`, `q (K)`, `mu_mix`, `mu_excess_mix`, `cov_mix`, `prior_obs`, `label`.

Derived diagnostics:

- regime correlations, including **stock–bond correlation per regime** (SPY–IEF, SPY–TLT);
- regime vols;
- `‖Σ_k − Σ_0‖_F / ‖Σ_0‖_F`.

## 8. Feeding Phase 3 (additive contract changes)

### 8.1 Regime covariance into every allocator — Spec 06 Rev 3

| # | Spec 06 section | Change | Compatibility |
|---|---|---|---|
| R1 | §4.1 | `OptimizationInputs.regime: RegimeContext \| None = None`. `RegimeContext = (state: RegimeState, moments: RegimeMoments, cov_mode)`. When set with `cov_mode="mixture"`: `inputs.cov` is a `Covariance` with `matrix = Σ_mix`, `estimator = "regime_mixture[hmm3,diag,realtime,nu0=126]"`, `n_obs` = regime window length. The validator checks `regime.moments.assets == cov.assets` and `cov.matrix == Σ_mix` bitwise. | default `None` ⇒ every Spec 06/07 call bitwise unchanged |
| R2 | §10 | `optimization_inputs(..., regime: RegimeSpec \| None = None, regime_cov: Literal["mixture", "none"] = "mixture")`. With `"none"` the context is attached for diagnostics, policies and views, but Σ stays the Spec 06 window estimate. If the regime model cannot be fitted at `t` (`InsufficientDataError`): `regime_required=True` (default) raises, `False` falls back to the unconditional Σ with `excluded`-style reason `"regime_unavailable"` recorded in `params`. | additive |
| R3 | §4.4 | `AllocationResult.params["regime"]` = label. `extras["regime_filtered"]`, `extras["regime_predicted"]` hold `K`-vectors (and `extras["vt_scale"]`, §9.2). | additive |
| R4 | §10 | `allocation_histories(..., regime=None, policy=None)`. The regime state and moments are built **once per date**, shared by every spec × preset (Rev 1 R7 pattern). The warm start chains `θ̂` across dates. | additive |

Because `ReturnModel` is built on `inputs.cov`, **the Spec 07 equilibrium prior automatically becomes regime-conditional**: `Π_t = δ Σ_mix w_eq`, with no change to `black_litterman`. This closes Spec 07 Q12 ("regime-conditional prior is a Phase 4 candidate"):

- MV(Π) on `Σ_mix` with `γ = δ`, `cov_source="prior"`: the result is still `w_eq` (Spec 07 E1). Regime information moves the *risk-based* allocations and the BL posterior when views exist, not the no-view equilibrium portfolio. Tested (C3) and stated in the report.
- With `delta="target_sharpe"` (Spec 07 §5.3), Π scales with `σ_eq(Σ_mix)`: a stress regime raises implied premia, the classic "required return rises with risk".

### 8.2 Regime-weighted ex-ante risk

`AllocationResult.ex_ante.vol_*` is computed on `inputs.cov`, so it reports the regime-mixture risk whenever R1 is active. ES fields stay historical (Spec 05 §8.2). Regime-weighted scenario ES is Spec 09.

### 8.3 `regime_tilt` signal view — Spec 07 Rev 2

`SignalViewSpec.signal` gains `"regime_tilt"`. It produces **absolute views on the four asset groups** `G ∈ {equity, govt, credit, real_assets}` (`ASSET_GROUPS`, Spec 06), with `equilibrium`-weighted legs over eligible members (Spec 07 §6.3 renormalization):

```
q_G (daily)  = p_G μ_mix^ex                                           (regime-mixture excess mean of the group portfolio)
Var(p_G μ_mix^ex) ≈ s_G² = Σ_k q_k² · p_G Σ_k p_Gᵀ / (n_eff,k + κ_0)    (independent per-regime estimates)
ω_G (daily, Σ units, Spec 07 §6.4) = 252 · s_G² · c_ω                    c_ω = confidence scale, default 1
```

The view's uncertainty is the **sampling error of the regime mean**, so BL discounts noisy regime means automatically. Implied Idzorek-equivalent confidence `C = τ pΣpᵀ / (τ pΣpᵀ + ω)`, with `τ = 0.05`:

- calm regime, `n_eff ≈ 2000`: `ω ≈ 0.12 pΣpᵀ`, so `C ≈ 30 %`;
- stress regime, `n_eff ≈ 300`: `C ≈ 8 %`.

Inactive reasons: `"regime_unavailable"`, `"leg_ineligible"`, `"degenerate_view_portfolio"`. These are illustrative tilts, exercised but not evaluated for performance (Phase 5).

Caveat (documented): the same returns inform `Σ_0` and the views. The double use is mild because views act on means and `Σ` on second moments, but it is stated.

## 9. Dynamic allocation policies (`quant_os.optimizers.policies`)

`PolicySpec` (discriminated union, optional argument of `allocation` / `allocation_histories`). It wraps any `OptimizerSpec`.

### 9.1 `RegimeBlendPolicy(kind="regime_blend")`

```
w^(k) = allocate(inputs_k, spec, constraints)       inputs_k = inputs with cov = Σ_k (and ReturnModel on Σ_k if spec needs returns)
w     = Σ_k q_k w^(k)        →  finalize_weights (Spec 00 Rev 2)
```

**Proposition (P1).** Every Spec 06 constraint is convex: box, group and turnover `½‖w − w̃‖₁ ≤ c` all define convex sets. So `w ∈ 𝒲` whenever each `w^(k) ∈ 𝒲`. The blend is feasible by construction, with no projection, and is tested with hypothesis over random `q` and presets.

Note: blending ERC portfolios is not the ERC portfolio of `Σ_mix`. The two policies answer different questions ("diversify across regime-optimal portfolios" vs "optimize against the predictive mixture") and the report compares them. If any `w^(k)` is infeasible → `InfeasibleConstraintsError` with the regime index. The loop over `K ≤ 4` states is justified.

### 9.2 `VolTargetOverlay(kind="vol_target")` — Spec 06 Q6 deferral

For a risky allocation `w` (any result, any policy), a cash asset `c` (default `SHY`, the only cash-like asset; `BIL` was rejected in Spec 03 Q5) and forecast covariance `Σ_f`:

- `Σ_f = Σ_mix` if a regime context exists;
- otherwise EWMA with `h = DEFAULT_EWMA_HALF_LIFE = 63` (Spec 04).

```
w(s) = s·w + (1 − s)·e_c,     σ²(s) = s²a + 2s(1−s)b + (1−s)²e      a = wᵀΣ_f w, b = wᵀΣ_f e_c, e = Σ_f,cc
```

`σ²(s)` is a convex quadratic (leading coefficient `(w − e_c)ᵀΣ_f(w − e_c) ≥ 0`).

- If `σ(1) ≤ σ*`, then `s = 1`: no leverage, ever.
- Otherwise, since `σ(0) = σ_c < σ*`, there is a **unique root** in `(0, 1)`, solved in closed form. Then `s = clip(root, s_min, 1)`.

Parameters (Q12): `σ* = VT_TARGET_VOL = 0.08` annualized, `s_min = VT_MIN_SCALE = 0.25`.

Constraints:

- **Policy limits apply to the risky sleeve.** The overlay's own `ConstraintSet` raises the cash asset's box and its groups' caps by `(1 − s)`. This is reported as `overlay_cash_relief`, never silently.
- **Turnover:**
  - the risky allocation is solved without a turnover cap;
  - the cap of the preset applies to the **total** portfolio;
  - `s` moves toward `s_prev` to the nearest value satisfying it (turnover is convex piecewise-linear in `s`: bisection, ≤ 60 iterations, non-temporal);
  - if no `s ∈ [s_min, 1]` satisfies it, the Spec 06 projection runs on the total, with `projection_distance` and `turnover_cap_relaxed` reported.
- Reported in `extras`: `vt_scale = s`, `vt_sigma_forecast = σ(1)`, `vt_sigma_final = σ(s)`.

Properties tested:

- `σ(s) = σ*` to `1e-10` when interior;
- `s = 1` when `σ(1) ≤ σ*`;
- `s` non-increasing in `σ(1)` and non-decreasing in `σ*`;
- `regime=None` and no overlay ⇒ Phase 3 bitwise.

## 10. Edge cases

| # | Case | Behaviour |
|---|---|---|
| E1 | Feature row entirely NaN (e.g. early 1991 before all lags) | Pure prediction step (§6.5). Rows before the first row with ≥ 1 observed feature are dropped from the training window (leading rows only, no interior deletion). |
| E2 | Fewer than `HMM_MIN_TRAIN` valid rows at `t` | `InsufficientDataError("regime model needs ≥ 120 monthly rows")`. `optimization_inputs` per R2. |
| E3 | Constant feature in training window (zero variance) | NaN-aware std `≤ 1e-12` ⇒ feature dropped from that fit with a warning, recorded in `RegimeState`. Never divided by zero. |
| E4 | Collinear features (e.g. future `+DGS2`) | Diag: harmless (variance floor). Full: eigenvalue floor; condition number `> 1e10` emits `NumericalWarning` (Spec 00 §5). |
| E5 | State collapses (`n_k < d + 1` effective rows) | Variance floor prevents a likelihood singularity. Fit flagged `degenerate_state`. Report shows it. Moments use shrinkage (`n_eff → 0` ⇒ `Σ_k → Σ_0`, never NaN). |
| E6 | EM not converged in `HMM_MAX_ITER` | Best iterate kept, `converged=False`, `ConvergenceWarning`. Allowed. Counted in the history. |
| E7 | `K = 1` | Valid: `p ≡ 1`, `Σ_mix = Σ_0` (M1). Used as the no-regime control in tests. |
| E8 | Label flip between consecutive fits | Output follows the canonical order (§6.4); `label_flip=True` recorded; no re-ordering. |
| E9 | Latest derived observation null (CPI-YoY Oct-2026, base Oct-2025 null) | The Spec 03 panel skips a null latest observation and carries the previous reference period (Sep-2026 YoY) with its true age; NaN only once that age exceeds the staleness limit, then marginalized (Rev 1 R1). At `as_of` 2026-12-09 `cpi_yoy` = Sep-2026 YoY, age 38 sessions. `observed_mask_t` and the report show values and ages. |
| E10 | `late_release` during the 2025 shutdown | Visibility authoritative (Spec 03 R6); cell carried until staleness, then NaN ⇒ marginalized. Never "re-timed". |
| E11 | `is_lag_assumed` cells in training | Used (Spec 03 Q4), flagged, share reported per fit. A test proves they are the only cells that can differ between `as_of` truncations (F6). |
| E12 | INDPRO rebase between `t` and `T` | `ip_yoy` unchanged beyond genuine revisions of growth (D2). The naive panel-level YoY counterexample is a test. |
| E13 | Regime window `< REGIME_MIN_OBS` | `InsufficientDataError`; fallback per R2. |
| E14 | `N' = 1` | Moments scalar; mixture defined; vol overlay with `c` the only asset ⇒ `s` irrelevant, `w = [1]`. Blend trivially `[1]`. |
| E15 | Cash asset `c` ineligible or absent | `VolTargetOverlay` → `ConfigurationError("vol target needs an eligible cash asset")`. |
| E16 | `σ_c ≥ σ*` (cash riskier than target) | `s = s_min`, `NumericalWarning("target below cash volatility")`. |
| E17 | Column / feature permutation | Assets: exact equivariance (canonical sort, Spec 06). Features: probabilities invariant (H6/H7); canonical stress weights follow names, not positions. |
| E18 | NaN/inf in returns inside the regime window | Impossible by construction (complete-case window). Any residual → `ValueError` at validation. |
| E19 | `as_of` mid-month | Partial-month row (§5.5) used for filtering and as `j(d)` for the current month's weights. Month-end decision dates are unaffected. |

## 11. Public API

```python
# quant_os.core.macro_pit  (pure, additive)
derive_vintages(rows: pl.DataFrame, transform: TransformSpec) -> pl.DataFrame          # §4.3; VINTAGE_SCHEMA in and out
censor_realtime_end(rows, *, as_of) -> pl.DataFrame                                    # §4.2

# quant_os.data  (I/O, additive — Spec 03 Rev 3)
load_macro_rows(series_ids, *, as_of, settings=None) -> pl.DataFrame                   # censored vintage rows incl. synthetic

# quant_os.regimes  (pure)
build_features(rows_by_series, calendar, spec: FeatureSetSpec, *, as_of, mode, returns=None) -> FeatureMatrix
fit_hmm(x: FeatureMatrix, spec: HMMSpec, *, warm_start: HMMParams | None = None) -> HMMParams
hmm_filter(x, params) -> FilterResult                    # filtered (n×K), predicted (n×K), loglik (n)
hmm_smoother(x, params) -> FloatArray                    # (n×K) hindsight diagnostic; never consumed by optimizers
canonicalize(params, feature_names, stress_weights=STRESS_WEIGHTS) -> HMMParams
regime_state(x, spec, *, warm_start=None) -> RegimeState
regime_moments(window: EstimationWindow, rf: FloatArray, weights: FloatArray, q: FloatArray,
               spec: RegimeMomentsSpec) -> RegimeMoments
mixture_moments(mu: FloatArray, cov: FloatArray, q: FloatArray) -> tuple[FloatArray, FloatArray]

# quant_os.optimizers  (pure, additive)
regime_blend(inputs, spec: OptimizerSpec, constraints, policy: RegimeBlendPolicy) -> AllocationResult
vol_target_overlay(result: AllocationResult, cov_f: Covariance, policy: VolTargetOverlay,
                   constraints, w_prev=None) -> AllocationResult
# SignalViewSpec(signal="regime_tilt") resolved in views.regime_tilt_view(moments, w_eq, eligible, spec)

# quant_os.api.regimes  (I/O at the edge)
regime_features(as_of, spec: RegimeSpec = RegimeSpec(), *, settings=None) -> FeatureMatrix
regime(as_of, spec=RegimeSpec(), *, settings=None) -> RegimeState
regime_history(start, end, spec=RegimeSpec(), *, settings=None) -> RegimeHistory       # PIT path: refit per date
regime_context(assets, as_of, spec=RegimeSpec(), *, settings=None) -> RegimeContext
# quant_os.api.allocation: optimization_inputs(..., regime=None, regime_cov="mixture", regime_required=True)
#                          allocation(..., policy=None);  allocation_histories(..., regime=None, policy=None)
```

**Configuration (frozen pydantic):**

```python
class FeatureSetSpec: name: Literal["macro_market_v1", "macro_market_v1+spy"] = "macro_market_v1"
                      mode: Literal["realtime", "vintage"] = "realtime"
class HMMSpec:        n_states: int = 3; covariance_type: Literal["diag", "full"] = "diag"
                      window: Literal["expanding"] | int = "expanding"; min_train: int = HMM_MIN_TRAIN
                      refit: Literal["monthly", "annual"] = "monthly"; n_init: int = HMM_N_INIT
                      max_iter: int = HMM_MAX_ITER; tol: float = HMM_TOL; var_floor: float = HMM_VAR_FLOOR
                      trans_pseudocount: float = HMM_TRANS_PSEUDOCOUNT; seed: int = DEFAULT_SEED
class RegimeMomentsSpec: window: Literal["expanding"] | int = "expanding"; prior_obs: float = REGIME_PRIOR_OBS
                      min_obs: int = REGIME_MIN_OBS
class RegimeSpec:     features: FeatureSetSpec; hmm: HMMSpec; moments: RegimeMomentsSpec; horizon: int = 1
class RegimeBlendPolicy: kind: Literal["regime_blend"] = "regime_blend"
class VolTargetOverlay:  kind: Literal["vol_target"] = "vol_target"; target_vol: float = VT_TARGET_VOL
                      min_scale: float = VT_MIN_SCALE; cash_asset: str = "SHY"
                      forecast: Literal["regime_mixture", "ewma"] = "regime_mixture"
```

**New constants** (`quant_os.core.constants`, Spec 08 section): `REGIME_FEATURE_START = date(1991, 1, 31)`, `FEATURE_MIN_COUNT_SHARE = 2/3`, `HMM_N_STATES = 3`, `HMM_MIN_TRAIN = 120`, `HMM_N_INIT = 5`, `HMM_MAX_ITER = 500`, `HMM_TOL = 1e-6`, `HMM_VAR_FLOOR = 1e-3`, `HMM_TRANS_PSEUDOCOUNT = 1.0`, `REGIME_PRIOR_OBS = 126`, `REGIME_MIN_OBS = 3 * TRADING_DAYS`, `VT_TARGET_VOL = 0.08`, `VT_MIN_SCALE = 0.25`, `STRESS_WEIGHTS` (mapping, §6.4).

**New errors/warnings:** `ConvergenceWarning(QuantOSWarning)`. `InsufficientDataError` and `ConfigurationError` are reused.

**Units:** features in native scaled units (decimals for rates/spreads, Spec 00 §3), standardized only inside the fit. Moments daily simple. Probabilities are dimensionless. Durations in months. All `float64`.

## 12. Diagnostic report (`quant_os.viz.regimes`, `scripts/run_regimes_phase4.py`)

### 12.1 Runs

- **`as_of` fit:** `K ∈ {2,3,4}` × `{diag, full}` with BIC/AIC table; default model in detail.
- **PIT history:** month-ends 2005-01 → `as_of`, refit monthly (default) and annual (Rev 1 R3).
- **Allocations** (month-ends 2008-01 → `as_of`; regime variants start at 2010-12, when the regime window reaches `REGIME_MIN_OBS`, Rev 1 R2), presets `long_only` / `policy`:
  - ERC, HRP, GMV, MV(BL equilibrium);
  - each with (a) unconditional Σ (Phase 3), (b) `Σ_mix`, (c) `regime_blend`, (d) (b) + vol-target overlay.

Runtime estimate: one EM on ≤ 430 rows with 6 starts ≈ 1–3 s. About 310 dates gives ≈ 10–15 min, plus the allocation solves (Phase 3 report ≈ 3 min). Cached per date and shared across specs and presets.

### 12.2 Figures (pure: data in, `go.Figure` out)

| Function | Shows | Question |
|---|---|---|
| `regime_probability_figure(history, state)` | Stacked PIT filtered probabilities over time. Overlays: in-sample filtered and **smoothed (hindsight, dashed)** at `as_of`; NBER recession shading (static public list, visual only, never a model input) | Does the model flag stress in real time, and how much would hindsight have "improved" it? |
| `state_profile_figure(params)` | Heatmap of standardized state means `m_k` (± `√v_k`) per feature; stress scores; expected durations | What does each state mean economically? |
| `transition_figure(params, history)` | Transition matrix heatmap; diagonal over time (persistence stability); label flips | Are regimes persistent and stable across refits? |
| `feature_quality_figure(features)` | Per feature and year: share missing, share `is_lag_assumed`; markers at Oct-2025 / Oct-2026 and the 2025 late releases; INDPRO `ip_yoy` naive vs vintage-consistent | Where does the model see real data vs. backfills and gaps? |
| `regime_correlation_figure(moments)` | Correlation heatmaps calm vs stress; SPY–IEF / SPY–TLT correlation per regime and over time | Does the stock–bond hedge flip sign across regimes (2022)? |
| `regime_moments_figure(moments)` | Per-asset vol per regime vs unconditional; `n_eff,k`; shrinkage weights | How different are the regimes, and how much does shrinkage pull them in? |
| `regime_allocation_figure(histories)` | Weights (a)–(d) over time; SHY weight; effective bets; turnover; ex-ante vol; `vt_scale` | What does regime information change in the portfolios, and at what turnover cost? |

### 12.3 Outputs

```
uv run python scripts/run_regimes_phase4.py --as-of 2026-12-07 --out reports/
```

- `reports/regimes_phase4.html` (self-contained);
- `reports/regime_history.csv` (date, state, filtered, predicted, loglik, label_flip, n_iter, converged);
- `reports/regime_features.csv` (date, feature, value, is_lag_assumed, age);
- `reports/regime_moments_asof.csv`;
- `reports/regime_allocations.csv` (Spec 06 `AllocationHistory.frame()` schema + `vt_scale`).

Stdout prints:

- the state profile;
- `K`-selection table;
- share of months in each state (PIT vs smoothed);
- mean PIT–smoothed probability gap;
- median SHY weight / turnover / ex-ante vol per variant.

No realized performance (Phase 5).

## 13. Tests

### 13.1 HMM core (`tests/math_properties/test_hmm.py`, hypothesis where marked)

| # | Property |
|---|---|
| H1 | Prefix-scan filter = sequential oracle (filtered, predicted, log-lik) to `1e-10`, random `θ`, `K ∈ {1..4}`, `n ∈ {1, 2, 3, 257, 1000}`. Same for the suffix scan vs the backward oracle. |
| H2 | (hypothesis) `p_{j|j}`, `q`, `γ` are on the simplex (`≥ 0`, sum 1 to `1e-12`). |
| H3 | **Truncation invariance (core anti-look-ahead):** for fixed `θ`, filtered `p_{1:s}` on `y_{1:n}` equals filtered on `y_{1:s}` for every `s < n` (`1e-12`). **Smoothed fails it:** a constructed example asserts `γ_{s|n} ≠ γ_{s|s}`. This documents why smoothed output is banned. |
| H4 | Perturbation: replacing `y_{s+1:n}` with arbitrary values (incl. NaN) leaves `p_{1:s}` unchanged (hypothesis). |
| H5 | Missing: all-NaN row ⇒ `p_{j|j} = Aᵀp_{j−1|j−1}` exactly. Partially missing = filter run on the reduced-dimension model for that row. H5b: zero-fill and carry-forward give different probabilities (counterexample). |
| H6 | Affine invariance: per-feature `y → Dy + c` (diag, `D > 0`; full: any invertible `D`) with parameters mapped ⇒ identical filtered probabilities (`1e-10`). EM from a matched start converges to mapped parameters. |
| H7 | State permutation: permuting `θ` permutes probabilities. After `canonicalize`, output is invariant to the EM start's labelling. |
| H8 | EM: log-likelihood non-decreasing (`1e-8` rel.). Recovery on simulated 3-state data (`d = 4`, `n = 2000`, seed 42): `max|m̂ − m| < 0.15`, `max|Â − A| < 0.05`, filtered-argmax accuracy `> 0.90`. 20 % MCAR missing: accuracy `> 0.85`. |
| H9 | `q_{j+h|j} → stationary(A)` as `h → ∞`. `expected_durations = 1/(1 − A_kk)`. |
| H10 | Determinism: same seed ⇒ bitwise identical fit. Warm start never returns a lower log-likelihood than the best random start. |

### 13.2 PIT features (`tests/math_properties/test_macro_derived.py`, `tests/integration/test_regime_features.py`)

| # | Property |
|---|---|
| D1 | (hypothesis over random vintage tables) `visible_at(derive(R), κ) = g(visible_at(R, κ))` for all `κ`. Derived intervals never overlap per `ref`. Row count ≤ Σ source rows over lags. |
| D2 | Rebase invariance: multiplying every value of one vintage by `c > 0` leaves `log_yoy` unchanged. The naive "realtime panel then YoY" construction gives the spurious jump (counterexample fixture shaped like INDPRO 2025-11-24). |
| D3 | `realtime_end` censoring: a row closed after `κ(as_of)` appears open. Derived intervals at `as_of` do not depend on any `realtime_start > κ(as_of)` (perturbation test). |
| D4 | Nulls: Oct-2025 fixture ⇒ derived `log_yoy` **row** null at Oct-2025 and Oct-2026 (the feature panel then carries the previous period, E9 / Rev 1 R1). `ma3`/`sahm_gap` follow the min-count rule exactly at the boundary (2 of 3 / 8 of 12 pass; 1 of 3 / 7 of 12 fail). Never 0, never interpolated. |
| D5 | Late release: UNRATE Sep-2025 fixture (published 2025-11-20) invisible at the 2025-10-31 regime date, visible at 2025-11-28. Age and staleness → NaN exactly at `max_staleness + 1`. |
| D6 | `is_lag_assumed` is OR-propagated through transforms and month averages. |
| F6 | Prefix invariance of `build_features` (realtime), except flagged cells (Spec 03 R1 pattern). The flagged-only property is proved separately. |
| F7 | Month averages: min-count rule; a release on Saturday is visible Monday (inherits Spec 03 tests); partial-month row uses elapsed sessions only. |
| F8 | Registry: daily feature series have `revised=false` (else the test fails and §5.2 must be revisited). |

### 13.3 Moments and mixture (`tests/math_properties/test_regime_moments.py`)

| # | Property |
|---|---|
| M1 | `Σ_k n_k = n`. `K = 1` ⇒ `Σ_1 = Σ_mix = Σ_0` (`1e-12`); with that input every Spec 06 allocator equals its unconditional result on the same window. |
| M2 | `Σ_k`, `Σ_mix` symmetric PSD (hypothesis). Mixture vs Monte Carlo sample of the Gaussian mixture (seeded, `M = 10⁶`) within 3 s.e. |
| M3 | One-hot `q` ⇒ `Σ_mix = Σ_k`, `μ_mix = μ_k`. |
| M4 | `ν_0 → 0` ⇒ `Σ_k → Ŝ_k`; `ν_0 → ∞` ⇒ `Σ_k → Σ_0`. Monotone in between (Frobenius distance). |
| M5 | Asset permutation equivariance; scaling returns by `c` scales `μ` by `c` and `Σ` by `c²`. |
| M6 | Weights use in-sample **filtered** probabilities: replacing them with smoothed ones changes the result (guards against a silent swap). |

### 13.4 Integration with Phase 3 (`tests/integration/test_regime_allocation.py`)

| # | Property |
|---|---|
| C1 | **Backward compatibility:** `regime=None`, `policy=None` ⇒ every Phase 0–3 output bitwise identical (re-run of the existing Spec 06/07 golden fixtures; the 924 existing tests untouched and green). |
| C2 | `regime_cov="mixture"`: `inputs.cov.matrix == Σ_mix` bitwise; every allocator × preset satisfies all Spec 06 §13.1 properties on `Σ_mix`. |
| C3 | BL on `Σ_mix`, no views, `γ = δ`, `cov_source="prior"` ⇒ `w = w_eq` (Spec 07 E1 still holds). `delta="target_sharpe"` ⇒ `w_eqᵀΠ·252 = SR*·σ_eq(Σ_mix)`. |
| C4 | `regime_tilt`: `ω` formula (§8.3) on a hand example. One-regime case reduces to `ω = 252·pΣ_1pᵀ/(n + κ_0)`. Inactive reasons. Spec 07 BL tests unchanged. |
| P1 | (hypothesis) `regime_blend` feasible under `long_only` and `policy` (incl. turnover) for random `q`, no projection used. |
| P2 | Vol overlay: §9.2 properties; `policy` total-turnover cap respected or `turnover_cap_relaxed` reported; `overlay_cash_relief` equals `(1 − s)` on SHY's caps. |
| I1 | **Pipeline look-ahead guard:** perturb every price after `t` and every vintage row with `realtime_start ≥ t` (κ(t) = t − 1) ⇒ `RegimeState(t)`, `RegimeMoments(t)`, `AllocationResult(t)` unchanged, for the default spec, refit included. Scope is unflagged cells, per Spec 03 R1. |
| I2 | PIT history: row `j` of `regime_history` equals `regime(τ_j)` computed alone (no state leaks across dates except the documented warm start, which is itself PIT). |
| I3 | Shutdown replay: the 2025-10-31 … 2026-01-30 regime dates run without error. The features missing at each date match the production fixture. CPI-YoY at 2026-11-30 is NaN and marginalized. |

### 13.5 Dirty data (CLAUDE.md rule 4), every public function

NaNs in features (leading, trailing, interior, whole column, whole row); constant feature; collinear features; training shorter than `min_train`; `K > ` distinct rows; single feature (`d = 1`); single asset; zero-variance asset in the regime window (Spec 00 `VAR_FLOOR`, raise/exclude as Spec 02); non-PSD input `Σ_0` (raise). Each has an explicit test.

### 13.6 Reference cross-checks (`tests/reference/test_hmm_vs_hmmlearn.py`, dev-only)

On complete data with `covariance_type ∈ {diag, full}`, identical initial `θ`:

- `hmmlearn.GaussianHMM.score` = our log-likelihood (`1e-8`);
- `predict_proba` (smoothed) = our smoother (`1e-8`);
- one EM step agrees (`1e-6`) with matching `min_covar` / `transmat_prior` settings.

`hmmlearn` is **dev-only**, never imported in `src/`.

## 14. Vectorization & look-ahead compliance

| Rule | How |
|---|---|
| No loops over dates | Derived vintages: polars interval joins. Panels: Spec 03 `join_asof`. Month averages: `group_by` month. Emissions: `(n × K × d)` broadcasting. Filter/smoother: prefix/suffix **scans** (`⌈log₂ n⌉` doubling passes). `ξ`: one batched expression. Moments: weighted matrix products `RᵀWR`. |
| Allowed loops (commented) | Lags of a transform (≤ 15); EM iterations; random starts (≤ 6); missing patterns (full-cov ECM); scan doubling levels; regime dates in `regime_history` / `allocation_histories` (≈ 310, discrete rebalance set); states `K ≤ 4` in `regime_blend`; vol-overlay bisection (≤ 60). |
| Point-in-time | Features from rows with `realtime_start ≤ κ(t)`, `realtime_end` censored, vintage-consistent transforms. Fit on rows `≤ τ_{j(t)}`. Outward signal filtered/predicted only. Moments on returns `≤ t` with filtered weights. Guards H3, H4, D3, F6, I1, I2. |

## 15. Implementation plan and acceptance

Order:

1. `core.macro_pit.derive_vintages` + `censor_realtime_end` (D1–D4 first);
2. `data.load_macro_rows`;
3. `regimes.features` (D5–F8);
4. `regimes.hmm` filter/smoother scans (H1–H5), then EM (H6–H10), then labels;
5. `regimes.moments` (M1–M6);
6. Spec 06 Rev 3 / Spec 07 Rev 2 additive changes + `optimizers.policies` + `regime_tilt` (C1–C4, P1–P2);
7. `api.regimes`, `api.allocation` additions (I1–I3);
8. `viz.regimes` + script;
9. CHANGELOG, ROADMAP ticks (Phase 4 items 1–2).

Dependencies: none at runtime (numpy/scipy/polars only). `hmmlearn` added to the **dev** group (`uv add --dev hmmlearn`) if Q2 is approved.

Acceptance:

1. all §13 tests green; Spec 00–07 suites untouched and green;
2. the script runs on the production DuckDB and writes the report;
3. `ROADMAP.md` Phase 4 items 1–2 ticked (Phase 4 stays open until Spec 09);
4. `CHANGELOG.md` updated.

## 16. Spec 09 preview (not part of this approval)

**Spec 09 — Stress Testing & Regime-Switching Monte Carlo** (roadmap items 3–4 + Spec 05 Q9/Q10):

- **Historical stress replays** on current weights. Windows fixed by SPY peak/trough from the price lake:
  - GFC 2008-09 → 2009-03;
  - COVID 2020-02-19 → 2020-03-23;
  - 2022 rates shock 2022-01-03 → 2022-10-12;
  
  with cumulative P&L, worst day/week, drawdown, Euler contributions, and HYG/EMB/DBC coverage handled explicitly.
- **Hypothetical shocks:** factor shocks propagated by Gaussian conditioning on `Σ_stress = Σ_{K−1}` from this spec (`E[r | r_F = s] = Σ_{·F}Σ_{FF}⁻¹ s`); reverse stress (smallest Mahalanobis shock reaching a loss threshold).
- **Regime-switching Monte Carlo:**
  - simulate `S` paths from `q_{t+1|t}` and `A` (monthly), daily returns within each regime from the regime's Spec 05 copula + margins fitted on regime-weighted data;
  - optional **GARCH(1,1)/GJR filtered historical simulation**: the variance recursion is linear in `σ²` given returns and runs through `scipy.signal.lfilter`, so it is vectorized and needs no `arch` dependency (Spec 05 Q9);
  - multi-horizon (1 d, 10 d, 1 m, 3 m) VaR/ES on simulated paths (Spec 05 Q10);
  - `ScenarioSet(kind="regime_mc", probabilities=…)` feeding Spec 06 Mean-CVaR and ES risk budgeting (requires a Spec 06 Rev 4 adding optional scenario probabilities, default uniform ⇒ bitwise unchanged).

## 17. Open questions (resolved in §19)

| # | Question | Proposal |
|---|---|---|
| Q1 | Split Phase 4 into two specs? | **Yes.** Spec 08 = roadmap items 1–2 + allocation hooks (this draft). Spec 09 = items 3–4 + GARCH + multi-horizon ES (§16), drafted after Spec 08 is approved and implemented. Contracts differ: Spec 08 produces probabilities and moments, Spec 09 produces scenarios and P&L distributions. |
| Q2 | HMM implementation: `hmmlearn` at runtime (CLAUDE.md stack) or own? | **Own numpy/scipy implementation; `hmmlearn` dev-only reference.** Reasons: (a) `hmmlearn` has no public filtered-probability output (`predict_proba` / `score_samples` are **smoothed**, the exact look-ahead the roadmap forbids); (b) no missing-data support (Oct-2025, Oct-2026, stale cells, pre-2005 `spy_rvol`); (c) a Python forward loop over dates would break rule 2, which the scan avoids; (d) parity on complete data is tested (§13.6). CLAUDE.md "Regime models" row becomes "own (numpy/scipy); `hmmlearn` dev-only reference". `statsmodels` not needed. |
| Q3 | Frequency of the regime model. | **Monthly** at month-end sessions (macro is monthly, allocations rebalance monthly). Daily HMMs on market data are a different model (Phase 5 candidate). |
| Q4 | Feature set. | `macro_market_v1` (8 FRED features, §5.1; DGS2 excluded as collinear, DTB3 used for `r_f`). `+spy` variant selectable, off by default. |
| Q5 | Data mode for training and inference. | **`realtime`** (train and filter on the same kind of first-release data; prefix-invariant features). `vintage` selectable and shown in the report. |
| Q6 | `K` and emission covariance. | **K = 3, diagonal.** BIC/AIC for K ∈ {2,3,4} × {diag, full} reported at `as_of`, never used to switch K per date. |
| Q7 | Training window and refit cadence. | **Expanding from 1991-01, min 120 months; refit monthly** with warm start + 5 random starts. `annual` refit and a rolling window (e.g. 240 months) selectable. |
| Q8 | Which probabilities drive allocation. | **Predicted `q_{t+1|t} = Aᵀp_{t|t}`** (the holding month starts at the `t+1` fill, Spec 00 §4.4). `p_{t|t}` reported alongside. |
| Q9 | Missing features. | **Exact marginalization** in emissions; point transforms strict; `ma3` 2-of-3, `sahm_gap` 8-of-12. No interpolation, zero-fill or carry-forward beyond Spec 03 staleness. |
| Q10 | Regime moments: window, weights, shrinkage. | Complete-case **expanding** window from the latest inception among eligible assets (≈ 2008), min 756 sessions; in-sample **filtered** weights; NIW shrinkage `ν_0 = κ_0 = 126` toward the unconditional window estimate. |
| Q11 | How regimes reach the optimizers by default. | `regime=None` stays the default everywhere (Phase 3 bitwise). When set: `Σ_mix` as covariance (all allocators + BL prior); `regime_tilt` view and `regime_blend` opt-in. |
| Q12 | Vol-target overlay: include now, and parameters? | **Include** (Spec 06 Q6 deferral): `σ* = 8 %`, `s_min = 0.25`, cash = SHY, no leverage, policy caps apply to the risky sleeve (`overlay_cash_relief` reported), turnover cap on the total. Alternative: defer the overlay to Phase 5 with the backtest. |
| Q13 | Smoothed probabilities. | Used **only** inside EM and as a labelled hindsight overlay in the report. Never in `RegimeState.filtered`, `RegimeHistory`, moment weights or any optimizer input. |
| Q14 | GARCH (Spec 05 Q9). | Deferred to **Spec 09** (filtered historical simulation), implemented with `scipy.signal.lfilter`; no `arch` dependency. |
| Q15 | Blend the 252-session Σ with `Σ_mix` (recency + regime)? | **No** in this spec (one more free parameter); revisit with Phase 5 evidence. |
| Q16 | Extensions (Student-t emissions, HSMM durations, time-varying transitions on macro covariates, MS-VAR). | Out of scope. |

## 18. Changes to other specs on approval

| Spec | Change |
|---|---|
| 03 | Rev 3 (additive): `load_macro_rows` (§4.2) and `derive_vintages` / `censor_realtime_end` in `core.macro_pit` (§4.3), formalizing §3.4 for Phase 4. No change to existing loaders. |
| 06 | Rev 3 (additive, §8.1 R1–R4): `OptimizationInputs.regime`, `optimization_inputs(..., regime, regime_cov, regime_required)`, `allocation(..., policy)`, `allocation_histories(..., regime, policy)`, `AllocationResult.params/extras` keys. Closes Q6 (cash sleeve + vol target) if Q12 is approved. |
| 07 | Rev 2 (additive, §8.3): `SignalViewSpec.signal` gains `"regime_tilt"`. Closes Q12 "regime-conditional prior" via `Σ_mix`. |
| 05 | None now; Q9/Q10 move to Spec 09. |
| CLAUDE.md | Stack table, "Regime models" row (Q2). |
| ROADMAP | Phase 4 note: items 1–2 → Spec 08, items 3–4 → Spec 09. |

## 19. Decisions log

All open questions of §17 resolved by the project owner on 2026-12-09, **each proposal accepted as written**:

| # | Decision |
|---|---|
| Q1 | Phase 4 split: **Spec 08** (roadmap items 1–2 + allocation hooks) and **Spec 09** (stress, regime-switching Monte Carlo, GARCH, multi-day ES). |
| Q2 | Own numpy/scipy HMM (prefix-scan filter, missing-data EM); `hmmlearn` dev-only reference; no `statsmodels`. CLAUDE.md stack row updated. |
| Q3 | Monthly regime model at month-end sessions. |
| Q4 | `macro_market_v1` (8 FRED features); `+spy` variant optional, off by default. |
| Q5 | `mode="realtime"` for training and inference; `vintage` selectable. |
| Q6 | `K = 3`, diagonal emissions; BIC/AIC diagnostics only. |
| Q7 | Expanding window from 1991-01, min 120 months; monthly refit with warm start + 5 random starts. |
| Q8 | Allocation driven by predicted `q_{t+1|t} = Aᵀp_{t|t}`. |
| Q9 | Exact marginalization of missing features; strict point transforms; `ma3` 2-of-3, `sahm_gap` 8-of-12. |
| Q10 | Complete-case expanding regime window (min 756 sessions), in-sample filtered weights, NIW shrinkage `ν_0 = κ_0 = 126`. |
| Q11 | `regime=None` default everywhere; `Σ_mix` when set; `regime_tilt` and `regime_blend` opt-in. |
| Q12 | Vol-target overlay included: `σ* = 8 %`, `s_min = 0.25`, cash = SHY, no leverage, policy caps on the risky sleeve, turnover cap on the total. |
| Q13 | Smoothed probabilities only inside EM and as a labelled hindsight overlay. |
| Q14 | GARCH deferred to Spec 09 (`scipy.signal.lfilter`, no `arch`). |
| Q15 | No blend of the 252-session Σ with `Σ_mix`. |
| Q16 | Extensions out of scope. |

Any change to these decisions requires a new revision of this spec and re-approval.

## 20. Revision 1 — APPROVED 2026-12-09

Raised by the first implementation and the production report (`reports/regimes_phase4.html`, as_of 2026-12-09). Approved by the project owner with the decisions below.

| # | Section | Change |
|---|---|---|
| R1 | §10 E9, §13.2 D4 | **Null latest derived observation.** `long_panel` (Spec 03) never treats an observation whose value is null as the latest; it carries the previous reference period within staleness. So `cpi_yoy` at 2026-11-30 / 2026-12-09 is the Sep-2026 YoY (ages 31 / 38 sessions), not NaN. Accepted as the specified behaviour: the observation exists but has no value, and the previous one is what an analyst would use. The derived vintage row itself stays null (D4 tests the row). E9 and D4 rewritten. |
| R2 | §7.1, §12.1 | **First regime-conditional decision 2010-12.** The complete-case window starts in late 2007 (HYG, EMB, DBC listings), and `REGIME_MIN_OBS = 756` sessions puts the first decision at the 2010-12 month-end, not 2008-01. Text corrected; regime variants in the report start there (192 months to 2026-11). |
| R3 | §6.3, §12.1, §19 Q6 | **Model order and history start.** BIC at as_of 2026-12-09 ranks K=4 full (5528) < K=3 full (6120) < K=4 diag (6396) < K=2 full (6408) < K=3 diag (6873) < K=2 diag (7640). Decision: keep **K = 3 diagonal** as default (interpretability, parameter count vs ≈ 430 monthly rows, stable canonical labels); BIC stays a diagnostic. The PIT history of the report starts at **2005-01** (≥ 168 training rows), because with shorter expanding windows the meaning of the states drifts across refits (PIT calm share 27 % vs 47 % in-sample over 2001–2026). |
| R4 | §9.2, §12.1 | **Vol target stays absolute** (`VT_TARGET_VOL = 0.08`, configurable). In the report the overlay variant (d) is applied **only to the higher-risk allocations (MV / Black-Litterman)**: risk-based allocators (ERC, HRP, GMV) have ex-ante vol 1–6 % and the overlay never binds (`vt_scale = 1` in every month). No relative target. |
| R5 | §11, §8.1, §9.2, §13.4 | **Documented API / test deviations (code unchanged):** (a) `load_macro_rows(series_ids, *, as_of, settings)` returns `(rows, max_staleness, calendar)`; (b) `regime_context(cov, as_of, spec, *, settings, state, cov_mode)` takes the eligible `Covariance` instead of `assets`, so moments are on `cov.assets` by construction; (c) when `regime_required=False` and the regime is unavailable, `optimization_inputs` emits a `RuntimeWarning("regime_unavailable …")` and returns unconditional inputs (nothing is written to `params`); (d) the vol overlay, when the total-turnover cap binds, moves `s` from the unconstrained root toward the **minimum-turnover scale** (a breakpoint of the piecewise-linear turnover) to the nearest feasible value, rather than toward `s_prev`; (e) I1/I2 are proved by pure tests (filter truncation H3/H4, feature prefix invariance F6, state truncation and moment look-ahead in `test_regime_moments.py`) instead of a fixture-database integration test. Also added beyond §11: `regime_history(..., features=, keep_states=)`, `allocation_histories(..., regime_history_=)` to share one PIT history, `api.allocation.apply_policy`, `engine.result_for_weights`, `regimes.state` (`regime_state`, `session_weights`, `moments_for_state`). |
