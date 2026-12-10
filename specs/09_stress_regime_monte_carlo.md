# Spec 09 — Stress Testing, Hypothetical Shocks and Regime-Switching Monte Carlo (GARCH-FHS, Multi-Horizon VaR/ES)

| Field | Value |
|---|---|
| Status | **APPROVED — 2026-12-10** (Q1–Q14 as proposed; owner precisions P1–P3 and resulting adjustments in §17); **Rev 1 (R1–R4) APPROVED — 2026-12-10** |
| Packages | `quant_os.simulation` (`episodes`, `stress`, `shocks`, `garch`, `regime_mc`, `horizon_risk`), `quant_os.api.stress`, `quant_os.viz.stress`, `scripts/run_stress_phase4.py`; additive `ScenarioSet.kind = "regime_mc"` (Spec 06 Rev 4, §10.3) |
| Depends on | Spec 00 (conventions: simple returns, log for aggregation, NYSE calendar, `DEFAULT_SEED`), Spec 01 (returns lake), Spec 04 (covariance, EWMA), **Spec 05** (copulas, semiparametric margins, VaR/ES estimators, Kupiec / Christoffersen), Spec 06 (`ScenarioSet`, Mean-CVaR, ES risk budgeting), **Spec 08** (`RegimeState`: `p_{t|t}`, `q_{t+1|t}`, monthly `A`, `filtered_path`; `RegimeMoments`), **Spec 10** (replay engine, Phase 5 cache of PIT weight histories, duplicate clusters, benchmarks) |
| Delivery | **Phase 4, part 2** — roadmap items 3 (historical stress, hypothetical shocks) and 4 (regime-switching Monte Carlo, GARCH-filtered margins, multi-day ES), plus Spec 05 Q9 (GARCH filtering) and Q10 (multi-day horizons). Closes Phase 4. |
| References | Barone-Adesi, Giannopoulos & Vosper (1999) *VaR without correlations for portfolios of derivative securities*, J. Futures Markets (filtered historical simulation); Glosten, Jagannathan & Runkle (1993) (GJR-GARCH); Bollerslev (1986); McNeil & Frey (2000) *Estimation of tail-related risk measures for heteroscedastic financial time series*, J. Empirical Finance; Hamilton (1989) (Markov switching); Ang & Bekaert (2002) *International asset allocation with regime shifts*, RFS; Kritzman, Lowry & Van Royen (2001) *Risk, regimes, and overconfidence*, JoD; Breuer, Jandačka, Rheinberger & Summer (2009) *How to find plausible, severe, and useful stress scenarios*, IJCB (Mahalanobis reverse stress); Meucci (2010) *Fully flexible views* (conditional scenarios); Kupiec (1995); Christoffersen (1998); Acerbi & Székely (2014) *Back-testing expected shortfall*, Risk; Basel Committee (2019) MAR33 (stressed ES, 10-day horizon) |

---

## 1. Purpose and scope

Phases 2–5 measure risk from **one** distribution: the trailing window (Spec 04/05) or its regime mixture (Spec 08), at a one-session horizon (Spec 05 Q10). Spec 09 answers the questions a risk committee asks of a proposed allocation **at the decision date**:

1. **Historical stress.** If today's weights had been held through the worst episodes in the data (2008, 2020, 2022, …), what would the loss, the worst day/week, the drawdown and the asset contributions have been? (§4)
2. **Hypothetical shocks.** Given a shock to a few assets (equities −20 %, rates up, credit widening, commodity crash), what is the consistent move of the rest of the book under a calm or a stress covariance, and which smallest shock produces a given loss (reverse stress)? (§5)
3. **Forward-looking tail risk.** Starting from today's regime probabilities and today's volatility, what is the distribution of portfolio returns over 1, 10, 21 and 63 sessions, simulated with regime switching and GARCH-filtered margins, and how well have such forecasts been calibrated historically? (§6–§8)

It also feeds the simulated scenarios back to the optimizers (Mean-CVaR, ES risk budgeting), closing the regime loop that Spec 08 opened at the covariance level (§10.3).

**Non-goals.** Re-optimizing anything on stress results (stress is reported, not a constraint: Q12). Intraday or liquidity stress (Spec 11 covers liquidity costs). Option-like or leveraged positions (the book is long-only ETFs, Spec 06). Macro-to-asset structural models (shocks are specified directly on asset returns or on assets used as factor proxies, §5.1). Multivariate GARCH (DCC, BEKK); dependence comes from the residual copula or from bootstrapped cross-sections (Q5). Time-varying transition probabilities, HSMMs (Spec 08 Q16). Regulatory capital (the MAR33 10-day horizon is used only as a reference horizon).

## 2. Notation

| Symbol | Meaning |
|---|---|
| `t` | decision date (`as_of` month-end close; Spec 08 regime date) |
| `N` | assets in the universe (14 ETFs, Spec 10 `ASSETS`) |
| `w ∈ Δ^N` | portfolio weights decided at `t` (long-only, sum 1) |
| `r_{i,s}`, `ℓ_{i,s}` | daily simple / log return of asset `i` on session `s`, `ℓ = log(1 + r)` |
| `h` | horizon in sessions, `h ∈ H = {1, 10, 21, 63}` (Q7) |
| `R^p_h` | portfolio simple return over `h` sessions, **buy-and-hold** from `w` (no rebalancing inside the horizon, Q8): `R^p_h = Σ_i w_i (Π_{s≤h}(1 + r_{i,s}) − 1)` |
| `L_h = −R^p_h` | loss (positive = loss), as Spec 05 §8 |
| `VaR_α,h`, `ES_α,h` | `α`-quantile and tail mean of `L_h`, `α ∈ {0.95, 0.99}`, reported as positive numbers |
| `K`, `A`, `p_{t|t}`, `q_{t+1|t}` | regimes, monthly transition matrix, filtered and one-month-ahead predicted probabilities (Spec 08) |
| `σ²_{i,s}` | conditional variance of asset `i` (GJR-GARCH(1,1), §7) |
| `z_{i,s} = (ℓ_{i,s} − μ_i)/σ_{i,s}` | standardized residual |
| `M` | number of Monte Carlo paths (`MC_PATHS`, Q9) |

All returns are daily decimals. Aggregation over sessions is done in **log** space and mapped back to simple returns once (Spec 00 §2), so simulated simple returns are always `> −1`.

## 3. Portfolios under test

Spec 09 evaluates a set of portfolios `P = {(label, w)}` at one decision date `t`:

- **Current portfolios (default).** For each distinct trial of Spec 10 (A2 duplicate clusters, 29 distinct of 35 series), the **target weights decided at the last regime date `t`** (from the Phase 5 cache: last row of each `WeightSchedule`), plus the five static benchmarks (`60/40`, `EW`, `w_eq`, `SPY`, `SHY`). The report shows a curated headline subset (Q13): `60/40`, `w_eq`, `EW`, `(a) ERC policy`, `(b) Σ_mix ERC policy`, `(c) blend ERC policy`, `(d) Σ_mix+VT MV(BL eq) policy`, `(e) BL tilt MV(BL tilt) policy`; every portfolio is in the CSVs.
- **Ad hoc weights** through the API (`stress_report(weights=…)`), for a user-supplied allocation.

Weights are **not** rebalanced inside a stress window or a Monte Carlo horizon (buy-and-hold, Q8): this is the risk of the decision taken at `t`, before the next rebalance. The constant-mix alternative is reported as a sensitivity for historical windows only.

## 4. Historical stress replays (`quant_os.simulation.episodes`, `stress`)

### 4.1 Episode library (Q1, Q2)

Episodes are **data-derived** from the price lake, not typed in: each is the peak-to-trough of a reference series inside a search interval, computed once with `as_of` data (PIT for the episode itself; the episode is in the past of every decision being evaluated).

| Key | Reference | Search interval | Window on the lake (as_of 2026-12-09) | Ref. drawdown |
|---|---|---|---|---|
| `gfc` | SPY total return | 2007-06-01 → 2009-12-31 | 2007-10-09 → 2009-03-09 | −55.2 % |
| `gfc_lehman` | fixed | — | 2008-09-12 → 2009-03-09 (pre-Lehman close → SPY trough) | — |
| `euro_2011` | SPY | 2011-04-01 → 2011-12-31 | derived | — |
| `taper_2013` | TLT | 2013-04-01 → 2013-12-31 | derived (rates shock) | — |
| `q4_2018` | SPY | 2018-09-01 → 2018-12-31 | 2018-09-20 → 2018-12-24 | −19.3 % |
| `covid` | SPY | 2020-01-01 → 2020-12-31 | 2020-02-19 → 2020-03-23 | −33.7 % |
| `rates_2022` | SPY | 2022-01-01 → 2022-12-31 | 2022-01-03 → 2022-10-12 | −24.5 % |
| `tariffs_2025` | SPY | 2025-01-01 → 2025-06-30 | 2025-02-19 → 2025-04-08 | −18.8 % |

The window is `(peak, trough]`: returns from the session after the peak through the trough. A peak/trough search is a vectorized `argmax` of the running drawdown (`np.maximum.accumulate`), no loop over dates. The library is a pydantic constant (`EPISODES`) with `key`, `reference`, `search_start`, `search_end`, optional fixed dates; resolved windows are reported with their reference drawdown.

### 4.2 Coverage (Q3)

HYG starts 2007-04-12, EMB 2007-12-20, DBC 2006-02-06 in the lake. An asset with no return on a session of the window is **uncovered**. Rule (default `coverage="cash_proxy"`): the weight of an uncovered asset earns the SHY return until the asset's first return, then joins the asset at the then-drifted value. The report shows, per episode and portfolio, `coverage = Σ_i w_i·(share of window sessions with a return for i)` and flags any episode with coverage < 100 % (only `gfc`: EMB uncovered for 50 of 355 sessions). Alternatives: `"exclude"` (renormalize the covered weights) and `"strict"` (`DataIntegrityError`). No synthetic proxy series is built (Q3).

### 4.3 Metrics per episode and portfolio

On the window sessions `s = 1 … T_e`, buy-and-hold from `w` (Spec 10 `replay` with a single decision at the peak close and `execution="close_t"`, no cost):

| Metric | Definition |
|---|---|
| cumulative return | `V_{T_e} − 1`, `V_s = Σ_i w_i Π_{u≤s}(1 + r_{i,u})` |
| max drawdown within the window | `max_s (1 − V_s / max_{u≤s} V_u)` |
| worst day, worst 5-day | `min_s (V_s/V_{s−1} − 1)`; `min_s (V_s/V_{s−5} − 1)` |
| days to trough | session index of the portfolio's own trough |
| asset contribution | `c_i = w_i (Π_u(1 + r_{i,u}) − 1)`, `Σ_i c_i = V_{T_e} − 1` exactly |
| benchmark-relative | cumulative return minus that of `60/40` and of `SPY` on the same window |
| constant-mix sensitivity | same metrics with daily rebalancing to `w` |
| realized vs ex-ante | realized window vol vs ex-ante vol of `w` at `t` (`√(wᵀΣ_t w)`) and vs the stress-regime vol `√(wᵀΣ_{K−1} w)` |

The contributions use the **exact** buy-and-hold identity (no linearization).

## 5. Hypothetical shocks and reverse stress (`quant_os.simulation.shocks`)

### 5.1 Shock specification

A shock `s` fixes the cumulative **simple** return `x_F` of a subset `F` of assets over a horizon `h` (default 21 sessions). The assets act as factor proxies: `SPY` for US equities, `IEF`/`TLT` for rates, `HYG`/`LQD` for credit, `DBC` for commodities, `GLD` for gold, `EEM` for EM. Shock library `SHOCKS` (Q4):

| Key | `x_F` | Story |
|---|---|---|
| `equity_crash` | SPY −20 % | equity bear month |
| `flight_to_quality` | SPY −20 %, TLT +10 % | 2008/2020-type with a working bond hedge |
| `stagflation` | SPY −15 %, TLT −12 % | 2022-type, bonds fail as a hedge |
| `rates_up` | IEF −6 %, TLT −15 % | ≈ +100 bp parallel (duration ≈ 7.5 / 16 years) |
| `credit_spread` | HYG −10 %, LQD −6 % | spread widening |
| `em_crisis` | EEM −25 %, EMB −10 % | EM sell-off |
| `commodity_crash` | DBC −25 % | oil/commodity collapse |
| `gold_spike` | GLD +15 % | safe-haven bid |

### 5.2 Propagation by Gaussian conditioning (Q5)

Work in **log** returns over `h` sessions: `ℓ_F = log(1 + x_F)`. With an `h`-session covariance `Σ^{(h)} = h·Σ` and mean `m^{(h)}` (default zero: shocks are moves relative to the expected path):

```
E[ℓ_U | ℓ_F] = m_U + Σ_UF Σ_FF⁻¹ (ℓ_F − m_F),     Cov[ℓ_U | ℓ_F] = Σ_UU − Σ_UF Σ_FF⁻¹ Σ_FU
```

(`U` = unshocked assets; `h` cancels in the conditional mean). Conditional simple returns `r_U = exp(E[ℓ_U | ℓ_F]) − 1`; portfolio shock P&L `wᵀr` with shocked assets at `x_F`. A 5–95 % band for the portfolio P&L comes from `Cov[ℓ_U | ℓ_F]` (delta method on `wᵀ(exp(ℓ) − 1)`).

`Σ` options (all reported, headline in Q5): `Σ_t` (Spec 04 estimator used by the allocation at `t`), `Σ_calm = cov[0]`, `Σ_stress = cov[K−1]` (Spec 08 `RegimeMoments`, NIW-shrunk), `Σ_mix`. `Σ_FF` is inverted with `np.linalg.solve`; if `cond(Σ_FF) > COND_MAX` (Spec 04) the shock is reported with the pseudo-inverse and a `NumericalWarning`.

### 5.3 Reverse stress (Breuer et al. 2009)

For a loss threshold `L*` (default 10 %, 20 %), the most plausible joint move `ℓ*` that produces it solves `min (ℓ − m)ᵀΣ⁻¹(ℓ − m)  s.t.  wᵀℓ = −L*` (linear in log returns). Closed form:

```
ℓ* = m − (L* + wᵀm) · Σw / (wᵀΣw),     d* = (L* + wᵀm) / √(wᵀΣw)
```

**Headline covariance (P3):** `Σ = 21·Σ_stress` (Spec 08 `cov[K−1]`, PIT weights, NIW-shrunk, daily, scaled to the 21-session horizon of the shock library), `m = 0`, so `L*` is a 21-session loss and `d*` is measured in stress-regime standard deviations. `21·Σ_t` (Spec 04 estimator used by the allocation at `t`) and `21·Σ_calm` are reported alongside, so the reader sees how much less plausible the same loss is under calm dynamics.

`d*` is the Mahalanobis distance, reported with `P(χ²_1 ≥ d*²)` and `P(χ²_N ≥ d*²)` (one-direction vs any-direction plausibility). The asset moves `exp(ℓ*) − 1` and their contributions `w_i(exp(ℓ*_i) − 1)` are reported; the realized simple loss `−wᵀ(exp(ℓ*) − 1)` is shown next to `L*` (linearization gap). A long-only `w` makes `Σw` the direction of the scenario: it is the "beta-to-portfolio" shock.

## 6. Regime-switching Monte Carlo (`quant_os.simulation.regime_mc`)

### 6.1 Regime paths

Spec 08 regimes are **monthly**; a month is `MC_MONTH_SESSIONS = 21` sessions. For horizon `h` the number of simulated months is `⌈h/21⌉`. The first month's state is drawn from `q_{t+1|t} = p_{t|t}A` (already `RegimeState.predicted` for `horizon = 1`); later months follow `A`. Draws are vectorized over paths: `S_1 = searchsorted(cumsum(q), U_1)`, `S_{m+1} = searchsorted-by-row(cumsum(A)[S_m], U_{m+1})` (one vectorized step per month, at most 3 steps for `h = 63`; a loop over ≤ 3 months is non-temporal in the CLAUDE.md sense). Option `regime="current"` freezes the state at `argmax p_{t|t}` (sensitivity), `regime="none"` uses one unconditional pool (`K = 1`).

### 6.2 Within-regime return kernels (Q6)

| Kernel | Daily log returns given regime `k` | Dependence | Fat tails | Vol clustering |
|---|---|---|---|---|
| `gaussian` | `N(μ_k, Σ_k)` from Spec 08 `regime_moments` with PIT session weights (daily simple moments used as log moments: second-order difference at a daily horizon, stated) | Gaussian | no | no (across regimes only) |
| `copula` | Spec 05 copula + semiparametric margins fitted on the sessions of regime `k` | t copula | GPD tails | no |
| `fhs` (**proposed headline**) | GJR-GARCH(1,1) per asset with residual vectors `z_s` bootstrapped from the sessions of regime `k` (§7.3) | empirical cross-sections of `z` | empirical | yes (GARCH) |

**Session-to-regime assignment for estimation** (`copula`, `fhs` pools; P2): each session `s` in month `(τ_{j−1}, τ_j]` inherits the **real-time PIT label** `k(s) = argmax p_{τ_j|τ_j}`, the filtered probability published at the month-end `τ_j` by the model fitted at `τ_j` (Spec 08 PIT regime history, monthly refit, Phase 5 cache). At a decision date `t` only months `τ_j ≤ t` are labelled, so every label is strictly PIT up to `t`, and labels never change retroactively when the model is refitted later (no in-sample relabelling of history with the `t` model). Hard assignment keeps the residual pools as sets of real cross-sections; the soft alternative (weighted bootstrap with weights `p_{τ_j|τ_j}`) is a sensitivity (Q6). The same PIT weights `p_{τ_j|τ_j}` (soft) feed Spec 08 `regime_moments` for the `gaussian` kernel and for `Σ_calm`, `Σ_stress`, `Σ_mix` in §5 (NIW shrinkage, `q_{t+1|t}` mixture), so no HMM is refitted inside Spec 09. Pools with fewer than `MC_MIN_POOL = 252` sessions fall back to the unconditional pool with a `NumericalWarning` and a flag (sizing with the PIT monthly labels of the Phase 5 cache: 75 calm, 114 intermediate, 74 stress months since 2005, i.e. ≈ 1 550 stress sessions before complete-case trimming; the in-sample labels at `t` are reported).

### 6.3 Estimation window

All kernels estimate on the sessions `≤ t` of `MC_WINDOW` (default: the full PIT history from `HISTORY_START` with complete cases from 2007-12-20, 4 770 complete-case sessions as of 2026-12; Q10). A short window would leave the stress pool with one episode. Assets missing at the start of the window enter when listed (`fhs`: GARCH fitted on each asset's own history; residual cross-sections use complete-case sessions only).

## 7. GARCH filtering (`quant_os.simulation.garch`) — Spec 05 Q9

### 7.1 Model

Per asset, on daily log returns:

```
ℓ_s = μ + ε_s,   ε_s = σ_s z_s,
σ²_s = ω + (α + γ·1{ε_{s−1} < 0}) ε²_{s−1} + β σ²_{s−1}
```

GJR-GARCH(1,1) with Student-t QMLE (Q11). Constraints `ω > 0`, `α, β, γ ≥ 0`, `ν ∈ [2.1, 100]`, and **covariance stationarity imposed in the fit (P3)**: persistence `π = α + γ/2 + β ≤ π_max = 1 − GARCH_PERSIST_MARGIN = 0.999` (half-life ≤ 693 sessions). The constraint is enforced by the parametrization (`π = π_max·logistic(·)`, shares of `π` by a softmax over `(α, γ/2, β)`), so every optimizer iterate is stationary and the 63-session variance forecast `E[σ²_{t+h}] = σ̄² + π^{h−1}(σ²_{t+1|t} − σ̄²)`, `σ̄² = ω/(1 − π)`, is bounded. Fits whose `π` lands within `1e-4` of `π_max` are flagged (`at_bound`). Under FHS the residuals are empirical and asymmetric: the effective persistence `π_eff = α + γ·mean(z²·1{z<0}) + β` of each pool is reported, and a pool with `π_eff ≥ 1` is flagged (its variance path is still finite over 63 sessions). Initial variance `σ²_1` = sample variance of the first 63 sessions (fixed rule, reported).

### 7.2 Vectorized filter (CLAUDE.md rule 2)

Given the observed `ε`, the variance recursion is **linear** in `σ²`: `σ²_s − βσ²_{s−1} = ω + a_{s−1}`, `a_{s−1} = (α + γ1{ε_{s−1}<0})ε²_{s−1}`. It is computed with `scipy.signal.lfilter([1], [1, −β], ω + a, zi=β σ²_1)` — one C-level call per asset and parameter vector, no Python loop over dates. The likelihood is minimized with `scipy.optimize.minimize` (L-BFGS-B on transformed parameters, 3 deterministic starts); a non-converged fit raises `NumericalError` (Spec 04 E10 policy) unless the Spec 04 Rev 3 certificate applies.

### 7.3 Filtered historical simulation (Barone-Adesi et al. 1999)

Standardized residual **vectors** `z_s = (z_{1,s}, …, z_{N,s})` on complete-case sessions form the pools `Z_k` (§6.2). **Resampling is synchronous (P2):** a path draws, for each simulated session, one whole day `s*` of `Z_{S_m}` and uses the complete cross-section `z_{s*}` for all `N` assets; assets are never resampled independently, so dependence, joint tails and co-crash patterns are those of real days. The path then propagates the variances forward from `σ²_{i,t+1|t}`:

```
σ²_{s+1} = ω + (α + γ1{z_s<0}) σ²_s z²_s + β σ²_s = ω + c_s σ²_s,   c_s = (α + γ1{z_s<0}) z²_s + β
```

an **affine recursion with random coefficients** (per asset, driven by the common draw `z_{s*}`), solved in closed form over the path: `σ²_{s} = P_{s}(σ²_1 + ω Σ_{u<s} 1/P_{u+1})` with `P_s = Π_{u<s} c_u` (cumulative products along the time axis, vectorized over paths and assets with `np.cumprod`/`np.cumsum`; computed in log space for stability). Then `ℓ_{i,s} = μ_i + σ_{i,s} z_{i,s}`. Residuals are re-standardized per pool to unit **second moment** (`z̃ = z/√E_k[z²]`, Q6 note; Rev 1 R1), so a regime changes dependence and tail shape while the volatility level comes from the GARCH path. **Leverage recalibration (Rev 1 R2):** the QMLE stationarity constraint `α + γ/2 + β < 1` assumes `E[z²1{z<0}] = 1/2`; empirical pools are left-skewed (`κ_k = E_k[z̃²1{z̃<0}] ≈ 0.60–0.64` for SPY), which makes `π_eff > 1` and the simulated variance drift upward over 63 sessions. The simulation therefore uses `γ'_{k,i} = γ_i·(1/2)/κ_{k,i}` (`κ` floored at 0.05), so `α + γ'κ + β = π < 1` in every pool and the variance mean-reverts to `σ̄²`; the raw `π_eff` is still reported. For the `copula` kernel `κ` is taken from the first block's simulated margins. With `γ = α = 0, β → 0` the kernel reduces to an iid bootstrap of regime pools.

### 7.4 GARCH-filtered copula (Spec 05 Q9)

For the `copula` kernel with `garch=True`, the Spec 05 copula and margins are fitted on `z` instead of raw returns (McNeil & Frey 2000), and simulated `z` are re-scaled by the simulated `σ` path as in §7.3. The report compares the Spec 05 tail dependence on raw returns and on `z` (Spec 05 noted that volatility clustering inflates raw tail dependence).

## 8. Multi-horizon VaR / ES and their backtest (`quant_os.simulation.horizon_risk`) — Spec 05 Q10

### 8.1 Estimators

For each `h ∈ H` and `α ∈ {0.95, 0.99}`, from `M` simulated paths: asset gross returns `G_{i,h} = exp(Σ_{s≤h} ℓ_{i,s})`, portfolio `R^p_h = wᵀ(G_h − 1)`, loss `L_h = −R^p_h`; `VaR`, `ES` with the Spec 05 `historical_var_es` estimator (same tail-weight convention) and Monte Carlo standard errors (Spec 05 `_mc_se`, batch means over 20 batches). Component ES (Spec 05 `component_es`) on the `h`-session simple asset returns. No `√h` scaling anywhere; the `√h`-scaled 1-day number is shown only as a reference column.

**Reference estimators** at each `h`: (i) historical overlapping `h`-session returns on the trailing 756 sessions (biased tails, reported with the effective number of independent windows `756/h`); (ii) Gaussian `√h` on `Σ_t`; (iii) the stressed ES of MAR33 in spirit: historical `h`-session ES restricted to the worst 250-session window of the history (by the portfolio's own 1-day ES), reported for `h = 10`.

### 8.2 PIT backtest (Q12, P1, P2)

**Decision dates.** `t_k` = the month-ends 2010-12-31 → 2026-10-31 at which every headline portfolio has a PIT weight (Phase 5 cache) and the following month is complete in the lake: **191 months**. Portfolios: the 8 headline portfolios of §3 with the weights `w_{t_k}` each held at `t_k`.

**Re-estimation at each `t_k` (strictly PIT, P2).** (i) GJR-GARCH parameters `θ_{i,k}` of every asset are refitted on its log returns `≤ t_k` (warm start from `θ_{i,k−1}` only; the three default starts are used only if the warm-started fit fails or is not certified, and if that also fails `θ_{i,k−1}` is kept and flagged — Rev 1 R3); (ii) the residual pools `Z_j` are recomputed by filtering the complete-case history `≤ t_k` with `θ_{·,k}` and labelling sessions with the real-time PIT labels of months `τ ≤ t_k` (§6.2); (iii) `q_{t_k+1|t_k}` is the PIT predicted probability published at `t_k`. Nothing dated after `t_k` enters (L1, §12.6). The loop runs over the 191 refit dates (fits are sequential and not vectorizable; everything inside a month is vectorized).

**1-day scheme (P1, preferred design).** For every session `s` of the month `(t_k, t_{k+1}]`: the conditional variance `σ²_{i,s|s−1}` is obtained by running the GARCH filter with the **fixed** `θ_{i,k}` through the realized returns up to `s − 1` (one `lfilter` call per asset and month: daily PIT propagation, no refit inside the month); the portfolio weights are the buy-and-hold weights `w̃_{s−1}` drifted from `w_{t_k}` through `s − 1`. The one-day forecast distribution is the exact regime mixture of FHS: support `{μ_i + σ_{i,s|s−1} z_{j,i}}` over pool days `j`, with probability `q_{k'}/|Z_{k'}|` for each day `j` of pool `k'` (no Monte Carlo error at `h = 1`); `VaR`/`ES` come from the weighted version of the Spec 05 tail estimator (§8.3). Realized loss: `−w̃_{s−1}ᵀ r_s`. This yields **≈ 4 000 daily observations** (2011-01 → 2026-11).

**21-day scheme.** At each `t_k` the horizon is the actual month `h_k = #sessions in (t_k, t_{k+1}] ∈ [19, 23]` (the NYSE calendar is known ex ante), so windows are exactly **non-overlapping: 191 observations**. The forecast is FHS Monte Carlo (`M = MC_PATHS`, one regime draw from `q_{t_k+1|t_k}` per path, variance recursion from `σ²_{t_k+1|t_k}`); realized loss is the buy-and-hold loss of `w_{t_k}` over the month.

**Tests and power.** Kupiec POF and Christoffersen (1998) independence and conditional coverage at `α ∈ {0.95, 0.99}`; Acerbi–Székely (2014) `Z₂ = 1 − Σ_t L_t 1{L_t > VaR_t} / (T(1−α) ES_t)` (`E[Z₂] = 0` under correct ES, `Z₂ < 0` = risk under-estimated), one-sided p-value from its null distribution simulated by drawing realizations from each forecast distribution (`B = 1 000`, fixed seed; at `h = 1` draws share the month's regime draw, as in the model). Expected exceedances and approximate power of Kupiec at 5 % size against a doubled exceedance rate: `h = 1`, `T ≈ 4 000`: 200 expected at 95 % (power ≈ 1.00), 40 at 99 % (≈ 1.00); `h = 21`, `T = 191`: 9.6 at 95 % (≈ 0.75), 1.9 at 99 % (≈ 0.25 — stated as uninformative). Exact powers are computed in the report by binomial simulation.

**Comparisons.** Each scheme is also run with the unconditional FHS pool (`regime="none"`: one pool, no regime draw) to isolate the value of the regime layer, and at `h = 1` with the plain historical estimator on the trailing 756 sessions (Spec 05 baseline).

The backtest is cached (Parquet under `reports/cache/phase4_stress/`, keyed by `as_of` and a spec hash).

### 8.3 Weighted tail estimator

For a discrete distribution with losses `ℓ_j` and probabilities `π_j` (`Σπ_j = 1`), sorted by loss descending with cumulative tail mass `Π_j`: `VaR_α = ℓ_{j*}` with `j* = min{j : Π_j > 1 − α}`; `ES_α = (1/(1−α))[Σ_{j<j*} π_j ℓ_j + (1 − α − Π_{j*−1}) ℓ_{j*}]`. With equal weights it equals Spec 05 `historical_var_es` (test M9).

## 9. Determinism and numerical conventions

- One `numpy.random.Generator(DEFAULT_SEED)` per call, split with `spawn` into independent streams for regime draws, residual rows and copula draws; results are bitwise reproducible for a given `(seed, M, h_max)`. Increasing `M` extends, not reshuffles, existing paths (streams drawn in fixed blocks of `MC_BLOCK = 1 000` paths).
- Paths are simulated once for `h_max = 63` and truncated for shorter horizons (consistent across `h`).
- Memory: `M × h_max × N` float64 = 10 000 × 63 × 14 × 8 B ≈ 70 MB; simulated in blocks of `MC_BLOCK` paths.
- Simulated simple returns satisfy `> −1` by construction (log aggregation).

## 10. Contracts

### 10.1 Pure modules (`quant_os.simulation`)

```python
# episodes.py
class Episode(BaseModel): key: str; reference: str | None; search_start: date | None; search_end: date | None
                          start: date | None; end: date | None            # fixed dates override the search
class ResolvedEpisode(BaseModel): key; peak: date; trough: date; reference_drawdown: float; n_sessions: int
EPISODES: tuple[Episode, ...]
resolve_episode(ep, dates, reference_returns) -> ResolvedEpisode          # vectorized peak/trough

# stress.py
class StressResult(BaseModel): episode; label; cum_return; max_drawdown; worst_day; worst_5d; days_to_trough
                               contributions (N,); coverage; uncovered: tuple[str, ...]; constant_mix: dict
stress_replay(w, assets, episode, sessions, returns, *, coverage="cash_proxy", cash="SHY") -> StressResult

# shocks.py
class Shock(BaseModel): key; assets: tuple[str, ...]; returns: tuple[float, ...]; horizon: int = 21
class ShockResult(BaseModel): shock; label; cov_source; asset_returns (N,); pnl; pnl_band (2,); contributions (N,)
apply_shock(w, assets, shock, cov, *, mean=None) -> ShockResult
class ReverseStress(BaseModel): loss; distance; p_chi2_1; p_chi2_n; asset_returns (N,); contributions; realized_loss
reverse_stress(w, cov, loss, *, mean=None) -> ReverseStress

# garch.py
class GarchParams(BaseModel): asset; mu; omega; alpha; gamma; beta; nu | None; loglik; n_obs; converged; persistence
fit_gjr_garch(log_returns, *, dist="t", asset="") -> GarchParams
garch_filter(log_returns, params) -> tuple[FloatArray, FloatArray]          # (sigma2, z), lfilter
forecast_variance(params, sigma2_last, eps_last) -> float                  # σ²_{t+1|t}
simulate_variance(params, z_paths, sigma2_next) -> FloatArray              # closed-form affine recursion

# regime_mc.py
class MCSpec(BaseModel): kernel: Literal["gaussian","copula","fhs"] = "fhs"; regime: Literal["predicted","current","none"]
                         n_paths: int = MC_PATHS; horizon: int = 63; soft_pools: bool = False; garch_dist; seed
class MCPaths(BaseModel): as_of; assets; log_returns (M, h, N); states (M, months); kernel; pools_used; flags
simulate_regime_paths(q, transmat, n_months, n_paths, rng) -> IntArray     # (M, months)
simulate_paths(state, moments, window_log, spec, *, garch=None) -> MCPaths

# horizon_risk.py
class HorizonRisk(BaseModel): label; h; alpha; var; es; var_se; es_se; component_es (N,); references: dict
horizon_risk(paths, w, horizons=H, alphas=(0.95, 0.99)) -> list[HorizonRisk]
var_es_backtest(forecasts, realized, alpha) -> BacktestResult              # Kupiec, Christoffersen, Z2
```

### 10.2 API and I/O (`quant_os.api.stress`)

```python
current_portfolios(as_of, cache_dir) -> dict[str, tuple[tuple[str, ...], FloatArray]]   # Phase 5 cache, A2 dedupe
stress_report_inputs(as_of, *, settings=None) -> StressInputs   # returns panel, Σ_t, RegimeState, RegimeMoments, GARCH fits
stress_report(as_of, portfolios=None, *, mc=MCSpec(), episodes=EPISODES, shocks=SHOCKS) -> StressReport
regime_mc_scenarios(as_of, assets, *, h=1, mc=MCSpec()) -> ScenarioSet        # kind="regime_mc"
```

GARCH fits and the PIT backtest are cached under `reports/cache/phase4_stress/` (Parquet, git-ignored, keyed by `as_of` and a spec hash like the Phase 5 cache).

### 10.3 Spec 06 Rev 4 (additive)

`ScenarioSet.kind` gains `"regime_mc"`; scenarios are `h = 1` simulated **simple** returns (one session drawn per path at the first simulated session, i.e. under `q_{t+1|t}` and `σ_{t+1|t}`). Because regimes are **sampled** from `q`, scenarios are equally weighted: no probability field is needed and every Spec 06 consumer is unchanged (Q14). `optimization_inputs(..., scenarios="regime_mc")` becomes available; existing defaults (`"historical"`) are bitwise unchanged.

## 11. Edge cases

| # | Case | Behaviour |
|---|---|---|
| E1 | Episode window before an asset's listing | `coverage` rule (§4.2); flag; `strict` raises `DataIntegrityError` |
| E2 | Episode search interval without a drawdown (monotone up) | `ResolvedEpisode` with `reference_drawdown = 0`, skipped with a warning |
| E3 | Weight on an asset absent from the shock covariance | `ValueError` (assets must match; canonical order as Spec 06) |
| E4 | `Σ_FF` singular / ill-conditioned (e.g. `IEF`, `TLT` both shocked with `ρ ≈ 0.95`) | `pinv` + `NumericalWarning`, `cond` reported |
| E5 | Shock inconsistent with `x > −1` | `ValueError` |
| E6 | Reverse stress with `wᵀΣw = 0` (all cash-like with zero variance) | `NumericalError` |
| E7 | GARCH: non-stationary or boundary fit (`β → 1`, `α → 0`) | constraint at `1 − 1e-6`; `persistence` reported; IGARCH-like fits flagged |
| E8 | GARCH: constant or too-short series (< `GARCH_MIN_OBS = 500`) | `InsufficientDataError`; the asset falls back to an EWMA filter (`λ` from Spec 04) with a flag |
| E9 | Regime pool < `MC_MIN_POOL` | unconditional pool + flag (§6.2) |
| E10 | `q_{t+1|t}` with zero entries | those states never drawn; no special case |
| E11 | Single-asset portfolio, zero weights | well defined; contributions zero for zero weights |
| E12 | NaN inside an estimation window after listing | `DataIntegrityError` (Spec 00 NaN policy: no fill) |
| E13 | `h > 63` | `ValueError` (paths simulated to `h_max`) |
| E14 | `K = 1` (`regime="none"`) | reduces to an unconditional FHS / copula / Gaussian simulation |

## 12. Tests

### 12.1 Episodes and replays (`tests/math_properties/test_stress.py`)

| # | Property |
|---|---|
| S1 | Peak/trough search equals a loop oracle on random walks (hypothesis); the window is `(peak, trough]`; the resolved reference drawdown equals the series' max drawdown in the interval |
| S2 | Buy-and-hold identity: `Σ_i c_i = V_{T_e} − 1` to `1e-12`; equals Spec 10 `replay` with one decision and `close_t` |
| S3 | Linearity: `V(λw₁ + (1−λ)w₂) = λV(w₁) + (1−λ)V(w₂)` (buy-and-hold is linear in weights) |
| S4 | Coverage rules: `cash_proxy` with all assets covered equals the plain replay; `exclude` renormalizes; `strict` raises |
| S5 | Single asset `w = e_i` reproduces the asset's cumulative return and drawdown |

### 12.2 Shocks and reverse stress (`test_shocks.py`)

| # | Property |
|---|---|
| H1 | Conditional mean equals the closed form on random SPD `Σ`; shocked assets returned exactly |
| H2 | Diagonal `Σ` ⇒ no spill-over (`E[ℓ_U | ℓ_F] = m_U`) |
| H3 | Perfect correlation within `F ∪ {i}` ⇒ asset `i` moves by `β_{iF}` exactly |
| H4 | Reverse stress: `wᵀℓ* = −L*` exactly; `d*` minimal (no random feasible `ℓ` has lower Mahalanobis norm, hypothesis); scale: `ℓ*(cΣ) = ℓ*(Σ)`, `d*(cΣ) = d*/√c` |
| H5 | Conditional covariance PSD; band contains the conditional mean |

### 12.3 GARCH (`test_garch.py`)

| # | Property |
|---|---|
| G1 | `lfilter` variance path equals the sequential loop oracle to `1e-12` (hypothesis over parameters) |
| G2 | Closed-form simulated variance (§7.3) equals the loop oracle on random `z` paths |
| G3 | Parameter recovery on simulated GJR paths (`T = 5 000`, 20 seeds): mean estimates within 2 standard errors (slow) |
| G4 | `γ = 0` reduces to GARCH(1,1); `α = γ = 0` gives constant variance `ω/(1 − β)` |
| G5 | Standardized residuals of the true model have unit variance; stationarity constraint respected at the optimum |
| G6 | PIT: perturbing returns after `t` leaves `σ²_{≤t+1|t}` unchanged |

### 12.4 Regime Monte Carlo and horizon risk (`test_regime_mc.py`)

| # | Property |
|---|---|
| M1 | Regime draws: empirical first-month frequencies → `q` and transition frequencies → `A` (χ² test, `M = 200 000`, slow); `regime="current"` constant state |
| M2 | Determinism: same seed ⇒ bitwise identical paths; `M` extension keeps the first paths |
| M3 | `K = 1`, `gaussian` kernel, `h`: simulated log-return mean and covariance → `h·μ`, `h·Σ` (tolerance from MC error) |
| M4 | Gaussian kernel, constant `w`: simulated `ES_h` within 3 MC s.e. of the analytic log-normal-approximate value |
| M5 | FHS with `α = γ = 0`, `β = 0`: equals an iid bootstrap of the pool rows (same `rng`) |
| M6 | Simulated simple returns `> −1`; `horizon_risk` truncation consistent (`h = 1` of the `h = 63` paths) |
| M7 | ES ≥ VaR; component ES sums to ES (Spec 05 identity) |
| M8 | Regime monotonicity sanity: with `q = e_{K−1}` (certain stress) the 21-day ES of `60/40` exceeds that with `q = e_0` on the production pools (integration) |

### 12.5 Backtest (`test_horizon_backtest.py`)

Kupiec reproduces Spec 05 `kupiec_pof`; Christoffersen LR_ind equals a hand-computed transition-count oracle and is 0 for an iid-looking alternating fixture; `Z₂` on correctly specified simulated data has size ≈ 5 % (slow, 200 reps); on under-dispersed forecasts it rejects. M9: the weighted tail estimator with equal weights equals `historical_var_es`; with integer weights it equals the estimator on the replicated sample. M10: the exact 1-day FHS mixture VaR/ES equals the limit of the Monte Carlo estimate (within 3 MC s.e., `M = 200 000`).

### 12.6 Look-ahead and dirty data (CLAUDE.md rules 3–4)

- L1: every forecast at `τ` is unchanged when returns or regime inputs after `τ` are perturbed (GARCH parameters, filter, pools and their labels, `q`, `Σ_t`); the 1-day forecast for session `s` is unchanged when returns from `s` on are perturbed.
- L2: episodes use only the lake; their windows do not depend on any decision date.
- Dirty data: leading / interior NaN (E12), late listing (E1, E8), singular `Σ_FF` (E4), single-asset universe, zero-variance asset (E6, E8), short series, `q` with zeros (E10).

### 12.7 Integration (`tests/integration/test_stress_pipeline.py`)

Synthetic end-to-end on a fake lake (episodes, shocks, MC with all kernels, scenario set into Mean-CVaR); `regime_mc_scenarios` accepted by Spec 06; default `optimization_inputs` bitwise unchanged; real-cache report run (`slow`, skipped without cache).

## 13. Report (`quant_os.viz.stress`, `scripts/run_stress_phase4.py`)

CLI: `--as-of`, `--out`, `--cache-dir`, `--cache-only`, `--rebuild-cache`, `--paths`, `--kernel`, `--no-backtest`. Writes `reports/stress_phase4.html` and CSVs `stress_episodes.csv`, `stress_shocks.csv`, `stress_reverse.csv`, `stress_horizon_risk.csv`, `stress_backtest.csv`, `garch_params.csv`.

| Section | Content |
|---|---|
| Summary | current regime (`p_{t|t}`, `q_{t+1|t}`), headline 21-day ES99 per portfolio, worst historical episode per portfolio |
| Episodes | heatmap portfolio × episode (cumulative return), drawdown paths per episode, contribution bars, coverage flags, constant-mix sensitivity |
| Shocks | table portfolio × shock under `Σ_t` / `Σ_calm` / `Σ_stress`; propagated asset moves; band |
| Reverse stress | `d*`, plausibility, scenario asset moves for `L* = 10 %, 20 %` |
| GARCH | parameter table, persistence, half-life, current `σ_{t+1|t}` vs long-run vol; raw vs filtered tail dependence (Spec 05 Q9) |
| Monte Carlo | regime path distribution, fan of portfolio wealth, VaR/ES term structure `h ∈ H` by kernel vs references; component ES |
| Backtest | exceedance plots, Kupiec / Christoffersen / `Z₂` per kernel and horizon |
| Optimizer hook | Mean-CVaR / ES risk-budgeting weights on `historical` vs `regime_mc` scenarios at `t` (one date, illustrative) |
| Caveats | §14 |

## 14. Caveats (stated in the report)

1. Historical episodes are few and overlap in kind; replaying today's weights through them assumes today's asset behaviour resembles theirs (ETF composition, rate levels).
2. Shock propagation is linear-Gaussian in log returns: it ignores tail dependence and non-linear effects; it is a consistency device, not a forecast.
3. Regime pools mix sessions that were classified with hindsight-free (filtered) probabilities of a model estimated with full data up to `t` (Spec 08 R3): within-`t` in-sample, not look-ahead.
4. The stress pool is dominated by 2008 and 2020; the simulated stress regime inherits their shape.
5. FHS cannot generate residual cross-sections never seen in the pool; GARCH extends magnitudes but not new joint patterns.
6. Multi-horizon ES at 99 % with `M = 10 000` has MC error of a few percent; standard errors are shown.
7. The 63-session horizon spans ≥ 3 regime months but no rebalancing: it is the risk of not trading, not the risk of the strategy.

## 15. Open questions (owner to decide)

| # | Question | Proposal |
|---|---|---|
| Q1 | Episode set. | The 8 episodes of §4.1 (GFC full and from Lehman, euro 2011, taper 2013, Q4 2018, COVID, 2022, tariffs 2025). Data-derived peak→trough within search intervals; `taper_2013` on TLT (rates shock), all others on SPY. |
| Q2 | Episode definition: peak-to-trough vs fixed calendar windows. | **Peak-to-trough of a reference series** (reproducible from the lake, no hand-typed dates), with `gfc_lehman` as the only fixed window. Spec 10 calendar windows stay for realized performance. |
| Q3 | Coverage before listing (EMB in the GFC window). | **`cash_proxy`** (uncovered weight earns SHY until listing), flagged; no synthetic proxy series (a regression proxy would invent history). |
| Q4 | Hypothetical shock library and horizon. | The 8 shocks of §5.1 at `h = 21` sessions, magnitudes in the range of the historical 21-day 1st percentiles of the proxy ETFs (calibration table in the report). Owner may add or rescale shocks. |
| Q5 | Covariance for shock propagation and reverse stress. | Report `Σ_t`, `Σ_calm`, `Σ_stress`; **headline `Σ_stress`** (Spec 08 `cov[K−1]`, NIW-shrunk) because shocks are stress events; zero conditional mean. |
| Q6 | Within-regime kernel and pool assignment. | **`fhs` headline** (GJR-GARCH + bootstrapped residual cross-sections per regime, hard `argmax` assignment of in-sample filtered probabilities); `gaussian` and `copula` (GARCH-filtered t copula + GPD margins) as comparisons; soft (weighted) pools as sensitivity. |
| Q7 | Horizons. | `H = {1, 10, 21, 63}` sessions (day, MAR33 reference, month = one regime step, quarter). |
| Q8 | Rebalancing inside the horizon / window. | **Buy-and-hold** (risk of the decision until the next rebalance); constant-mix reported for historical episodes only. |
| Q9 | Number of paths. | `MC_PATHS = 10 000` (headline), report MC standard errors; `--paths` to raise to 50 000. |
| Q10 | Estimation window for GARCH and pools. | **Full PIT history** to `t` (≈ 19 years, complete cases from 2007-12-20), so the stress pool contains more than one crisis. Rolling 10-year window as sensitivity. |
| Q11 | GARCH specification. | **GJR-GARCH(1,1), Student-t QMLE**, constant mean, stationarity imposed (P3), own `numpy`/`scipy` implementation (`lfilter` filter), no `arch` dependency (`arch` as a dev-only reference test, like `hmmlearn` in Spec 08). EWMA fallback for short series. |
| Q12 | Scope of the PIT backtest and use of stress in allocation. | Monthly PIT backtest for `h ∈ {1, 21}` on the headline portfolios (Kupiec, Christoffersen, Acerbi–Székely `Z₂`), cached. Stress results are **reported only** — no stress constraint in the optimizers in this spec. |
| Q13 | Portfolios in the report. | All 29 distinct trials + benchmarks in CSVs; 8 headline portfolios in figures (§3). |
| Q14 | Optimizer hook. | Spec 06 Rev 4: `ScenarioSet.kind = "regime_mc"` (equally weighted, `h = 1`), opt-in `optimization_inputs(..., scenarios="regime_mc")`; defaults bitwise unchanged. Report shows Mean-CVaR / ES-RB at `t` on both scenario sets; no re-run of the Phase 4/5 histories with it. |

## 16. Implementation plan and acceptance

1. Constants (`core.constants`, Spec 09 block: `MC_PATHS`, `MC_BLOCK`, `MC_MONTH_SESSIONS`, `MC_MIN_POOL`, `MC_HORIZONS`, `GARCH_MIN_OBS`, `GARCH_INIT_WINDOW`, stress/shock libraries).
2. `simulation.episodes`, `stress` + S-tests.
3. `simulation.shocks` + H-tests.
4. `simulation.garch` + G-tests.
5. `simulation.regime_mc`, `horizon_risk` + M-tests, backtest tests.
6. Spec 06 Rev 4 (`regime_mc` scenarios) + integration test.
7. `api.stress`, `viz.stress`, `scripts/run_stress_phase4.py`, cache.
8. Run the report (`--cache-only` for Phase 5 weights; GARCH/backtest cache built once), full suite.
9. `ROADMAP.md` Phase 4 items 3–4 ticked; **Phase 4 closed**; CHANGELOG.

Acceptance: all tests green; report reproducible from cache with fixed seed; every number in the summary traceable to a CSV.

## 17. Decisions log

**2026-12-10 — APPROVED** with Q1–Q14 as proposed and three owner precisions:

| # | Precision | Where |
|---|---|---|
| P1 | 1-day backtest: monthly re-estimation at `t_k`, every session of the next month evaluated with the GARCH filter propagated day by day PIT (≈ 4 000 daily observations); 21-day evaluated on the 191 non-overlapping months. Observations and Kupiec power stated. | §8.2 |
| P2 | FHS resamples whole days (synchronous cross-sections of standardized residuals of all assets). In the backtest, GARCH parameters and pool regime labels are strictly PIT up to `t_k`. | §6.2, §7.3, §8.2 |
| P3 | Variance stationarity `α + γ/2 + β < 1` imposed in the GJR fit (`π ≤ 0.999`, by parametrization); headline Mahalanobis covariance of reverse stress = `21·Σ_stress`. | §5.3, §7.1 |

Resulting adjustments (part of this approval): pool labels are the **real-time PIT labels** `argmax p_{τ|τ}` of the Spec 08 PIT history instead of the in-sample filtered path of the `t` model (P2 makes the two coincide in spirit; the real-time version is the strictly PIT one and avoids an HMM refit per `t_k`); regime moments for the `gaussian` kernel and `Σ_calm/Σ_stress/Σ_mix` use Spec 08 `regime_moments` with the same PIT weights; the 21-day horizon of the backtest is the actual month length `h_k ∈ [19, 23]`; the 1-day forecast is the exact FHS mixture (no MC error); the backtest adds the unconditional-pool and 756-session historical comparisons. Spec 06 Rev 4 (§21 of Spec 06) approved together.

**2026-12-10 — Rev 1 (implementation findings) APPROVED:**

| # | Change | Why | Where |
|---|---|---|---|
| R1 | Pools rescaled to unit second moment `1/√E_k[z²]` (not unit variance around the pool mean) | Pool means are not zero (−0.03 to −0.07); the variance recursion uses `z²`, so the second moment is the quantity that must be 1 | §7.3 |
| R2 | Leverage recalibrated per pool, `γ' = γ·(1/2)/κ_k` | With fitted `γ` the empirical left skew gives `π_eff ≈ 1.00–1.02` (SPY, HYG): simulated SPY vol rose from 28 % to 35 % over 63 sessions and 21-day ES 99 % of 60/40 was 21 %. With `γ'` the vol decays toward its 17 % long-run level and ES 99 % 21d is 17.6 %. Keeps P3 (stationarity) meaningful under FHS | §7.1, §7.3 |
| R3 | Backtest refits warm-start only, default starts as fallback | Cold 3-start fits cost ≈ 0.6 s/asset; warm-only ≈ 0.05 s, so the 191-month backtest runs in ≈ 10 min instead of ≈ 30 min. | §8.2 |
| R4 | Duplicate portfolios dropped by identical weights at `t` (39 distinct), not by Spec 10 TE clusters | Stress metrics depend only on today's weights | §3 |
