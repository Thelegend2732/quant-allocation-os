# Spec 11 — Backtest Overfitting (CSCV / CPCV, PBO, DSR, MinTRL) and Trading Frictions (Slippage, Impact)

| Field | Value |
|---|---|
| Status | **APPROVED — 2026-12-09** (Q1–Q11 as proposed, owner adjustments B1–B3 in §16) |
| Packages | `quant_os.backtest` (`cv`, `overfitting`, `frictions`, `selection`; additions to `inference`, `costs`), `quant_os.data.loaders` (additive `load_ohlcv`), `quant_os.viz.robustness`, `scripts/run_robustness_phase5.py` |
| Depends on | Spec 00 (conventions, §4.4 execution), Spec 01 (OHLCV in `market_observations`), Spec 04 (EWMA), Spec 08 (PIT regime probabilities), **Spec 10** (replay engine, timing T1–T5, strategy universe, samples, A1–A4, duplicate clusters, Phase 5 cache) |
| Delivery | **Phase 5, part 2** — roadmap item 2 (CPCV with purging and embargo), the slippage / per-asset half of item 3, and the re-optimizing half of item 1 (walk-forward selection). Closes Phase 5. |
| References | Bailey, Borwein, López de Prado & Zhu (2017) *The probability of backtest overfitting*, J. Computational Finance 20(4) (CSCV, PBO); López de Prado (2018) *Advances in Financial Machine Learning*, ch. 7 and 12 (purging, embargo, CPCV paths); Bailey & López de Prado (2012) *The Sharpe ratio efficient frontier*, J. Risk 15(2) (PSR, MinTRL); Bailey & López de Prado (2014) *The deflated Sharpe ratio*, J. Portfolio Management 40(5) (DSR, `N̂`); Lo (2002); Mertens (2002); Almgren, Thum, Hauptmann & Li (2005) *Direct estimation of equity market impact*, Risk; Tóth et al. (2011) *Anomalous price impact and the critical nature of liquidity*, PRX (square-root law); Frazzini, Israel & Moskowitz (2018) *Trading costs* |

---

## 1. Purpose and scope

Spec 10 answered "what did each fixed configuration earn, net of linear costs, and is any variant significantly better than its baseline?". Spec 11 answers the two questions a reviewer asks next:

1. **Overfitting.** If a researcher had picked the best-looking of the Phase 3–4 configurations on one part of history, how would that pick have done on the rest? (PBO, degradation, CPCV path distribution, DSR with an effective number of trials, MinTRL.)
2. **Frictions.** How much of each configuration's edge survives realistic trading: per-asset spreads, volatility-dependent slippage, size-dependent market impact, and a faster (open-of-`t+1`) execution?

**Non-goals.** Re-estimating any Phase 3–4 model inside folds (§3, Q1). New allocation designs. Intraday execution algorithms, order splitting across days, borrow/short costs, taxes. Live spread data (no quote data in the lake: spreads are modelled, §8). Monte Carlo and stress replays (Spec 09).

## 2. Notation (in addition to Spec 10 §2)

| Symbol | Meaning |
|---|---|
| `M` | number of distinct trials (after Spec 10 A2 duplicate clustering) |
| `X ∈ ℝ^{T×M}` | daily **net** excess returns `R^c_d − r_f,d` of the trials on the common sample, complete holding periods only (§4.1) |
| `S`, `k` | number of contiguous blocks; number of test (OOS) blocks per split |
| `B_1 … B_S` | blocks: unions of whole holding periods `H_k` (Spec 10 §2) |
| `c = (J, J̄)` | a split: test blocks `J̄`, `|J̄| = k`; training blocks `J` = the rest minus embargo |
| `e` | embargo length (sessions) removed from training after each test block |
| `ŜR_n(·)` | daily Sharpe of trial `n` on a set of sessions, `mean/std` (ddof 1), annualized `√252` for display only |
| `n*_c` | trial with the best training Sharpe in split `c` |
| `ω̄_c`, `λ_c` | relative OOS rank of `n*_c` and its logit |
| `Δw_{i,k}` | traded weight of asset `i` at fill `f_k`: `w_{i,k} − w̃_{i,f_k}` (drifted, A3) |
| `σ_{i,t}` | PIT daily volatility of asset `i` known at the close of `t` (§8.2) |
| `ADV_{i,t}` | PIT mean daily dollar volume (raw close × raw volume) of asset `i` over the 20 sessions ending at `t` |
| `A` | portfolio size (AUM, USD) for the impact model |

## 3. Design choice: selection-based CSCV on PIT realized returns, not refit-per-fold (Q1)

Two readings of "CPCV" exist:

- **(R) Refit per fold** (López de Prado 2018 ch. 12): for each split, re-estimate the models on the training blocks and predict the test blocks. Rejected here:
  1. Training blocks lie **after** test blocks in most splits. Every Phase 3–4 estimator (rolling Σ, expanding-window HMM, BL posterior) would then use information from after the test period to produce test-period weights. That is exactly what CLAUDE.md rule 3 forbids; purging and embargo remove label overlap, not this.
  2. Cost: one Phase 4 rebuild takes ≈ 28 min (Spec 10 cache log); `C(16, 8) = 12 870` splits is not feasible, and fewer splits do not give a PBO distribution.
  3. The Phase 3–4 models have no free parameters tuned on returns: the "fit" that can overfit is the **researcher's choice among configurations**, which is what PBO measures.
- **(S) Selection-based CSCV** (Bailey et al. 2017), **proposed**: the trials are the fixed PIT configurations of Spec 10; their realized daily net returns form the matrix `X`; the "model" is `argmax_n ŜR_n` on the training blocks; the test is its rank on the test blocks. Each weight in `X` is already point-in-time (Spec 10 T1), so no model sees the future. Purging and embargo (§5) handle the serial dependence of returns across block boundaries.

The genuinely **re-optimizing walk-forward** the roadmap asks for (item 1) is delivered PIT by §7 (walk-forward selection), not by refitting inside CV folds.

## 4. Inputs

### 4.1 Trial matrix

- Source: the Spec 10 Phase 5 cache (`schedules.parquet`) replayed by `backtest.replay` with the cost model of the run (§8). No new allocation call; `--cache-only` works as in Spec 10.
- Sample: **common** (decisions 2010-12-31 → 2026-11-30). **Complete holding periods only**: the partial final period (4 sessions, Spec 10 Rev 1 R1) is dropped so that every block is a union of whole periods. This gives 191 periods and ≈ 4 000 sessions.
- Trials: the **29 distinct** series of Spec 10 A2 (25 Phase 4 strategies after collapsing the `w_eq` cluster, plus 60/40, EW, SPY, SHY), each a cluster representative. Secondary family: Phase 4 only (25). Q4.
- Excess over `r_f` (DTB3, Spec 10). Ranking metric: **net Sharpe at the headline cost model** (§8.5; 10 bp linear in the base run). Q5.
- Full sample (226 complete periods): only `(a)` × 4 methods × 2 presets + benchmarks; run as a secondary family.

### 4.2 Integrity

`X` must be finite (`DataIntegrityError` otherwise, Spec 10 §5.3). A trial with zero variance on a training set has an undefined Sharpe and raises `NumericalError`. `M ≥ 2`, and `S` ≤ number of holding periods, are required (`ValueError` / `InsufficientDataError`).

## 5. Partition, splits, purge and embargo (`quant_os.backtest.cv`, pure)

### 5.1 Blocks

The `P` complete holding periods are split into `S` contiguous groups with sizes differing by at most one period (`numpy.array_split` on period indices). With `S = 16`, `P = 191`: 15 blocks of 12 periods and one of 11 (≈ 1 year each). A session belongs to exactly the block of its holding period; the fill-day return belongs to the **previous** period (Spec 10 T2), so blocks never cut a period.

### 5.2 Splits (CSCV) and paths (CPCV)

- **Splits:** all `C(S, k)` subsets `J̄` of `k` test blocks. CSCV uses `k = S/2` (training and test of equal size, Bailey et al. 2017). `S = 16, k = 8` gives **12 870** splits; each block is a test block in `C(S−1, k−1) = 6 435` of them.
- **Paths:** the test blocks of all splits form `φ = (k/S)·C(S, k) = C(S−1, k−1)` **CPCV paths**, each covering every block exactly once (López de Prado 2018 §12.4). Path assignment is deterministic: splits are taken in lexicographic order, and the `j`-th split that tests block `b` gives block `b` of path `j`. Each path is a full-length out-of-sample series of the **selection rule** "use the trial that was best on the training blocks". With `S = 16, k = 8` that is 6 435 paths.
- Splits are an `(C(S,k) × S)` boolean matrix built by `itertools.combinations` over block indices (a small discrete set, non-temporal, allowed by CLAUDE.md rule 2 with a comment).

### 5.3 Purge and embargo

- **Purge.** Remove from training every session whose holding period overlaps a test block. Because blocks are unions of whole holding periods (§5.1), the purge set is **empty by construction**. This is asserted, not assumed (test C3). Spec 10 T1 also guarantees that no test-period weight used test-period returns.
- **Embargo** (Q3, B2). Remove from training (IS) the first `e` sessions after the end of each test block, `e = 21` (one holding period) by default, sensitivity `e ∈ {0, 63}`. The embargo applies **to IS only**: test (OOS) blocks are never shortened, so the 6 435 CPCV paths cover every session of the sample with no gap. It covers the **residual serial dependence** that whole-period blocks do not remove: volatility clustering and drawdown persistence of returns, and the persistence of the state behind the weights (HMM filtered probabilities `p_{t|t}`, rolling 252-session covariances, EWMA terms), which makes the first weeks after a test block statistically close to it.
- In short: **purge = ∅ by construction** (cuts on holding-period boundaries, asserted by C3); **embargo = IS-only**, `e ∈ {0, 21, 63}`.
- Training sets of different splits therefore differ slightly in length. Each Sharpe uses its own `n`.

### 5.4 Vectorized Sharpe per split

Per trial and block, precompute sufficient statistics on the **head** (first `e` sessions) and the **tail** (the rest) of every block: `n`, `Σx`, `Σx²`. Arrays are `(S × 2 × M)`. The training statistic of split `c` is:

```
stat_train(c) = Σ_b [J_cb · (tail_b + head_b · (1 − E_cb))]      E_cb = 1 if block b−1 is a test block of c
stat_test(c)  = Σ_b J̄_cb · (head_b + tail_b)
```

These are matrix products `(C × S) @ (S × M)`. `ŜR = (Σx/n) / √((Σx² − (Σx)²/n)/(n − 1))`. There is no loop over splits or dates. With 12 870 × 16 × 29 the cost is negligible; `S = 20` (184 756 splits) is still under 1 s.

## 6. Overfitting diagnostics (`quant_os.backtest.overfitting`, pure)

### 6.1 PBO (Bailey et al. 2017)

For each split `c`:

```
n*_c = argmax_n ŜR_n(J_c)                                   (ties: lowest trial index, deterministic)
ω̄_c = rank(ŜR_{n*_c}(J̄_c) among {ŜR_n(J̄_c)}_n) / (M + 1)   (ascending ranks 1…M, average for ties)
λ_c = ln(ω̄_c / (1 − ω̄_c))
PBO = (1 / C) Σ_c 1{λ_c ≤ 0}
```

`PBO` is the probability that the in-sample winner ranks at or below the OOS median. Under no skill (iid trials) `E[PBO] ≈ 0.5`. A dominant true edge gives `PBO → 0`.

### 6.2 Reported diagnostics

| Diagnostic | Definition |
|---|---|
| Logit distribution | histogram of `{λ_c}`, mean, median, share `λ_c ≤ 0` (= PBO) |
| Degradation | OLS of `ŜR_{n*}(J̄_c)` on `ŜR_{n*}(J_c)` across splits: slope, intercept, `R²` (Bailey et al. Fig. 6). Negative slope = the better it looked, the worse it did. |
| Probability of OOS loss | `P[ŜR_{n*}(J̄_c) < 0]` |
| Rank stability | mean and distribution over splits of the Spearman correlation between `ŜR_n(J_c)` and `ŜR_n(J̄_c)` across all `M` trials |
| Selection frequency | share of splits in which each trial is `n*_c` (who wins in-sample, and how often) |
| Stochastic dominance | ECDF of `ŜR_{n*}(J̄_c)` vs the ECDF of the OOS Sharpe of a trial drawn uniformly at random. First-order dominance of the latter = selection destroys value. |
| CPCV paths | distribution over the `φ` paths of the annualized Sharpe, CAGR and MDD of the selection rule; median, 5–95 % band, `P[SR_path < SR_60/40 on the same path]` |

The path series concatenate the selected trial's **daily** returns block by block. Switching trials at a block boundary has no extra cost in this diagnostic; that cost is real only in §7.

## 7. Walk-forward selection (`quant_os.backtest.selection`, pure) — re-optimizing walk-forward (Q10)

A PIT meta-strategy that re-optimizes at every decision date, closing roadmap item 1:

```
at each t_k:  n*(t_k) = argmax_n  ŜR_n(net returns on (t_k − L, t_k])      L = 36 months (756 sessions)
              w_k^WFS = w_k^{(n*(t_k))}                                   (that trial's own weights at t_k)
```

- Inputs at `t_k` are realized returns through the close of `t_k` and the trials' own PIT weights at `t_k`, so there is no look-ahead (test W1).
- **Warm-up (B3).** The first WFS decision is `t_36`: the first `t_k` with `L = 36` months (756 sessions) of realized net returns for every trial (2014-01-31 on the common sample: the first net return is dated 2011-01-04, so 2013-12-31 has only 753 sessions; erratum to the earlier "2013-12-31" estimate, definition unchanged). WFS has **no position before `t_36`**. Every comparison involving WFS (metrics, ΔSR tests, DSR, wealth curves) uses the **common subsample from `t_36` onward**, with every other trial and benchmark replayed from the same first decision.
- Replayed by `backtest.replay` from the composed `WeightSchedule`, so trial switches pay real turnover and costs (Spec 10 A3).
- Reported like a Spec 10 strategy (headline metrics, ΔSR vs 60/40 and `w_eq` with the LW test, own PSR). For DSR it is **one more trial** and is reported in a **separate row/block with `N = 30`** (the 29 distinct trials + WFS, `V[ŜR]` over those 30 on the `t_36` subsample). The main DSR table stays at `N = 29` (§9.2).
- Sensitivity `L ∈ {12, 36, 60}` months, ranking metric gross vs net.

## 8. Trading frictions (`quant_os.backtest.frictions`; `costs` extended)

### 8.1 Cost decomposition

Costs are charged at each fill `f_k` on the traded vector `Δw_k` (drifted, A3) and applied exactly as in Spec 10 §6: `R^c_{f_k} = (1 + R_{f_k})(1 − cost_k) − 1`. The initial purchase is charged one side (Spec 10 T4):

```
cost_k = Σ_i |Δw_{i,k}| · [ c_i·m_{r(t_k)}            (L) linear half-spread + fees, per side
                           + κ · σ_{i,t_k}             (V) volatility slippage
                           + Y · σ_{i,t_k} · √(|Δw_{i,k}| · A / ADV_{i,t_k}) ]   (I) market impact, square-root law
```

- `c_i` is in decimal per dollar traded (per side). `κ` and `Y` are dimensionless. `σ_{i,t_k}` is daily. `A` is in USD (`A · |Δw|` is the dollar amount traded; a constant capital base, not compounded wealth, stated).
- Every component uses only information known at the close of `t_k` (`σ`, `ADV`, regime): rows `≤ t_k` of the panels, **never `t_k + 1`** (B1, test K4). The traded amount `Δw` is realized at `f_k`; that is accounting, not a decision. A traded asset with NaN `σ` or `ADV` raises `DataIntegrityError` (never silently zero).
- `(L)`, `(V)` and `(I)` are reported **separately and cumulatively** (§8.5), so the erosion of each component is visible.
- Components (L) and (V) are linear in `|Δw|`; (I) is `∝ |Δw|^{3/2}`.

### 8.2 Inputs

| Input | Definition | Source |
|---|---|---|
| `σ_{i,t}` | zero-mean EWMA daily volatility, half-life 21 sessions, of simple total returns on sessions `≤ t`: `σ²_t = Σ_{s≤t} λ^{t−s} r_s² / Σ_{s≤t} λ^{t−s}` over observed returns (NaN-aware), computed with `scipy.signal.lfilter` (no date loop); NaN with fewer than 21 observations | `load_returns` |
| `ADV_{i,t}` | mean over the 20 sessions `≤ t` of `close × volume`, both **raw** (unadjusted; same-day dollar volume, so splits cancel and dividends do not enter); NaN with fewer than 20 observations | **new** `load_ohlcv` (§10.1) |
| `r(t_k)` | PIT regime label at `t_k`: argmax `p_{t|t}` of the monthly-refit history (Spec 10 §9.1, L3) | Phase 5 cache `regimes.parquet` |
| `c_i` | per-asset half-spread table (§8.3) or uniform `c` | constants |

### 8.3 Linear component (L)

- **Uniform grid (headline, continuity with Spec 10):** `c ∈ {0, 5, 10, 25, 50}` bp per side, **10 bp headline**. With `κ = Y = 0` and `m ≡ 1` this reproduces Spec 10 `net{c}` exactly (test K1).
- **Per-asset tiers (sensitivity).** An assumption documented as such: no quote data in the lake.

  | Tier | Assets | `c_i` per side |
  |---|---|---|
  | 1 | SPY, IEF, SHY, TLT, GLD | 2 bp |
  | 2 | EFA, EEM, IWM, LQD, TIP, VNQ | 4 bp |
  | 3 | HYG, EMB, DBC | 8 bp |

  The values include a commission/fee buffer over typical quoted half-spreads (Frazzini et al. 2018 report realized costs above quoted spreads).
- **Regime multiplier** `m_r` (sensitivity only): `m = (calm 1, neutral 1, stress 2)` and `(1, 1.5, 3)`. It is kept apart from (V) because σ already rises in stress; the two together would double count.

### 8.4 Volatility slippage (V) and impact (I)

- `(V)` grid `κ ∈ {0, 0.02, 0.05, 0.10}`, **headline `κ = 0.05`**. Illustrative per-side cost at `κ = 0.05`: SPY (σ ≈ 1.1 %/day) ≈ 5.5 bp; IEF (0.4 %) ≈ 2 bp; SHY (0.05 %) ≈ 0.3 bp. A flat `c` overcharges SHY and undercharges EEM/DBC in stress; (V) corrects both.
- `(I)` square-root law with `Y = 0.5` (lower end of the 0.5–1 range of Tóth et al. 2011 and Almgren et al. 2005), AUM grid `A ∈ {10⁷, 10⁸, 10⁹, 10¹⁰}` USD. Output: **capacity curve** of net Sharpe vs `A`, and the `A` at which each strategy's net Sharpe falls below that of 60/40 (or to 0).
- Caveat stated in the report: ETF impact is overstated by on-screen ADV (creation/redemption gives access to the underlying basket's liquidity). (I) is therefore an upper bound for the larger ETFs.

### 8.5 Break-even and erosion tables

- **Erosion table** per strategy: `SR_gross → +L → +V → +I(A)`. Columns: ΔSR per component and annual cost drag `252 · mean(R_gross − R_net)` in bp/year.
- **Break-even costs** (uniform linear `c`, `κ = Y = 0`):
  - vs its Spec 10 baseline, vs 60/40 and vs EW: `c*` solving `SR_net(s; c) = SR_net(B; c)`, both paying `c`;
  - absolute: `c₀` solving `SR_net(s; c) = 0`.

  Each is solved exactly with `scipy.optimize.brentq` on `[0, 500]` bp, not by grid interpolation as in Spec 10. The result is `+∞` if there is no root (strategy dominant at every cost), or NaN if the strategy is already behind at `c = 0`, or for a duplicate of its baseline (Spec 10 R8 rule). The same is reported for κ with `c` at headline.

### 8.6 Open-of-`t+1` execution (Spec 00 §4.4 variant, Q9)

`execution="open_t1"`: the fill happens at the **open** of `f_k`. The fill day is split into an overnight leg (close `t_k` → open `f_k`, earned by the old drifted weights) and an intraday leg (open → close `f_k`, earned by `w_k`). Costs are paid at the open.

Open and close are put on the **same total-return basis** as Spec 01 §3.1 (`R_t = (C_t s_t + D_t)/C_{t−1} − 1`, raw close `C`, split factor `s`, cash dividend `D` on the ex-date):

```
1 + ON_t = (O_t s_t + D_t) / C_{t−1}                 overnight: split and ex-dividend happen before the open
1 + ID_t = (1 + R_t) / (1 + ON_t) = (C_t s_t + D_t) / (O_t s_t + D_t)     intraday (dividend reinvested at the open)
```

so `(1 + ON_t)(1 + ID_t) = 1 + R_t` exactly and there is no jump on split or ex-dividend dates. `R_t` is the canonical `load_returns` value; `O`, `C_{t−1}`, `s`, `D` come from `load_ohlcv` (raw fields, PIT `as_of`). A held asset with NaN `ON_t` on a fill day raises `DataIntegrityError`. Implementation: each fill day is split into two pseudo-sessions (open, close), the unchanged `replay` runs with `execution="close_t"` on the open pseudo-session, and the pseudo-returns are compounded back to sessions. This removes most of the one-session lag measured in Spec 10 (`lag cost` column). It is reported as a sensitivity next to `fill_t1` and `close_t`, with the same cost models.

## 9. Deflated Sharpe Ratio and MinTRL (`quant_os.backtest.inference`, extended)

### 9.1 PSR and DSR (unchanged formulas, Spec 10 §8.2)

```
PSR(SR*) = Φ( (ŜR − SR*) · √(T − 1) / √(1 − γ̂₃ ŜR + (γ̂₄ − 1)/4 · ŜR²) )
SR₀*     = √V[{ŜR_n}] · ( (1 − γ_E) Φ⁻¹(1 − 1/N) + γ_E Φ⁻¹(1 − 1/(N e)) )        γ_E = 0.5772…
DSR      = PSR(SR₀*)
```

- `ŜR` is daily, non-annualized. `γ̂₃` is the skewness and `γ̂₄` the **raw** (non-excess) kurtosis of daily excess returns (normal: 3). `T` is the number of daily observations.
- `V[{ŜR_n}]` is the cross-sectional variance (ddof 1) of the daily Sharpes of the **distinct** trials on the same sample. It is always computed over the distinct set, whatever `N` is.

### 9.2 Number of trials `N` (Q6)

| Option | Value on the common sample (≈, from `performance_daily.csv`, net 10 bp) | Use |
|---|---|---|
| `N_total` | 35 (30 histories + 5 benchmarks) | upper bound, reported |
| `N_distinct` | 29 (A2 clusters) | **headline, proposed** (conservative; continuity with Spec 10) |
| `N̂` (Bailey & López de Prado 2014, eq. 9) | `ρ̄ + (1 − ρ̄) M` with `ρ̄` = mean off-diagonal correlation of the trials' daily excess returns: `ρ̄ ≈ 0.72` ⇒ `N̂ ≈ 8.9` | correlation-adjusted, reported |
| `N_PR` (participation ratio of the correlation spectrum) | `(Σλ)² / Σλ² ≈ 1.7` (first eigenvalue explains ≈ 74 %) | diagnostic only (dominated by the common equity/bond beta) |
| `N_clust` | average-linkage clusters at correlation distance `√(½(1−ρ)) < 0.2`: 7 | diagnostic only (threshold-dependent) |

DSR decreases in `N`, so the headline `N_distinct` is the most conservative defensible choice. The **main DSR table uses `N = 29` and is identical to Spec 10** (test D1). The other `N` are shown as extra columns. The walk-forward meta-strategy is reported in a separate block with `N = 30` (§7, B3). A conclusion "significant after deflation" is stated only if it holds at `N_distinct`. **Caveat:** Phases 2–4 explored more configurations than the 35 kept (estimators, presets, `K`, τ). `N` counts only the trials in this table (Spec 10 caveat 1).

### 9.3 Minimum Track Record Length (Bailey & López de Prado 2012)

```
MinTRL(SR*, α) = 1 + (1 − γ̂₃ ŜR + (γ̂₄ − 1)/4 · ŜR²) · ( Φ⁻¹(1 − α) / (ŜR − SR*) )²      [daily observations]
```

- Reported in years (`/252`) with `α = 0.05` for `SR* = 0` and `SR* = SR₀*` (deflated benchmark), and vs 60/40 (`SR*` = 60/40's daily Sharpe; an approximation that treats the benchmark Sharpe as known).
- Undefined (`+∞`, shown as "never") when `ŜR ≤ SR*`. Column "has enough history" = `T ≥ MinTRL`.
- Identity used as a test: `PSR(SR*)` evaluated at `T = MinTRL` equals `1 − α` (D2).

## 10. Contracts

### 10.1 Data layer (I/O, additive to Spec 01)

```python
load_ohlcv(assets, start, end, *, as_of, fields=("open", "high", "low", "close", "volume", "dividend", "split_factor"),
           source="tiingo", settings=None) -> OHLCVPanel
# dates (T,) NYSE sessions in [start, min(end, as_of)], columns (N,), fields (F,), values (F × T × N) raw (unadjusted)
# observations dated ≤ as_of only; no forward fill; NaN where missing; dividend NaN→0 and split_factor NaN→1 on sessions with a close
```

### 10.2 Pure modules

```python
# quant_os.backtest.cv
class BlockPartition(BaseModel): period_index: (P,) block id; session_block: (T,); sizes: (S,)
block_partition(period_of_session: IntArray, n_blocks: int) -> BlockPartition
cscv_splits(n_blocks: int, n_test: int) -> BoolArray                       # (C(S,k) × S), lexicographic
cpcv_paths(splits: BoolArray) -> IntArray                                   # (φ × S): split index used for block b on path j
train_test_masks(partition, splits, embargo: int) -> tuple[BoolArray, BoolArray]   # (C × T) each; tests only (memory)
split_sharpes(x: FloatArray, partition, splits, embargo) -> tuple[FloatArray, FloatArray]  # (C × M) train / test, §5.4

# quant_os.backtest.overfitting
class PBOResult(BaseModel): pbo, logits (C,), selected (C,), sr_train_sel, sr_test_sel, degradation (slope, intercept, r2),
                            p_oos_loss, spearman (C,), selection_freq (M,), n_splits, n_blocks, n_test, embargo
pbo(x, partition, *, n_test, embargo) -> PBOResult
cpcv_path_returns(x, partition, splits, selected, paths) -> FloatArray       # (φ × T') daily returns of the selection rule

# quant_os.backtest.inference (added)
min_trl(sr, skew, kurt, sr_star, alpha=0.05) -> float
effective_trials(x, method: Literal["distinct", "bailey_ldp", "participation", "clusters"], **kw) -> float

# quant_os.backtest.frictions
class CostModel(BaseModel): linear_bps: float | dict[str, float]; regime_mult: tuple[float, float, float] | None;
                            kappa: float = 0; impact_y: float = 0; aum: float | None
fill_costs(delta_w: (K × N), sigma: (K × N), adv: (K × N) | None, regime: (K,) | None, model) -> (K,) components (L, V, I)
apply_fill_costs(res: ReplayResult, costs: (K,)) -> FloatArray              # net daily returns, Spec 10 §6 convention
break_even(fn_sr_gap: Callable[[float], float], lo=0, hi=0.05) -> float      # brentq; ±inf / nan rules §8.5

# quant_os.backtest.selection
walk_forward_selection(schedules: Mapping[str, WeightSchedule], returns_by_trial, *, lookback=756) -> WeightSchedule
```

- `replay` (Spec 10) is unchanged for `fill_t1`/`close_t`. `open_t1` adds an `execution` value and an `overnight` returns input (§8.6).
- `ReplayResult.drift_weights` (`keep_drift=True`) provides `w̃_{f_k}`, so `Δw_k` needs no second replay.
- Constants (Spec 11 section of `core.constants`): `CSCV_BLOCKS = 16`, `CSCV_TEST = 8`, `CV_EMBARGO = 21`, `WFS_LOOKBACK = 756`, `SLIP_KAPPA_GRID = (0, 0.02, 0.05, 0.10)`, `SLIP_KAPPA = 0.05`, `IMPACT_Y = 0.5`, `AUM_GRID = (1e7, 1e8, 1e9, 1e10)`, `COST_GRID_BPS_S11 = (0, 5, 10, 25, 50)`, `TIER_COSTS_BPS`, `ADV_WINDOW = 20`, `AUM_HEADLINE = 1e9` (erosion table), `SLIP_VOL_HALF_LIFE = 21`.

## 11. Report (`quant_os.viz.robustness`, `scripts/run_robustness_phase5.py`)

A dedicated self-contained `reports/robustness_phase5.html`, so the approved Spec 10 report stays unchanged (Q11). CLI: `--as-of`, `--out`, `--cache-dir`, `--cache-only`, `--rebuild-cache` (shared with Spec 10), `--blocks`, `--test-blocks`, `--embargo`. Sections:

1. Summary: PBO (all trials / Phase 4 only), DSR at `N_distinct` and `N̂`, verdict lines.
2. CSCV: logit histogram, IS→OOS degradation scatter with OLS line, rank-stability histogram, selection frequency bar, stochastic-dominance ECDFs; sensitivity table over `S ∈ {8, 12, 16, 20}` × `e ∈ {0, 21, 63}` × metric gross/net.
3. CPCV paths: fan of path wealth curves (quantile bands), path Sharpe distribution vs 60/40.
4. Walk-forward selection: wealth vs 60/40 and `w_eq`, the selected trial over time, metrics table.
5. DSR / MinTRL table: every distinct trial, DSR at each `N`, MinTRL in years for `SR* ∈ {0, SR₀*, SR_60/40}`.
6. Frictions: erosion waterfall per strategy (gross → L → V → I), cost-grid table `{0, 5, 10, 25, 50}` bp, break-even table, κ sensitivity, tier vs uniform, regime-multiplier sensitivity, capacity curves (net SR vs AUM), execution `fill_t1` / `close_t` / `open_t1`.
7. Caveats (§13).

CSVs: `robustness_cscv.csv` (per split: selected, SR train/test, logit), `robustness_paths.csv` (path statistics), `robustness_dsr.csv`, `robustness_costs.csv`, `robustness_wfs_daily.csv`.

## 12. Tests

### 12.1 Cross-validation machinery (`tests/math_properties/test_cv.py`)

| # | Property |
|---|---|
| C1 | Partition: blocks contiguous; every complete-period session in exactly one block; block boundaries at holding-period ends; sizes differ by ≤ 1 period; hypothesis over `P ∈ [S, 400]`, `S ∈ [2, 20]`. |
| C2 | `cscv_splits`: `C(S, k)` rows, each with `k` test blocks; each block is a test block in exactly `C(S−1, k−1)` rows; for `k = S/2` every split has its complement in the set. |
| C3 | **Purge/embargo invariants:** train ∩ test = ∅ for every split; no training session belongs to a holding period that has a session in a test block (purge set empty); for every test block, none of the `e` sessions after its end is in training; `e = 0` ⇒ train = complement of test; training shrinks monotonically in `e`. |
| C4 | `cpcv_paths`: `φ = C(S−1, k−1)` paths; each path uses every block exactly once; each (split, test block) pair is used by exactly one path. |
| C5 | `split_sharpes` from block sufficient statistics equals a direct per-split computation (test-local loop oracle over splits) to `1e-12`, with and without embargo. |

### 12.2 PBO properties (`tests/math_properties/test_overfitting.py`)

| # | Property |
|---|---|
| P1 | **White noise:** `M = 50` iid Gaussian trials, `T = 16 × 250`. The mean PBO over 20 seeds is in `[0.40, 0.60]`, and the median logit has `|·| < 0.25`. |
| P2 | **Dominant signal:** one trial with annual SR 3 plus 49 noise trials ⇒ `PBO < 0.05` and that trial selected in `> 95 %` of splits. |
| P3 | **Overfit by construction:** the best of 1 000 noise trials on the first half has OOS rank ~ uniform (KS p > 0.01) ⇒ PBO ≈ 0.5. |
| P4 | **Invariances:** PBO and logits are unchanged by relabeling trials (permutation), by per-trial positive scaling `x_n → a_n x_n` (Sharpe is scale-free), and by appending an exact duplicate of a non-selected trial (ties resolved deterministically; documented). |
| P5 | Degradation slope negative on P3 fixtures, ≈ positive on P2. `P[OOS loss]` matches a direct count. |
| P6 | Determinism: identical results across runs (no RNG inside CSCV). |

### 12.3 DSR / MinTRL (`test_performance_metrics.py`, extended)

| # | Property |
|---|---|
| D1 | `effective_trials("bailey_ldp")` = `M` at `ρ̄ = 0`, = 1 at `ρ̄ = 1`; DSR strictly decreasing in `N`; `N_distinct` reproduces Spec 10 DSR exactly. |
| D2 | `MinTRL` closed-form fixture; `PSR(SR*)` at `T = MinTRL` equals `1 − α` to `1e-10`; `MinTRL → ∞` as `ŜR ↓ SR*`; `+∞` for `ŜR ≤ SR*`. |

### 12.4 Frictions (`tests/math_properties/test_frictions.py`)

| # | Property |
|---|---|
| K1 | **Continuity:** uniform `c`, `κ = Y = 0`, `m ≡ 1` reproduces Spec 10 `net{c}` daily returns to `1e-14`. All parameters 0 ⇒ gross. |
| K2 | **Monotonicity:** for any strategy with at least one non-zero trade, terminal wealth and mean net return are **strictly decreasing** in each of `c`, `κ`, `Y`, `A` and the regime multipliers (theorem: every fill factor `(1 − cost_k)` decreases). Net **Sharpe** is checked as non-increasing on the production grid and on hypothesis fixtures with positive mean excess return. It is not a theorem: lower fill-day returns can lower the standard deviation. A documented counter-example fixture is included. |
| K3 | Impact homogeneity: cost(I) ∝ `√A` and ∝ `|Δw|^{3/2}`; zero when `Δw = 0` or `Y = 0`. |
| K4 | **No look-ahead:** perturbing returns, volumes or regime probabilities after `t_k` leaves `σ_{i,t_k}`, `ADV_{i,t_k}`, `r(t_k)` and therefore `cost_k`'s per-dollar rates unchanged. |
| K5 | Break-even: analytic fixture (two strategies with constant turnover) recovers `c*` to `1e-10`; `+∞` and NaN rules. |
| K6 | `open_t1`: with `open = previous close` (no overnight move) the replay equals `fill_t1` shifted by the intraday split; overnight + intraday legs compound to the close-to-close return. |

### 12.5 Walk-forward selection (`tests/math_properties/test_selection.py`)

| # | Property |
|---|---|
| W1 | **No look-ahead:** perturbing any trial's returns after `t_k` does not change `n*(t_k)` or `w_k^WFS`. |
| W2 | With one trial, WFS equals that trial. With a dominant trial, WFS selects it once the lookback is filled. |
| W3 | The composed schedule satisfies Spec 10 W1 (sum 1, non-negative, increasing dates). |

### 12.6 Dirty data (CLAUDE.md rule 4)

NaN in `X` → `DataIntegrityError`. Zero-variance trial on a training set → `NumericalError`. `M = 1` → `ValueError`. `S > P` → `InsufficientDataError`. `k ∉ [1, S−1]` → `ValueError`. Missing volume (NaN `ADV`) for an asset → impact for that asset is NaN and the strategy is flagged, never silently zero. Single-asset strategy (SHY): every friction is well defined.

### 12.7 Integration (`tests/integration/test_robustness_pipeline.py`)

The pipeline runs on the cached fixture. `M` equals the number of Spec 10 duplicate clusters. Headline PBO is reproducible bit for bit across two runs. K1 continuity holds on the real cache.

## 13. Caveats (stated in the report)

1. PBO measures the overfitting of **choosing among these trials**, not of the research process that produced them (more configurations were explored in Phases 2–4).
2. Trials are highly correlated (`ρ̄ ≈ 0.72`). PBO with near-duplicate trials is less informative, which is why both trial families are reported.
3. 16 blocks of about one year: the 2008 crisis is outside the common sample; regime-specific overfitting is not tested.
4. Frictions are modelled, not measured: no quote or trade-level data. Tier costs and `κ` are assumptions; (I) overstates ETF impact.
5. Constant capital base in (I); no intraday execution model.

## 14. Open questions (owner to decide)

| # | Question | Proposal |
|---|---|---|
| Q1 | CV basis | **Selection-based CSCV/CPCV on PIT realized returns** of the distinct trials (§3); no refit per fold. |
| Q2 | `S`, `k` | **`S = 16`, `k = 8`** (12 870 splits, 6 435 paths, blocks ≈ 12 months); sensitivity `S ∈ {8, 12, 20}`. |
| Q3 | Purge / embargo | Blocks on holding-period boundaries (purge empty, asserted); **embargo `e = 21` sessions** after each test block, sensitivity `{0, 63}`. |
| Q4 | Trial set | **29 distinct** (Spec 10 A2, benchmarks included) as headline; Phase 4 only (25) as secondary; full sample as tertiary. |
| Q5 | Ranking metric | **Net Sharpe at 10 bp**, excess over `r_f`; gross as sensitivity. |
| Q6 | `N` in DSR | **Headline `N_distinct = 29`** (conservative, continuity); report `N̂ = ρ̄ + (1−ρ̄)M ≈ 9`, `N_total = 35`, `N_PR`, `N_clust`. |
| Q7 | Linear costs | Grid **`{0, 5, 10, 25, 50}` bp per side**, headline 10 bp; per-asset tiers (2/4/8 bp) as sensitivity. |
| Q8 | Slippage / impact | **Vol-proportional `κσ_{i,t_k}`, headline `κ = 0.05`**; regime multiplier on (L) as sensitivity only; square-root impact `Y = 0.5` over AUM `10⁷–10¹⁰` as a capacity analysis. |
| Q9 | Open-of-`t+1` | Include as an execution sensitivity (new `load_ohlcv`). |
| Q10 | Walk-forward selection | Include (trailing 36 m net Sharpe), closing roadmap item 1; counts as one more DSR trial. |
| Q11 | Report | Dedicated `robustness_phase5.html`; Spec 10 report untouched. |
| Q12 | Roadmap | Phase 5 items 1–3 ticked on delivery; Phase 5 closed. |

## 15. Implementation plan and acceptance

1. `core.constants` (Spec 11 section), `data.loaders.load_ohlcv` + tests (PIT, dirty data).
2. `backtest.cv` + C1–C5; `backtest.overfitting` + P1–P6.
3. `inference.min_trl`, `effective_trials` + D1–D2.
4. `backtest.frictions` + K1–K6 (incl. `open_t1` in `replay`).
5. `backtest.selection` + W1–W3.
6. `viz.robustness`, `scripts/run_robustness_phase5.py`, integration test; run on the Phase 5 cache (`--cache-only`).
7. CHANGELOG, ROADMAP (Phase 5 closed), report summary to the owner.

Acceptance: all Spec 11 tests green, full suite green, K1 continuity on production, report generated from the cache in a few minutes.

## 16. Decisions log

Approved by the project owner on 2026-12-09: Q1–Q11 as proposed in §14, including the K2 criterion (strict monotonicity of terminal wealth and mean net return; Sharpe checked empirically with a documented counter-example). Q12 (roadmap) follows on delivery. Owner adjustments incorporated before implementation:

| # | Adjustment | Where |
|---|---|---|
| B1 | `open_t1` puts open and close on the same total-return basis (no jumps at splits or ex-dividend dates); `ADV` = 20-session trailing raw dollar volume and EWMA `σ` are strictly PIT through `t_k` (never `t_k + 1`). | §2, §8.1, §8.2, §8.6, §10.1 |
| B2 | Purge empty by construction (holding-period cuts); embargo `e = 21` (sensitivity `{0, 63}`) applied to IS only, so the OOS paths cover every date; it covers the residual serial dependence of returns and of the HMM/covariance state. | §5.3 |
| B3 | Walk-forward selection: explicit 36-month warm-up, comparisons on the common subsample from `t_36` onward; main DSR table at `N = 29` (identical to Spec 10), WFS in a separate row/block at `N = 30`. | §7, §9.2 |
