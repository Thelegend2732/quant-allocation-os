# Spec 10 — Realized Performance & Out-of-Sample Evaluation of the Phase 3–4 Allocations

| Field | Value |
|---|---|
| Status | **IMPLEMENTED — 2026-12-09** · APPROVED 2026-12-09 (decisions in §16, owner adjustments A1–A4 incorporated) · **Rev 1 APPROVED 2026-12-09 (§17)** |
| Packages | `quant_os.backtest` (new: `replay`, `costs`, `metrics`, `inference`, `conditional`), `quant_os.viz.performance` (new), `quant_os.api.backtest` (new), `scripts/run_performance_phase5.py` (new) |
| Depends on | Spec 00 (+ Rev 1–2: §2 annualization, §4.2 missing prices, §4.4 execution at close of `t+1`), Spec 01/03 (`load_returns`, `load_risk_free`), Spec 06 (+ Rev 1–3: `AllocationHistory`, `AllocationResult.ex_ante`, turnover `½‖w − w̃‖₁`, drift §5.5, `constraint_preset`), Spec 07 (+ Rev 1–2: `REFERENCE_WEIGHTS`, `EquilibriumSpec`, `regime_tilt`), Spec 08 (+ Rev 1: `RegimeHistory`, `regime_history`, `allocation_histories(..., regime_history_=)`, `VolTargetOverlay`, `state_names`) |
| Delivery | **Phase 5, part 1** — roadmap items 3 (transaction costs, linear only) and 4 (performance & risk analytics: Sharpe, Deflated Sharpe, drawdowns, turnover), and the replay half of item 1 (walk-forward over rebalance dates, re-using the Phase 4 PIT allocation histories). CPCV with purging/embargo (item 2) and slippage/market-impact models go to **Spec 11**. |
| References | Ledoit & Wolf (2008) *Robust performance hypothesis testing with the Sharpe ratio*, JEF 15; Politis & Romano (1992) circular block bootstrap; Politis & White (2004) + Patton, Politis & White (2009) automatic block length; Lo (2002) *The statistics of Sharpe ratios*, FAJ 58; Opdyke (2007) SR asymptotics under non-normality; Bailey & López de Prado (2014) *The deflated Sharpe ratio*, JPM 40(5); Bailey & López de Prado (2012) *The Sharpe ratio efficient frontier*, JoR 15; Holm (1979) step-down; Magdon-Ismail & Atiya (2004) max drawdown; Sortino & Price (1994); Young (1991) Calmar; Moreira & Muir (2017) and Harvey et al. (2018) on vol targeting; DeMiguel, Garlappi & Uppal (2009) *Optimal versus naive diversification*, RFS 22 |

---

## 1. Purpose and scope

Phases 3–4 produce **point-in-time weight histories** and report only ex-ante quantities and turnover. This spec turns those histories into **realized, out-of-sample P&L** and answers four questions:

1. Do the regime inputs (`Σ_mix`, `regime_blend`, `VT(SHY)`, `BL regime_tilt`) improve realized risk-adjusted performance over the unconditional baseline `(a) Σ window`, **after costs**, and is the improvement statistically distinguishable from noise?
2. Where does any difference come from: which PIT regime (calm / intermediate / stress) and which historical episodes (GFC, Covid, 2022, 2025–26)?
3. Is the evidence robust to the HMM refit cadence (monthly vs annual)?
4. Are the ex-ante risk forecasts calibrated, in particular does `VT(SHY)` deliver ≈ 8 % realized volatility?

**Non-goals:** CPCV, purging/embargo, slippage and market-impact models, open-of-`t+1` execution with explicit slippage (Spec 11). Re-optimizing anything on realized performance (no parameter selection in this spec: it **evaluates** fixed, already-approved configurations). Leverage, shorting, borrowing costs. Taxes. Currency hedging (USD base, Spec 00 §1). Stress replays of the *current* portfolio and Monte Carlo (Spec 09).

## 2. Notation

| Symbol | Meaning |
|---|---|
| `t_k` | decision date `k` = last NYSE session of a month (Phase 3–4 rebalance dates) |
| `f_k` | fill date = next NYSE session after `t_k` (Spec 00 §4.4: filled at the **close** of `t+1`) |
| `w_k` | target weights decided at the close of `t_k` (sum 1, long-only, `N = 14`) |
| `H_k` | holding period of `w_k`: sessions `d ∈ (f_k, f_{k+1}]` (the last at `as_of` for the final period) |
| `r_d` | daily simple total returns of the 14 ETFs at session `d` (Spec 01) |
| `r_f,d` | daily risk-free rate from DTB3 (`load_risk_free`, realtime, known at `d`) |
| `w̃_d` | drifted (pre-trade) weights at the close of `d` |
| `R_d` | portfolio simple return at `d`, gross; `R_d^c` net of costs at cost level `c` |
| `V_d` | wealth, `V_{d_0} = 1` |
| `TO_k` | realized one-way turnover at fill `f_k`: `½ ‖w_k − w̃_{f_k}‖₁` |

## 3. Timing contract (no look-ahead)

```
 close t_k            close f_k = t_k + 1 session                     close f_{k+1}
 ────●──────────────────────●─────────────────────────── … ─────────────●──────
     decide w_k             trade w̃_{f_k} → w_k, pay costs             trade again
     (info ≤ close t_k;      R_{f_k} still earned by the OLD weights
      macro ≤ κ(t_k)=t_k−1)  first return of w_k is R_{f_k + 1}
```

- **T1.** `R_d` for `d ∈ H_k` uses weights decided at `t_k ≤ d − 2` sessions. The weights in a holding period never depend on `r_d` for any `d > t_k` (inherited from Spec 06 I1 / Spec 08 I1 for the weights; proved again here on the replay, §12 L1–L3).
- **T2.** On the fill day `f_k` the portfolio earns the return of the **previous** drifted weights, then rebalances at the close. This is the conservative Spec 00 §4.4 convention. The owner's phrasing "weights decided at `t` apply to the returns of `t+1`" is honoured at the monthly level: the decision of month `m` is applied to the returns of month `m + 1`, with a one-session implementation lag. A **same-close fill** variant (`execution="close_t"`, first return of `w_k` is `R_{t_k+1}`) is computed as a sensitivity only, to measure the cost of the lag (Q2).
- **T3.** Between fills the portfolio is **buy-and-hold** (weights drift with returns, Spec 06 §5.5). It is not a daily-rebalanced constant mix.
- **T4.** The first decision of a sample is entered from an all-cash (uninvested) account at `f_0`. Treating it as turnover (`½‖w_0‖₁ = ½`) would distort the turnover statistics, so the initial fill is reported separately and charged `c·‖w_0‖₁ = c` (one side of a full purchase). Q6.
- **T5.** The final holding period (decision 2026-11-30, fill 2026-12-01) ends at `as_of = 2026-12-09` (6 sessions). It is included in the wealth curves and in every statistic computed on **daily** returns (CAGR, vol, Sharpe, Sortino, MDD, Calmar, TE/IR, ΔSR, PSR/DSR, rolling). It is **excluded** from every statistic that needs a complete monthly window: monthly skewness/kurtosis, monthly VaR/CVaR, hit rate, the per-month calibration (VFR, Mincer–Zarnowitz) and the per-regime monthly means (A1). Formally a holding period is *complete* iff its last session is the fill `f_{k+1}` of a later decision.

## 4. Strategy universe

### 4.1 Phase 4 strategies (30 histories)

The Phase 4 report produces, per preset `{long_only, policy}`:

| Variant | Methods | Decisions | Sample |
|---|---|---|---|
| (a) Σ window | ERC, HRP, GMV, MV(BL eq) | 2008-01-31 → 2026-11-30 | 227 |
| (b) Σ_mix | ERC, HRP, GMV, MV(BL eq) | 2010-12-31 → 2026-11-30 | 192 |
| (c) regime_blend | ERC, HRP, GMV, MV(BL eq) | idem | 192 |
| (d) Σ_mix + VT(SHY) | MV(BL eq) only (Spec 08 Rev 1 R4) | idem | 192 |
| (e) BL regime_tilt on Σ_mix | MV(BL tilt) | idem | 192 |
| (f) BL regime_tilt + VT(SHY) | MV(BL tilt) | idem | 192 |

So the request "6 variants × 5 methods" maps to **15 (variant, method) cells × 2 presets = 30 histories**. Combinations that Phase 4 does not compute (e.g. GMV + VT, ERC + tilt) are **not** created here: that would be a new allocation design, not an evaluation.

**Known degeneracy (stated in the report).** MV(BL eq) with `cov_source="prior"` and `γ = δ` returns `w_eq` exactly (Spec 07 E1, Spec 08 C3). Hence `(a)`, `(b)` and `(c)` MV(BL eq) are the **same static 50/25/18/7 reference portfolio** up to eligibility renormalization before 2008-02 (`active vs (a)` ≈ 1e-14 in `regime_allocation_summary.csv`). They are kept as one line labelled "MV(BL eq) = w_eq" and serve as the natural baseline of `(d)`, `(e)` and `(f)`.

### 4.2 Static benchmarks (same replay engine, same costs, monthly rebalance at the same `t_k`)

| Name | Weights |
|---|---|
| `60/40` | SPY 60 %, IEF 40 % |
| `EW` | `1/N_t` over assets with a valid return at `t_k` (HYG/EMB/DBC enter when listed, Spec 00 §4.2) |
| `w_eq` | `REFERENCE_WEIGHTS` (Spec 07), renormalized over eligible assets |
| `SPY` | 100 % SPY (equity beta reference) |
| `SHY` | 100 % SHY (cash proxy; also the "cash" leg of VT) |

### 4.3 Samples

| Sample | Decisions | First return | Strategies |
|---|---|---|---|
| **Common** (primary) | 2010-12-31 → 2026-11-30 (192) | 2011-01-04 | all 30 + benchmarks |
| **Full** | 2008-01-31 → 2026-11-30 (227) | 2008-02-04 | (a) × 4 methods × 2 presets + benchmarks |

Every pairwise comparison uses the **intersection** of the two return series, never different windows.

## 5. Replay engine (`quant_os.backtest.replay`, pure)

### 5.1 Inputs

`WeightSchedule`: `dates (K,)` decision dates, `assets (N,)`, `weights (K × N)`, `label`. Validation: finite, `≥ −1e-12`, rows sum to 1 within `WEIGHT_SUM_TOL = 1e-8` (Spec 00 §5) (else `ValueError`); dates strictly increasing and on the NYSE calendar. Built from `AllocationHistory` (preferred) or from the Phase 4 long CSV.

`returns (T × N)` daily simple returns on the session calendar, NaN per Spec 00 §4.2; `rf (T,)`.

### 5.2 Vectorized drift (CLAUDE.md rule 2)

Let `seg(d) = k` for `d ∈ H_k`. Asset growth inside a segment, from the fill close:

```
G_{d,i} = Π_{s ∈ H_k, s ≤ d} (1 + r_{s,i})                (segment cumulative product)
        = exp( C_{d,i} − C_{f_k,i} ),   C = cumsum(log1p(r))   (one global cumsum, segment offset by gather)
V_d / V_{f_k} = Σ_i w_{k,i} G_{d,i}
R_d = (Σ_i w_{k,i} G_{d,i}) / (Σ_i w_{k,i} G_{d−1,i}) − 1     (G_{f_k} ≡ 1)
w̃_{d,i} = w_{k,i} G_{d,i} / Σ_j w_{k,j} G_{d,j}
```

One `cumsum` over time, one gather of segment offsets, one row-sum: no loop over dates. Numerically, `log1p`/`exp` round-trips are exact to ~1e-15 per step; the test R2 bounds the accumulated error against a sequential oracle at `1e-12`.

### 5.3 Missing returns

- `w_{k,i} = 0` and `r_{d,i}` NaN (asset not listed): contribution 0, by masking, never by imputing `r`.
- `w_{k,i} > 0` and `r_{d,i}` NaN: impossible if the allocator respected eligibility; raise `DataIntegrityError` naming asset, date and strategy. Spec 00 §4.2 forward-fill (≤ 5 days) has already been applied by `load_returns`.

### 5.4 Output — `ReplayResult` (frozen pydantic)

`dates (T')`, `gross (T')`, `net {c: (T')}` per cost level, `wealth`, `drift_weights (T' × N)` (optional, memory), `fills (K)`, `turnover_realized (K)` (`½‖w_k − w̃_{f_k}‖₁`, against the weights **drifted mark-to-market to the close of the fill day `t_k+1`**, A3 — never the static `½‖w_k − w_{k−1}‖₁`), `turnover_decision (K)` (Spec 06 field, drift to `t_k`, for reconciliation), `cost (K × C)`, `segment (T')`, `label`, `execution`.

## 6. Transaction costs (`quant_os.backtest.costs`, pure)

Linear, proportional, symmetric:

```
cost_k(c) = c · ‖w_k − w̃_{f_k}‖₁ = 2c · TO_k          c in decimal per side (5 bp = 5e-4)
R^c_{f_k} = (1 + R_{f_k}) · (1 − cost_k(c)) − 1          (paid at the fill close, after that day's return)
```

- Cost grid `c ∈ {0, 5, 10, 20}` bp per side (Q4). Headline net figures at **10 bp**.
- Uniform across ETFs (all 14 are liquid US-listed ETFs; spread + commission ≈ 1–5 bp for SPY/IEF/SHY, wider for EMB/DBC/HYG). Per-asset costs are a Spec 11 item.
- **Break-even cost** per strategy vs its baseline: `c* = ΔSR_gross / (∂ΔSR/∂c)`, solved by linear interpolation on the grid (reported, not a decision variable).
- The cost on `w_k` is charged even when `TO_k` comes from drift only (rebalancing back to target is real trading).

## 7. Metrics (`quant_os.backtest.metrics`, pure)

Computed on **daily** returns unless stated (Spec 00 §2). `T` = number of sessions, `Y = T/252`.

| Metric | Formula / convention |
|---|---|
| CAGR | `V_T^{1/Y} − 1` (geometric, Spec 00 §2) |
| Excess CAGR over cash | CAGR − CAGR(r_f) and, separately, CAGR − CAGR(SHY) (Q3) |
| Volatility | `std(R) · √252` (ddof = 1) |
| Sharpe | `√252 · mean(R − r_f) / std(R − r_f)` (Spec 00 §2). Also SR vs SHY. |
| Sortino | `√252 · mean(R − r_f) / DD`, `DD = √mean(min(R − r_f, 0)²)` (target = r_f, full-sample denominator, Sortino & Price 1994) |
| Max drawdown | `MDD = max_d (1 − V_d / max_{s≤d} V_s)` |
| Drawdown durations | longest **peak-to-trough**, longest **underwater** (peak to recovery, or to `as_of` if unrecovered, flagged), in sessions and months |
| Calmar | `CAGR / MDD` (full sample; not the 36-month trading convention) |
| Skewness, excess kurtosis | on **monthly** returns = compounded daily returns of each **complete** holding period (A1), bias-corrected |
| VaR / CVaR 95 % monthly | historical, on complete-period monthly returns (A1): `VaR = −q_{5%}`, `CVaR = −mean(R_m | R_m ≤ q_{5%})`; with ~192 months the tail holds ~10 points (stated) |
| Hit rate | share of positive months |
| Turnover | mean monthly `TO_k` (one-way), annualized `12 · mean TO_k` |
| Net Sharpe | Sharpe of `R^c` per cost level |
| Tracking error | `TE = √252 · std(R − R_base)` |
| Information ratio | `IR = √252 · mean(R − R_base) / std(R − R_base)` |
| ΔSharpe | `SR − SR_base`, with inference §8 |
| Rolling | 36-month (756-session) rolling Sharpe and volatility; 12-month rolling return (plots only) |

All metrics are deterministic functions of the return vector; rolling windows use `numpy.lib.stride_tricks.sliding_window_view` or cumulative sums (no date loop).

**Baselines.** Each strategy is compared with `(a) Σ window` of the **same method and preset**. `(d)`, `(e)`, `(f)` (MV family) are compared with "MV(BL eq) = w_eq" of the same preset (§4.1). All are also shown against `60/40` and `EW`.

## 8. Statistical inference (`quant_os.backtest.inference`, pure)

### 8.1 Sharpe difference — Ledoit & Wolf (2008)

`H0: SR_1 = SR_2` on paired daily excess returns. Studentized **circular block bootstrap** (Politis & Romano 1992) of the pair, statistic `|ΔŜR − ΔŜR*| / se*(Δ)` with HAC standard errors per LW (2008) §3.2:

- block length `b` from Politis–White (2004) / Patton et al. (2009) on the **influence-function series** `ψ_t = ∇f(μ̂)ᵀ(y_t − ȳ)` (Rev 2 R1), floored at 5 and capped at 63 sessions; the chosen `b` is reported (Q5);
- `B = BOOT_REPS = 5000` replications, `Generator(DEFAULT_SEED)`, block start indices drawn as one `(B × ⌈T/b⌉)` integer array and expanded by broadcasting: vectorized, no loop over replications or dates;
- output: `ΔSR` (annualized), 95 % CI (basic bootstrap), two-sided p-value.

**Multiplicity.** Within each family (one per preset: all strategies vs their baseline) p-values are also reported **Holm-adjusted** (Holm 1979). The report's verdict column uses the adjusted p-value at 5 %.

**Deduplication (A2).** Two return series on the same sample are **duplicates** when their annualized tracking error is `≤ DUP_TE_TOL = 1e-4` (1 bp). Duplicates form one *trial*: (i) a comparison whose strategy duplicates its own baseline (e.g. `(b)`/`(c)` MV(BL eq) vs `(a)` MV(BL eq), all = `w_eq`) is reported with ΔSR = 0 and p = 1 but is **not** counted in the Holm family; (ii) the DSR trial count `N` and the cross-sectional variance `V[ŜR]` use one representative per duplicate cluster (the first in table order).

### 8.2 Probabilistic and Deflated Sharpe Ratio

- `PSR(SR_0) = Φ( (ŜR − SR_0) √(T − 1) / √(1 − γ̂_3 ŜR + (γ̂_4 − 1)/4 · ŜR²) )` on daily SR (Lo 2002, Opdyke 2007), with skewness `γ̂_3` and kurtosis `γ̂_4` of daily excess returns.
- `DSR = PSR(SR_0*)` with `SR_0* = √V[{ŜR_n}] · ((1 − γ_E) Φ⁻¹(1 − 1/N) + γ_E Φ⁻¹(1 − 1/(N e)))` (Bailey & López de Prado 2014), `N` = number of **distinct** strategies (after A2 deduplication) evaluated on the same sample, benchmarks included, `V[·]` the cross-sectional variance of their daily SRs.
- Reported per strategy (common sample). DSR answers "is the best of these better than luck given how many we tried?" — a direct guard against picking the winner of the table.

### 8.3 What is **not** claimed

No test of CAGR differences, MDD differences or regime-conditional differences: per-regime samples are small (a few dozen months for `stress`) and drawdowns are path statistics with no reliable sampling distribution at this length. They are descriptive (§9), labelled as such.

## 9. Conditional diagnostics (`quant_os.backtest.conditional`, pure)

### 9.1 Performance by PIT regime

- **Regime of holding period `H_k`** = `argmax p_{t_k|t_k}` from the **PIT monthly-refit** `RegimeHistory` (Spec 08 §6.6, the only regime signal allowed at `t_k`). Labels from `quant_os.viz.regimes.state_names(3)` = `calm`, `neutral`, `stress` (`neutral` is the middle state that Spec 08 §6.4 calls `intermediate`). Alternative conditioning on `argmax q_{t_k+1|t_k}` reported in an appendix table (Q7).
- Per regime and strategy: number of months, annualized arithmetic mean (`12 · mean` of monthly returns — the only place arithmetic annualization is used, labelled), annualized geometric return of the **chained** regime months, volatility (`√252 · std` of the daily returns in those months), Sharpe, worst monthly return, and **max drawdown of the chained regime wealth** (months of that regime concatenated) plus the average within-month max drawdown.
- Uses only realized returns *after* the regime label was known: the label of `H_k` is fixed at `t_k`, so there is no look-ahead in the conditioning itself.
- The report sets the result next to the ex-ante regime moments of Spec 08 (`mu_ex_k`, vol_k at `as_of`) so the reader can see whether the in-sample observation "`mu_ex_stress` > 0" survives out of sample, and whether `Σ_mix`/`VT` reduce stress-regime losses at the cost of calm-regime return.

### 9.2 Historical episodes (calendar windows, Q8)

| Episode | Window (sessions inclusive) | Coverage |
|---|---|---|
| GFC | 2008-01-02 → 2009-12-31 | full sample only: (a) + benchmarks (regime variants start 2010-12) |
| Covid | 2020-01-02 → 2020-06-30 | all |
| 2022 inflation / rates shock | 2022-01-03 → 2022-12-30 | all |
| Recent | 2025-01-02 → 2026-12-09 (`as_of`) | all |

Per episode: cumulative return, annualized vol, max drawdown inside the window, worst day, and return relative to baseline and to 60/40. A strategy's episode return starts from its wealth at the window's first session (no re-entry cost).

### 9.3 Refit sensitivity

For `(b) Σ_mix`, `(d) Σ_mix + VT(SHY)` and `(f) BL regime_tilt + VT(SHY)` (all methods those variants have, both presets) the allocation histories are **recomputed** with `HMMSpec(refit="annual")` sharing one annual-refit `RegimeHistory` (Spec 08 Rev 1 R3 already builds it; it is not persisted). Reported: metrics table monthly vs annual, ΔSR with §8.1 inference, mean active weight between the two (`½‖w^m − w^a‖₁`), and share of months whose PIT regime label differs.

### 9.4 Ex-ante vs ex-post calibration

For every strategy and decision `k`: ex-ante annualized vol `σ̂_k = AllocationResult.ex_ante.vol_ann` (computed on `inputs.cov`, i.e. `Σ_mix` when a regime context exists, Spec 08 §8.2) and realized vol `σ_k = √252 · std(R_d, d ∈ H_k)` (gross, daily, ~21 sessions).

- Only complete holding periods enter (A1).
- `VFR_k = σ_k² / σ̂_k²`; report median and mean VFR, `log VFR` mean ± HAC s.e., share of months with `σ_k > σ̂_k`, and the Mincer–Zarnowitz regression `σ_k² = α + β σ̂_k² + ε` (HAC s.e.).
- Full-sample realized vol vs median ex-ante vol (the user's comparison), and for `(d)`, `(f)`: realized vol vs `VT_TARGET_VOL = 8 %`, plus realized vol in months where the overlay bound (`vt_scale < 1`) vs where it did not.
- Interpretation guard: monthly realized vol from ~21 daily points has a sampling s.e. of ≈ 15 % of its level, so single-month misses are noise; the statistics above aggregate.

## 10. Data source for the weight histories (Q1)

`reports/regime_allocations.csv` holds weights and decision-date turnover only. It does **not** hold per-date `ex_ante.vol_ann`, `vt_scale`, nor any annual-refit allocation, all of which §9.3–9.4 need. Therefore the Phase 5 script **recomputes the Phase 4 allocation histories through the public API** (same `RegimeSpec`, same presets, same specs, shared PIT `RegimeHistory`, exactly as `scripts/run_regimes_phase4.py`), adding the annual-refit runs, and caches them as Parquet under `reports/cache/phase5/` (git-ignored: `reports/` and `*.parquet` are both in `.gitignore`; keyed by `as_of` and a hash of the run configuration, with a JSON manifest). The script reuses the cache by default and has `--rebuild-cache` to force recomputation and `--cache-only` to fail fast if the cache is missing, so metrics and the report can be iterated in seconds (A4). A consistency test asserts the recomputed weights equal the Phase 4 CSV to `1e-10` (guards against silent drift between the two reports). Estimated runtime: ≈ 20 min (Phase 4 allocations) + ≈ 12 min (annual refit for 3 variants) on first run; seconds when cached.

## 11. Report (`quant_os.viz.performance`, `scripts/run_performance_phase5.py`)

```
uv run python scripts/run_performance_phase5.py --as-of 2026-12-09 --out reports/
```

Self-contained `reports/performance_phase5.html`, same minimalist template and Plotly embedding as `regimes_phase4.html`. Sections and pure figure builders:

| Section | Figure / table |
|---|---|
| Summary | Headline table (common sample, 10 bp): CAGR, vol, Sharpe, net Sharpe, Sortino, Calmar, MDD, CVaR95 m, turnover, ΔSR vs baseline [CI, Holm p], DSR. Same for full sample (a + benchmarks). |
| Wealth | `wealth_figure`: log-scale cumulative wealth, net 10 bp; toggles per method/preset; episode shading |
| Drawdowns | `drawdown_figure`: underwater curves; MDD + duration table |
| Rolling | `rolling_figure`: 36-month rolling Sharpe and vol |
| Costs | `cost_sensitivity_figure`: net Sharpe vs cost (0–20 bp); break-even cost vs baseline; turnover |
| Inference | ΔSR forest plot with 95 % bootstrap CIs, Holm-adjusted markers; PSR/DSR table |
| Regimes | `regime_performance_figure`: return / vol / MDD by PIT regime; month counts; ex-ante regime moments alongside |
| Episodes | `episode_figure`: cumulative return and MDD per episode |
| Refit | monthly vs annual table + ΔSR |
| Calibration | `calibration_figure`: ex-ante vs realized monthly vol scatter (45° line), VFR distribution, VT realized vol vs 8 % |
| Caveats | §13 list, verbatim |

CSV outputs: `performance_daily.csv` (date, strategy, gross, net_5/10/20, wealth, drawdown), `performance_summary.csv`, `performance_tests.csv`, `performance_regimes.csv`, `performance_episodes.csv`, `performance_calibration.csv`.

Stdout: the headline table and the top-5 / bottom-5 strategies by net Sharpe with their DSR.

## 12. Tests

### 12.1 Look-ahead (`tests/math_properties/test_replay.py`)

| # | Property |
|---|---|
| L1 | (hypothesis) Perturbing `r_d` for any `d > d*` leaves `R_{≤ d*}`, `V_{≤ d*}`, `TO_k` for fills `≤ d*` unchanged (bitwise). |
| L2 | Perturbing `w_k` changes `R_d` only for `d > f_k` (fill-day return belongs to `w_{k−1}`); under `execution="close_t"` only for `d > t_k`. |
| L3 | Pipeline guard: perturbing every price after `t_k` leaves `w_k` (recomputed through the API on fixture data) unchanged — re-uses Spec 08 I1 machinery; and the regime label of `H_k` depends only on `RegimeHistory` rows `≤ t_k`. |
| L4 | A deliberately mis-aligned replay (weights applied on `t_k` instead of `f_k + 1`) on a fixture where returns are predictable from the decision produces a different, higher Sharpe — documents what the guard catches. |

### 12.2 Weights and returns consistency

| # | Property |
|---|---|
| W1 | (hypothesis) Every target and drifted weight vector sums to 1 within `1e-12` and is `≥ 0`; `WeightSchedule` rejects sums off by `> 1e-9`, negatives, NaN. |
| R1 | Single asset `w ≡ e_i` ⇒ `R = r_i`, `TO_k = 0`, `V_T = Π(1 + r_i)`. |
| R2 | Vectorized drift = sequential oracle (loop, tests only) to `1e-12` on random schedules (`K ∈ {1, 2, 50}`, `N ∈ {1, 3, 14}`). |
| R3 | Static buy-and-hold weights never rebalanced (one decision) ⇒ `V_T = Σ w_i Π(1 + r_i)`. |
| R4 | Compounding: product of daily `(1 + R)` within a month = monthly return; `V` = cumprod. Net with `c = 0` ⇒ gross bitwise. |
| R5 | Cost: `R^c_{f_k} = (1 + R)(1 − 2c·TO_k) − 1`; cost monotone in `c`; zero turnover ⇒ no cost. |
| R6 | Reconciliation: `turnover_decision` equals Spec 06 `AllocationHistory.turnover` to `1e-12`; recomputed Phase 4 weights equal `regime_allocations.csv` to `1e-10` (integration). |
| R7 | NaN return with zero weight ⇒ contribution 0; NaN with positive weight ⇒ `DataIntegrityError`. |

### 12.3 Metrics and inference (`tests/math_properties/test_performance_metrics.py`, `test_inference.py`)

- Hand-computed fixtures for every §7 metric (including a known drawdown path with recovery and an unrecovered one).
- Invariances: Sharpe invariant to positive scaling of excess returns; MDD invariant to the level of `V_0`; IR vs itself undefined → NaN with reason, ΔSR vs itself = 0 with p = 1.
- Bootstrap: deterministic under seed; on i.i.d. Gaussian pairs with equal SR, empirical rejection rate at 5 % within [3 %, 7 %] over 400 simulations (slow test, marked); vectorized resampling equals a looped reference.
- PSR/DSR: reproduce the numerical example of Bailey & López de Prado (2014); DSR ≤ PSR(0); DSR decreasing in `N`.
- Holm: matches a hand example.

### 12.4 Dirty data (CLAUDE.md rule 4)

Leading / trailing / interior NaN returns; single-asset universe; constant (zero-variance) strategy return (Sharpe → NaN with `NumericalWarning`, not inf); all-cash strategy; schedule with one decision; holding period of one session; returns shorter than a rolling window (rolling → all NaN, no error); collinear strategies (identical return series ⇒ TE = 0, IR NaN, ΔSR = 0, p = 1).

## 13. Caveats stated in the report

1. **Not a clean OOS test of the research process.** Universe (14 ETFs chosen in 2026), `REFERENCE_WEIGHTS`, `δ`, `τ`, `K = 3`, `σ* = 8 %` and the 2005 history start (Spec 08 Rev 1 R3, decided after seeing 2026 BIC) were set with knowledge of the whole period. The weights are PIT given those choices; the choices are not. DSR partially accounts for the multiplicity of variants, not for design choices.
2. `is_lag_assumed` cells (Spec 03 Q4/R1) embed later revisions in pre-archive macro history: the accepted hindsight channel, quantified in Phase 4.
3. ETF total returns assume dividend reinvestment at the close (Spec 01); no withholding tax.
4. One-session implementation lag, linear costs only; no market impact (Spec 11).
5. Small regime samples: conditional statistics are descriptive.

## 14. Open questions (proposals)

| # | Question | Proposal |
|---|---|---|
| Q1 | Weight source: Phase 4 CSV or recompute via API? | **Recompute via API + Parquet cache** (§10): the CSV lacks ex-ante vol, `vt_scale` and annual-refit histories; reconciliation test R6 against the CSV. |
| Q2 | Execution timing. | **Spec 00 default: fill at close of `t+1`**, first return of `w_k` on `t+2`. `close_t` (no lag) as a sensitivity row in the report. |
| Q3 | Risk-free for Sharpe / excess return. | **DTB3** (`load_risk_free`, Spec 00 §2 Sharpe). Excess over **SHY** reported as a second column ("over cash proxy"), since SHY is the VT cash leg. |
| Q4 | Cost levels. | **0 / 5 / 10 / 20 bp per side**, uniform; headline at 10 bp; break-even cost reported. |
| Q5 | Sharpe-difference test. | **Ledoit–Wolf (2008) studentized circular block bootstrap**, Politis–White block length (5–63 sessions), `B = 5000`, Holm adjustment per preset family; plus PSR and **DSR** (roadmap item 4). |
| Q6 | Initial purchase cost. | Charge `c` (one side of a full purchase) at the first fill, identical for every strategy on the same sample start; reported separately; turnover statistics exclude it. |
| Q7 | Regime used for conditioning. | **`argmax p_{t_k|t_k}`** (filtered, monthly refit) at the decision date; `argmax q_{t_k+1|t_k}` in an appendix. |
| Q8 | Episode windows. | **Calendar windows** as requested (§9.2). The SPY peak-to-trough windows of the Spec 09 preview are used by Spec 09 stress replays, not here. |
| Q9 | New constants (`core.constants`, Spec 10 section). | `WEIGHT_SUM_TOL` reused from Spec 00 (1e-8), `DUP_TE_TOL = 1e-4`, `COST_GRID_BPS = (0, 5, 10, 20)`, `HEADLINE_COST_BPS = 10`, `BOOT_REPS = 5000`, `BOOT_BLOCK_MIN = 5`, `BOOT_BLOCK_MAX = 63`, `ROLLING_WINDOW = 756`, episode table. New error `DataIntegrityError(QuantOSError)`. |
| Q10 | Roadmap. | Phase 5 split: **Spec 10** = items 3 (linear costs), 4 (analytics) and the replay half of 1; **Spec 11** = CPCV, purging/embargo, slippage, per-asset costs, open-of-`t+1` execution. Phase 4 stays open until Spec 09 (no dependency between Spec 09 and Spec 10). |

## 15. Implementation plan and acceptance

1. Constants + errors; `backtest.replay` (W1, R1–R4, R7, L1–L2, L4) with the sequential oracle first;
2. `backtest.costs` (R5); `backtest.metrics` (§12.3);
3. `backtest.inference` (bootstrap, PSR/DSR, Holm);
4. `backtest.conditional` (regimes, episodes, calibration);
5. `api.backtest`: schedules from `AllocationHistory`, benchmarks, cached recomputation (R6, L3);
6. `viz.performance` + script; run on the production DuckDB;
7. CHANGELOG; ROADMAP Phase 5 items 3–4 ticked, item 1 annotated "replay (Spec 10); CPCV in Spec 11".

Acceptance: all §12 tests green; Spec 00–08 suites untouched (the known Spec 04 p8 hypothesis failure excepted); the script writes `reports/performance_phase5.html` on the production database; CHANGELOG updated.

## 16. Decisions log

Approved by the project owner on 2026-12-09: every proposal of §14 (Q1–Q10) **accepted as written**, with four adjustments incorporated in the text above before implementation:

| # | Adjustment | Where |
|---|---|---|
| A1 | The partial final holding period (6 sessions to 2026-12-09) enters wealth curves and daily-return metrics, but not complete-month statistics (monthly CVaR/VaR, skewness/kurtosis, hit rate, VFR, Mincer–Zarnowitz, per-regime monthly means). | §3 T5, §7, §9.4 |
| A2 | Identical copies of MV(BL eq) in `(b)`/`(c)` (and any other duplicate series) are not independent trials in Holm or the DSR (`DUP_TE_TOL = 1e-4`). | §8.1, §8.2 |
| A3 | Turnover and costs are measured against weights drifted mark-to-market to the close of the fill day `t+1`, never `|w_k − w_{k−1}|`. | §5.4, §6 |
| A4 | Parquet cache under a git-ignored path, reusable directly (`--rebuild-cache`, `--cache-only`) to iterate on metrics and the report without the ~30 min recomputation. | §10 |

Phase 5 split approved: Spec 10 now; Spec 11 (CPCV, purging/embargo, slippage, per-asset costs, open-of-`t+1`) later.

## 17. Revision 1 — APPROVED 2026-12-09 (raised by the implementation and the production run)

| # | Section | Change | Why |
|---|---|---|---|
| R1 | §3 T5 | The partial final holding period has **4** sessions (2026-12-02 → 2026-12-07), not 6: the price lake's last session with prices is 2026-12-07 (2026-12-08 is a calendar row without prices, trimmed by `evaluation_panel`). | Data as of `as_of`. |
| R2 | §8.1 | Original-sample standard error: delta method with a **Parzen-kernel HAC of bandwidth `b`** (the bootstrap block length), instead of the prewhitened QS kernel of LW (2008). Bootstrap studentization uses the block-sum estimator exactly as LW §3.2. ΔSR is rescaled from the moment (ddof 0) form to the ddof-1 Sharpe of Spec 00 §2 (the p-value is scale-free). | Simpler, no extra bandwidth rule; consistent with the block structure. |
| R3 | §8.1 | The Politis–White block length is taken as the **max over both excess series and their squares** (SR depends on first and second moments). On the production data every comparison hits the cap `BOOT_BLOCK_MAX = 63` sessions (volatility clustering in the squares). | Conservative choice; the cap binds. |
| R4 | §3 T4, §6 | The initial-purchase cost `c` is charged on the **first return** of the replay (same wealth effect as at the fill close). | Keeps the net return series aligned with the replay sessions. |
| R5 | §11 | Time-series figures (wealth, drawdown, rolling) are **sampled weekly for display** (drawdown = weekly maximum); every metric and CSV uses daily returns. Daily figures made the HTML 25 MB, which the viewer could not open; now ≈ 9 MB. | Report size. |
| R6 | §9.4 | Mincer–Zarnowitz is not identified for the VT variants: their ex-ante vol is ≈ 8 % in 98–99 % of months (the overlay binds), so the regressor has almost no variance (β s.e. 0.8–12.8). `calibration` reports `ex_ante_var_cv` and sets `mz_degenerate = True` with NaN α, β (shown as —) when the coefficient of variation of `σ̂²` is below `MZ_MIN_CV = 0.15` (production: VT variants 0.002–0.12, every other strategy ≥ 0.28). VFR and the binding/free split remain the relevant diagnostics there. | Avoid explosive slopes. |
| R7 | §11 | Added `segment_max_drawdown` (vectorized within-period MDD) to `backtest.metrics`, `break_even_cost` / `linear_cost` / `apply_cost` in `backtest.costs`, `static_schedule`, `evaluation_panel`, `phase4_cache`, `load_schedules`, `load_regimes` in `api.backtest`, and `replay_oracle` (tests only). Regime display names come from `viz.regimes.state_names`: `calm`, `neutral`, `stress`. | API surface beyond §11. |
| R8 | §11 | Report presentation: the top-5 table lists one row per distinct trial (A2 clusters, represented by the benchmark name when one exists, e.g. `w_eq (static)`); Sharpe differences (`ΔSR`, lag cost) are printed as signed decimals, not percentages. | Owner review of the first report. |

**Technical note on the block length (R3, superseded by Rev 2 R1).** The automatic Politis–White selector hits the `BOOT_BLOCK_MAX = 63` cap in all 22 Ledoit–Wolf pairs. A possible cause is the simplified variance estimator (R2) or the squared series inflating the selected length through volatility clustering; this will be checked later (e.g. selector on the differential series only, prewhitened QS HAC). A quarterly block over 16 years (≈ 64 blocks) is conservative, and no conclusion of the report depends on it.

Approved by the project owner on 2026-12-09 (R1–R8, with the note above).

## 18. Revision 2 — block length on the influence function (APPROVED 2026-12-09)

Raised by the diagnosis of the Rev 1 R3 note (all 22 pairs at the 63-session cap).

| # | Section | Change | Evidence |
|---|---|---|---|
| R1 | §8.1, supersedes Rev 1 R3 | The Politis–White block length is computed on the **influence-function series** `ψ_t = ∇f(μ̂)ᵀ(y_t − ȳ)`, `y_t = (x1, x2, x1², x2²)_t`, `f` the Sharpe difference of LW (2008) eq. 2–4: the scalar series whose long-run variance is `se(Δ)²·T`. `b = clip(round(b_PW(ψ)), BOOT_BLOCK_MIN, BOOT_BLOCK_MAX)` with the floor 5 and the cap 63 kept as safeguards. The HAC bandwidth of R2 follows the same `b`. | See the cause below. |
| R2 | §8.1 | New diagnostic `sharpe_diff_hac(r1, r2)`: LW (2008) §3.1 asymptotic test with a VAR(1)-prewhitened Quadratic-Spectral HAC and the Andrews (1991) AR(1) plug-in bandwidth (no bootstrap). Reported only in the sensitivity row of the report, never in verdicts. | Sensitivity of the borderline pair. |
| R3 | §11 | The report adds a block-length sensitivity table for the `(d) Σ_mix+VT` pairs: p-values (raw and Holm) with the Rev 1 selector capped at 63, uncapped, `b` on `ψ` (headline) and the prewhitened QS HAC. | Owner request. |

**Cause of the Rev 1 cap.** The `block_length` formula matches Politis–White (2004) with the Patton–Politis–White (2009) correction (`D_CB = (4/3)ĝ(0)²`, flat-top window, `M = 2m̂`). The cap came from taking the maximum over the two excess series **and their squares**: the levels give `b = 1–20` (`m̂ = 0–7`), the squares `b = 60–143` (`m̂ = 16–69`, the autocorrelations of squared returns never fall inside the `2√(log10 T / T)` band for 5 consecutive lags: volatility clustering). It is neither the simplified Parzen variance (R2 of Rev 1) nor a scale factor. In the influence function the common volatility of the two strategies largely cancels: `b_PW(ψ) = 5–19` for most pairs, 27–44 for `(f)`, 69–87 only for the excluded duplicate pairs.

**Sensitivity (production, as_of 2026-12-09, `B = 5000`, Holm per preset on 9 pairs).**

| Pair | p cap 63 | p uncapped | p `b` on `ψ` | p QS prewhitened | Holm: cap 63 / uncapped / `ψ` / QS |
|---|---|---|---|---|---|
| `(d)` VT, policy | 0.005 | 0.007 | 0.008 | 0.004 | 0.045 / 0.065 / 0.072 / 0.037 |
| `(d)` VT, long_only | 0.006 | 0.010 | 0.005 | 0.003 | 0.050 / 0.092 / 0.045 / 0.025 |
| `(b)` ERC, long_only | 0.073 | 0.086 | 0.037 | 0.029 | 0.528 / 0.646 / 0.267 / 0.211 |
| `(c)` blend ERC, long_only | 0.066 | 0.081 | 0.033 | 0.026 | 0.528 / 0.646 / 0.267 / 0.211 |
| `(c)` blend HRP, long_only | 0.085 | 0.145 | 0.047 | 0.045 | 0.528 / 0.724 / 0.280 / 0.268 |

No regime variant beats its baseline after Holm under any selector. **`(d)` VT vs `w_eq` is borderline**: Holm `p ∈ [0.025, 0.072]` depending on the block / HAC choice; the report states it as borderline, not as a firm rejection.

Approved by the project owner on 2026-12-09 (LW-B).
