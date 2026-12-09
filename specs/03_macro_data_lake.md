# Spec 03 — Phase 1 Data Lake: FRED/ALFRED Macro, Universe Expansion, Data-Quality Report

| Field | Value |
|---|---|
| Status | **APPROVED — 2026-12-07** (decisions in §14) · Rev 1 (§15) and Rev 2 (§16) **APPROVED — 2026-12-08** · Rev 3 (§17) **APPROVED — 2026-12-09** |
| Packages | `quant_os.data` (FRED client, ingestion, loaders), `quant_os.core` (pure point-in-time transforms), `quant_os.viz` (DQ figures), `scripts/` (DQ report) |
| Depends on | Spec 00 (global conventions), Spec 01 (data lake layers, schema, ingestion mechanics) |
| Supersedes | **Spec 01 §7** (FRED macro). Extends Spec 01 §4 (schema), §6 (checks), §8 (API), §10 (tests). On approval, Spec 01 gets a Rev 3 row pointing here. |
| Delivery | **Phase 1** — all four roadmap items |

---

## 1. Purpose

Extend the data lake so it answers, for macro data as rigorously as for prices: **"What did we know about each macro series at the close of NYSE session `t`?"** — including data revisions, release timing and pre-ALFRED history — plus a larger ETF universe and an auditable data-quality report.

Out of scope: feature engineering on macro (YoY, z-scores, regime features → Phase 4 spec), non-FRED macro sources, nowcasting, non-USD assets.

## 2. What Spec 01 §7 left open

| # | Gap in Spec 01 §7 | Resolved in |
|---|---|---|
| G1 | §7.1 says "usable from the first NYSE session strictly after `realtime_start`" but then "i.e. `realtime_start ≤ t − 1 session`". These disagree for weekend/holiday releases (released Saturday → first one says usable Monday, second says Tuesday). | §3.1 |
| G2 | `realtime_end` is stored but never used; deleted observations and closed vintages are undefined. | §3.1, §5.3 |
| G3 | `is_lag_assumed` is mentioned but has no column; the backfill rule (when is a vintage "backfilled"?) is not defined. | §3.3, §4.2 |
| G4 | Registry fields (lags, scaling, bounds, staleness) are not specified; only a table of series. | §4.1 |
| G5 | `load_macro` returns a `T × N` panel, but on which axis (ref dates? sessions?) and which vintage per row is undefined. Mixed frequencies make this non-trivial. | §6 |
| G6 | No validation checks for macro; Spec 01 §6 covers prices only. | §5.4 |
| G7 | `BAMLH0A0HYM2` (HY OAS, approved in Spec 01 §11 Q5): **since April 2026 FRED only serves a rolling 3-year window** (ICE licensing). Unusable for a 2005+ backtest. | §4.3, Q1 |
| G8 | FRED's `api_key` is a **query parameter**; Spec 01 §5.4 only says keys are "never in URLs written to manifests". Needs explicit redaction. | §5.2 |
| G9 | Roadmap items "data-quality report" and "larger universe" have no spec at all. | §8, §9 |

## 3. Point-in-time model

### 3.1 Visibility rule (fixes G1, G2)

A vintage row is `(series_id, ref_date, value, realtime_start, realtime_end)` with FRED's closed interval semantics: the value was the current published value on every calendar day in `[realtime_start, realtime_end]`.

Define the **knowledge date** of NYSE session `t` as the calendar day before it:

```
κ(t) = t − 1 calendar day
```

A row is **visible at session `t`** iff

```
realtime_start ≤ κ(t) ≤ realtime_end
```

- This is exactly Spec 00 §4.4 ("released at `t`, first usable at `t+1`") and Spec 01 §7.1's first sentence: a value released on any calendar day `d` becomes visible at the first NYSE session `> d`. The parenthetical "`≤ t − 1 session`" in Spec 01 §7.1 is dropped (G1).
- For each `(series_id, ref_date)` at most one row is visible at any `κ` (checked in §5.4). If none is visible, the observation is unknown at `t` (not yet released, or deleted in that vintage).
- **One rule for all series.** Market-observable series (yields, VIX) are not treated as known at the close of `t` even though they are closing prints — see Q3.

### 3.2 Period end of a reference date

FRED stamps observations at the period start for M/Q and at the period end for W/D. We use:

| Frequency | `period_end(ref_date)` |
|---|---|
| D | `ref_date` |
| W | `ref_date` (FRED weekly dates are week-ending, e.g. NFCI = Friday) |
| M | last calendar day of the month of `ref_date` |
| Q | last calendar day of the quarter of `ref_date` |

### 3.3 Pre-vintage history (fixes G3)

ALFRED only records vintages from the date FRED started archiving each series. Older observations appear with a first `realtime_start` far after their reference period (e.g. a 1998 CPI print first "published" when the archive started). Using that date is safe but useless; using `ref_date` is look-ahead.

For each observation, let `first_rt = min(realtime_start)` over its rows and `lag_obs = first_rt − period_end(ref_date)` (calendar days).

- If `lag_obs ≤ max_plausible_lag_days` (registry, §4.1): the ALFRED dates are taken as real. `is_lag_assumed = false`.
- Otherwise the observation is **backfilled**. We add one synthetic row:
  `realtime_start = period_end(ref_date) + assumed_lag_days`, `realtime_end = first_rt − 1 day`, `value` = the value of the earliest real vintage, `is_lag_assumed = true`.
- The synthetic value is the *earliest archived* value, not the true first release: it may already embed revisions. This hindsight is unavoidable with free data; it is flagged per row and summarized in the DQ report (§8), so any backtest can measure how much of its window relies on it.
- Synthetic rows are derived in `quant_os.core` (pure, vectorized `group_by` + `join`), recomputed on every rebuild, never written to the raw layer.

### 3.4 Vintage consistency

Any transform that combines several observations of the same series (YoY, MoM, moving averages) must use values from **one** vintage (all as known at the same `κ`). Mixing the latest-vintage level with a first-release lag is forbidden. The Phase 4 feature spec must use `load_macro_vintage` (§6.2) or an equivalent vintage-consistent construction.

## 4. Series registry

### 4.1 Schema (`src/quant_os/data/registry/fred_series.toml`, seeded into DuckDB `macro_series`)

| Field | Type | Meaning |
|---|---|---|
| `series_id` | str PK | FRED id |
| `name` | str | |
| `category` | str | `rates`, `credit`, `volatility`, `financial_conditions`, `inflation`, `labor`, `activity` |
| `frequency` | `D`/`W`/`M`/`Q` | Native frequency (Spec 00 §2: frequency is metadata, never inferred) |
| `units_raw` | str | FRED units string, for audit (`Percent`, `Index 1982-1984=100`, …) |
| `scale` | float | Multiplier applied once at ingestion: `0.01` for percent series, `1.0` otherwise (Spec 00 §3) |
| `revised` | bool | Expected to be revised (informational; ALFRED is used for every series) |
| `assumed_lag_days` | int | Calendar days from `period_end` to release, used for backfilled rows (§3.3) |
| `max_plausible_lag_days` | int | Above this, the first ALFRED vintage is treated as an archive artefact |
| `max_staleness_sessions` | int | Beyond this age (§6.1) the value is reported as NaN |
| `bounds` | `[min, max]` | Plausibility range **after** scaling (§5.4) |
| `history_start` | date | First `ref_date` to request |

### 4.2 Proposed values

Lags are conservative: they must be **at least** the real publication delay so a backfilled row is never visible earlier than it actually was.

| Series | Freq | scale | assumed_lag | max_plausible_lag | max_staleness | bounds (scaled) |
|---|---|---|---|---|---|---|
| `DTB3` | D | 0.01 | 1 | 7 | 5 | [−0.01, 0.20] |
| `DGS2` | D | 0.01 | 1 | 7 | 5 | [−0.01, 0.20] |
| `DGS10` | D | 0.01 | 1 | 7 | 5 | [−0.01, 0.20] |
| `T10Y2Y` | D | 0.01 | 1 | 7 | 5 | [−0.05, 0.05] |
| `BAA10Y` *(proposed, Q1)* | D | 0.01 | 1 | 7 | 5 | [0, 0.10] |
| `VIXCLS` | D | 1.0 | 1 | 7 | 5 | [5, 150] |
| `NFCI` | W | 1.0 | 6 (Fri → Wed release + buffer) | 14 | 10 | [−3, 10] |
| `CPIAUCSL` | M | 1.0 | 45 | 60 | 50 | [50, 1000] |
| `UNRATE` | M | 0.01 | 14 | 45 | 50 | [0, 0.30] |
| `INDPRO` | M | 1.0 | 21 | 45 | 50 | [10, 300] |

`history_start = 1990-01-01` for all (≥ 15 years of macro before the 2005 price start, for HMM training windows in Phase 4).

### 4.3 Credit spread (G7)

`BAMLH0A0HYM2` is removed from the registry: FRED now serves only the last 3 years. Proposed replacement: **`BAA10Y`** (Moody's Seasoned Baa corporate yield minus 10Y Treasury, daily, history from 1986, not revised). It is an IG-crossover spread, not HY, but it is the longest free daily credit spread on FRED. HY credit risk is also covered market-side by `HYG` in the universe (§9). See Q1.

## 5. Ingestion

### 5.1 FRED client

- `FredClient` behind a `MacroProvider` protocol (mirrors `PriceProvider`), `httpx` with Spec 01 §5.4 retry/backoff, client-side throttle of ≤ 1 request/s.
- Endpoint: `fred/series/observations` with `output_type=1`, `realtime_start=1776-07-04`, `realtime_end=9999-12-31`, `observation_start=history_start`, `file_type=json`. This returns every vintage row with its real-time interval.
- Pagination: `limit`/`offset` until exhausted. If FRED rejects a request for too many vintage dates (documented ALFRED behaviour for long histories; exact cap to be confirmed by a recorded probe, §11), split the real-time span into windows built from `fred/series/vintagedates` and concatenate. The split must be lossless: a test asserts windowed and single-request results are identical on a fixture.
- Series metadata (`fred/series`) is fetched once per run and compared with the registry (`frequency`, `units`): a mismatch fails that series (FRED occasionally rebases an index).

### 5.2 Raw layer

- `data/raw/fred/{series_id}/{run_id}.parquet` + `{run_id}.manifest.json`, as Spec 01 §2 / R5.
- Values stored **as received** (strings; FRED's missing marker `"."` preserved). Parsing and scaling happen only on the way to the processed layer, so a scaling bug is fixable by replay.
- **Redaction (G8):** the manifest URL and params are built from the request with `api_key` removed; a test asserts the key string never appears in any manifest, log record or exception message.

### 5.3 Processed layer and refresh

- **Full refresh per series per run.** Vintage histories of the registry series are small (≤ ~10⁵ rows for daily series), and a full refetch makes idempotency and closed-vintage updates trivial. (Incremental mode can be added later by revision if run time warrants it.)
- Upsert on PK `(series_id, ref_date, realtime_start)`:

| Situation | Treatment |
|---|---|
| New row | Insert |
| Same PK, `realtime_end` changed (an open vintage `9999-12-31` got closed by a new release) | Update, `info` issue `vintage_closed` (expected, not a revision) |
| Same PK, `value` changed | Update, `warn` issue `vendor_history_rewrite` (FRED rewrote an archived vintage) |
| Row in DB but absent from the fetch | **Keep**, `warn` issue `vintage_missing_upstream`. Point-in-time history is never deleted. |

- `"."` → `value = NULL`: the observation exists in that vintage with no value. A NULL that is the visible row at `κ` makes the observation unknown at `t`.
- Synthetic backfill rows (§3.3) are rebuilt in the same transaction after the upsert.

### 5.4 Validation checks (before load)

| Check | Severity | Action |
|---|---|---|
| Duplicate `(series_id, ref_date, realtime_start)` | error | Fail series |
| `realtime_end < realtime_start` | error | Fail series |
| Overlapping real-time intervals for the same `ref_date` (two rows visible at one `κ`) | error | Fail series |
| `realtime_start < period_end(ref_date)` for W/M/Q (published before the period ended) | error | Fail series |
| Registry/metadata mismatch (frequency, units) | error | Fail series |
| Value outside registry `bounds` | warn | Keep, log |
| Missing `ref_date` inside the series' range for its frequency (D: on an NYSE session) | info | Keep; bond-market holidays with NYSE open (Columbus Day, Veterans Day) are expected |
| `lag_obs > max_plausible_lag_days` (backfilled, §3.3) | info | Synthetic row added; counted in DQ report |
| `|T10Y2Y − (DGS10 − DGS2)| > 1e-4` on the latest vintage (scaled) | warn | Keep, log — cross-check analogous to Spec 01 §3.1 |

A failed series rolls back only its own transaction; the run status is `partial` if any series failed, `failed` if all did (Spec 01 §4.5 statuses).

## 6. Public API (`quant_os.data`) — replaces Spec 01 §8 `load_macro`

```python
ingest_fred(series_ids: Sequence[str] | None = None, *, settings: Settings | None = None) -> IngestionReport
    # None = every series in the registry

load_macro(series_ids: Sequence[str], start: date, end: date, *,
           as_of: date, mode: Literal["realtime", "vintage"],
           settings: Settings | None = None) -> MacroPanel

load_macro_vintage(series_id: str, *, as_of: date,
                   settings: Settings | None = None) -> polars.DataFrame
    # ref_date | value | realtime_start | is_lag_assumed — native frequency

load_risk_free(start: date, end: date, *, as_of: date,
               settings: Settings | None = None) -> RiskFreeSeries
```

`as_of` and `mode` are **mandatory** (no defaults): look-ahead cannot happen by omission, and the vintage choice is always explicit.

### 6.1 `load_macro` — session-aligned panel

Rows: NYSE sessions `s` in `[start, min(end, as_of)]`. Columns: requested series, order preserved. Each cell holds the **latest reference period of the series that is known at `s`**, with its value taken from:

| `mode` | Value of the cell at session `s` | Use |
|---|---|---|
| `"realtime"` | The vintage visible at `κ(s)` — what a forecaster saw on that day | Backtests reproducing real-time information sets |
| `"vintage"` | The vintage visible at `κ(as_of)` (revised history as known on `as_of`), but each observation still **placed** at the first session it was visible | Training models at `as_of` on the best data available then |

Both modes are look-ahead free: every value used is visible at `κ(as_of)` at the latest, and no observation appears on a row before its first release. They differ only in whether past rows reflect later revisions (Q2).

`MacroPanel` (frozen pydantic, same validators as `ReturnPanel`): `dates (T,)`, `columns (N,)`, `values (T×N float64)`, plus

- `ref_dates (T×N datetime64[D], NaT where unknown)` — which period each cell refers to;
- `age_sessions (T×N int64, −1 where unknown)` — sessions since that period became visible;
- `is_lag_assumed (T×N bool)`;
- `mode`, `as_of`.

Carrying the last known value across sessions is an **as-of join, not imputation** (Spec 00 §4.2 is about prices); it is bounded by `max_staleness_sessions`: when `age_sessions` exceeds it the value is NaN (the series stopped updating) and the cell is counted in the DQ report.

Implementation: one `polars.join_asof` per mode on sorted keys (vectorized; no loop over dates — CLAUDE.md rule 2). A loop over the ≤ ~10 requested series is allowed and commented.

### 6.2 `load_macro_vintage`

The full history of one series as known at `κ(as_of)`, indexed by `ref_date` at native frequency. This is the vintage-consistent input for transforms (§3.4) and the function the Spec 01 §10 test ("returns the first-release value of a series revised after `t`") targets.

### 6.3 `load_risk_free`

Daily simple risk-free rate on NYSE sessions per Spec 00 §3, `r_f,daily = (1 + y)^(1/252) − 1` with `y` = `DTB3` (scaled) from `load_macro(mode="realtime")`. Returns a `RiskFreeSeries` (dates, values, `is_lag_assumed`). NaN where `DTB3` is stale beyond its limit. See Q6 on the discount-basis quote.

## 7. Calendar and NaN policy (roadmap item 3)

- The NYSE master calendar of Spec 01 §4.4 is reused unchanged; `calendar_nyse` is refreshed by both ingestions.
- Unlike prices (Spec 01 §6, dropped), FRED daily observations dated on non-NYSE days are **kept**: they are information, and §3.1 makes them visible at the next session.
- Macro NaN policy, summarized: never back-filled, never interpolated, never zero-filled; carried forward only through the as-of join and only up to `max_staleness_sessions`.

## 8. Data-quality report (roadmap item 3)

`scripts/data_quality_report.py` → `reports/data_quality.html` + `reports/data_quality_*.csv` (never committed). Figures are pure builders in `quant_os.viz.data_quality`; the script does the I/O.

| Section | Contents |
|---|---|
| Run log | Last `N` runs per source: status, rows raw/loaded, issues by severity |
| Prices — per asset | First/last date, sessions covered vs. live range, ffilled days, unfilled gaps, extreme-return flags, `adjClose` match rate |
| Macro — per series | First/last `ref_date`, vintage count, first archived vintage date, % of observations with `is_lag_assumed` (overall and inside the backtest window), staleness at the last session, revisions by size (first release vs. latest, mean/max abs) |
| Issues | All `data_quality_issues` filtered by run/entity/check/severity |
| Coverage heatmap | Entity × year, share of sessions with a usable value |

## 9. Universe expansion (roadmap item 4)

Proposed multi-asset universe (US-listed, USD, Tiingo). Inception dates to be confirmed against Tiingo metadata at ingestion (the registry records the vendor's value).

| Ticker | Name | `asset_class` | Inception |
|---|---|---|---|
| SPY | SPDR S&P 500 | `equity_us` | 1993-01-29 *(existing)* |
| IWM | iShares Russell 2000 | `equity_us_small` | 2000-05-22 |
| EFA | iShares MSCI EAFE | `equity_dm_ex_us` | 2001-08-17 *(existing)* |
| EEM | iShares MSCI Emerging Markets | `equity_em` | 2003-04-07 |
| VNQ | Vanguard Real Estate | `real_estate` | 2004-09-29 *(existing)* |
| SHY | iShares 1-3Y Treasury | `rates_short` | 2002-07-22 |
| IEF | iShares 7-10Y Treasury | `rates_intermediate` | 2002-07-22 |
| TLT | iShares 20+Y Treasury | `rates_long` | 2002-07-30 *(existing)* |
| TIP | iShares TIPS | `inflation_linked` | 2003-12-04 |
| LQD | iShares iBoxx IG Corporate | `credit_ig` | 2002-07-22 |
| HYG | iShares iBoxx HY Corporate | `credit_hy` | 2007-04-04 |
| EMB | iShares JPM USD EM Bond | `credit_em` | 2007-12-17 |
| GLD | SPDR Gold | `commodity_gold` | 2004-11-18 *(existing)* |
| DBC | Invesco DB Commodity Index | `commodity_broad` | 2006-02-03 |

- 14 assets, 9 new. `HISTORY_START` stays `2005-01-03`; HYG, EMB and DBC are NaN-padded before listing (Spec 00 §4.2) and enter estimation windows through the eligibility rule (Spec 00 §4.3). First window with all 14 eligible: ~2008-12.
- The `asset_class` enumeration of Spec 01 §4.1 is extended with the new values above (Spec 01 Rev 3).
- No ingestion code changes are expected: the registry drives everything. Tiingo free-tier request limits are well above 14 tickers per run.

## 10. Settings and dependencies

- `Settings.fred_api_key: SecretStr | None` (alias `FRED_API_KEY`); `.env.example` gains a placeholder line. Missing key → `ConfigurationError` (same as Tiingo).
- No new runtime dependency (`httpx`, `polars`, `duckdb`, `exchange-calendars` already present).

## 11. Tests

No test touches the network; HTTP mocked with `respx` and recorded JSON fixtures. One live smoke test per provider, `@pytest.mark.network`, skipped by default; the first live run also records the pagination probe (§5.1).

**Point-in-time (`tests/integration/test_load_macro.py`)**
- Released Wednesday → invisible Wednesday, visible Thursday. Released Saturday → visible Monday (G1 counterexample). Released the day before a NYSE holiday → visible at the next session.
- Revised series: `load_macro_vintage(as_of=t)` returns the first release when the revision is dated after `t`, the revised value when dated before.
- `mode="realtime"` row `s` uses the vintage of `κ(s)`; `mode="vintage"` row `s` uses the vintage of `κ(as_of)`; both place each observation at its first-visible session.
- Look-ahead guard (Spec 00 §7 fixture): perturbing any row with `realtime_start ≥ as_of` leaves both modes unchanged at every session `≤ as_of`.
- Deleted observation (`"."` in a later vintage) is unknown from that vintage on.
- Staleness: age `= max_staleness_sessions` → value; `+1` → NaN.

**Backfill rule (`tests/math_properties/test_macro_pit.py`, hypothesis)**
- Synthetic row exists iff `lag_obs > max_plausible_lag_days`; its interval ends exactly the day before the first real vintage; real-time intervals of each `ref_date` never overlap after backfill.
- Visibility is monotone: if an observation is visible at `κ`, some value of it is visible at every later `κ` (unless deleted upstream).
- Period-end mapping for D/W/M/Q, including leap years and quarter ends.

**Ingestion dirty data (`tests/integration/test_ingest_fred.py`)**
- `"."` parses to NULL, never 0; percent series are scaled exactly once (replay of the raw layer does not double-scale).
- Duplicate PK, `realtime_end < realtime_start`, overlapping intervals, pre-period publication: each fails only its own series; run status `partial`.
- Re-running is idempotent (table hash unchanged); a closed vintage emits `info`, a rewritten value emits `warn`, an upstream-missing row is kept with `warn`.
- Registry/metadata unit mismatch fails the series.
- Windowed vintage pagination equals single-request result on a fixture.
- `api_key` never appears in manifests, logs or exception text.

**Universe**
- Registry loads all 14 assets with valid `asset_class` values; late-listed assets have leading NaNs and are excluded from windows until eligible.

**DQ report**
- Pure figure builders return `plotly.graph_objects.Figure` on an empty and a populated fixture; `is_lag_assumed` share is computed correctly on a hand-built example.

## 12. Implementation order

1. Settings + `.env.example`, registry TOML + `macro_series` table.
2. `FredClient` + raw layer + redaction tests.
3. Pure PIT core: period end, backfill rule, visibility, as-of joins (property tests first).
4. Ingestion upsert + checks; `ingest_fred`.
5. Loaders: `load_macro_vintage`, `load_macro`, `load_risk_free`.
6. Universe registry expansion + first real ingestion of 14 ETFs and the macro registry.
7. DQ report script; CHANGELOG; roadmap ticks.

## 13. Changes to other specs on approval

| Spec | Change |
|---|---|
| 01 | Rev 3: §7 superseded by Spec 03; §7.2 registry replaced by Spec 03 §4 (`BAMLH0A0HYM2` → `BAA10Y` if Q1 approved); §8 `load_macro` signature replaced by Spec 03 §6; §4.1 `asset_class` values extended. |
| 00 | None. |

## 14. Decisions log

Open questions raised in the draft, resolved by the project owner on 2026-12-07: **every proposal approved as written.**

| # | Question | Decision |
|---|---|---|
| Q1 | HY OAS is no longer usable on FRED (3-year window). Replacement? | **`BAA10Y`** replaces `BAMLH0A0HYM2`. |
| Q2 | Which `mode` should be the norm for Phase 4/5 (HMM training, backtest features)? | **Both modes kept, always explicit.** The Phase 4 spec chooses per use. |
| Q3 | Market-close series (DGS*, DTB3, VIXCLS, BAA10Y): uniform `t+1` rule, or known at close of `t`? | **Uniform `t+1`** for every series. |
| Q4 | NFCI before its launch (May 2011) is a model backcast, not real-time data. Accept with `is_lag_assumed`, or exclude pre-launch history? | **Accepted with `is_lag_assumed`**; its share is measured in the DQ report. |
| Q5 | Universe: approve the 14 tickers in §9? Add `BIL` (T-bill ETF, cash as an investable asset) or `UUP` (USD index)? | **14 tickers approved**, no `BIL`, no `UUP`. |
| Q6 | `DTB3` is quoted on a **discount basis**, not a bond-equivalent yield; Spec 00 §3 applies `(1+y)^(1/252)−1` directly. Convert first? | **Kept as is in Phase 1** and noted (≈ 1–5 bp/yr); revisit via Spec 00 revision if needed. |
| Q7 | Lags and bounds in §4.2 — acceptable? | **Approved**; validated on the first real run, changes come back as a revision. |
| Q8 | Structure: separate Spec 03 superseding Spec 01 §7 (this draft) vs. rewriting Spec 01 in place? | **Separate Spec 03**; Spec 01 Rev 3 points here. |

Any change to these decisions requires a new revision of this spec and re-approval.

## 15. Revision 1 — implementation findings (APPROVED 2026-12-08)

Raised while implementing Phase 1. The code follows R1–R5; R1 only narrows the wording of a test to what §3.3 (approved in Q4) actually guarantees.

| # | Section | Change | Reason |
|---|---|---|---|
| R1 | §11 | The look-ahead guard reads: "perturbing any row with `realtime_start ≥ as_of` leaves both modes unchanged at every session `≤ as_of`, **for every observation whose first archived vintage is `< as_of`**. Backfilled observations (`is_lag_assumed`) are the only channel through which later information can reach earlier rows, and every such cell is flagged." A dedicated test proves the flagged-only property. | A synthetic row (§3.3) for an old observation first archived on or after `as_of` is placed before `as_of` and carries the archived value. This is the hindsight accepted in Q4; the original §11 bullet claimed a stronger property that §3.3 cannot satisfy. Strict alternative (not implemented): ignore synthetic rows whose source archive is after `κ(as_of)` — this would remove all pre-archive history from early backtest dates. |
| R2 | §6 | `ingest_fred(series_ids=None, *, provider=None, settings=None)`: `provider` injects a `MacroProvider` (tests, alternative sources). | Mirrors Spec 01 R3. |
| R3 | §5.2, Spec 01 §4.5 | One `ingestion_log` row per run: `raw_path` = `data/raw/fred/`, `sha256` null; per-series status, raw path, SHA-256, row counts and `windowed` flag live in `params_json`. | One run spans several raw snapshots. |
| R4 | §6.1 | `MacroPanel.is_lag_assumed` is observation-level: true if the cell's reference period has a backfilled row. If the latest observation was later deleted (`"."`), the cell is NaN; it does not fall back to an older period. Daily `"."` values (bond-market holidays) never become the latest observation, so the prior session's value carries. | Makes §6.1's cell definition explicit for deletions and holidays. |
| R5 | §12 | Adds `scripts/ingest.py` (`prices` / `fred` sub-commands, registry-driven). | Entry point for the real runs. |

## 16. Revision 2 — first live FRED run (APPROVED 2026-12-08)

Evidence: runs `01a25544-cd38-…` (partial: DGS10, T10Y2Y failed) and `01a25548-6679-…` (success), 2026-12-08. Units and frequencies of all 10 series matched the registry.

| # | Section | Change | Reason |
|---|---|---|---|
| R6 | §3.3 | An observation is backfilled only if **`period_end(ref_date) < archive_start(series)`** (archive start = earliest real `realtime_start` of the series) **and** `lag_obs > max_plausible_lag_days`. After the archive starts, ALFRED's `realtime_start` is authoritative even when late; such observations get an `info` issue `late_release` instead of a synthetic row. | The current rule cannot tell archive artefacts from genuinely late releases. Live data: UNRATE Sep-2025 was first published 2025-11-20 (51 days, US government shutdown) and INDPRO Sep/Oct-2025 53–64 days late; the rule gave them synthetic rows at 14 / 21 days, i.e. **visible ~5–6 weeks before they existed** (look-ahead). Same effect on 113 BAA10Y days (2016-10..2017-03, lag up to 166 d), 32 VIXCLS days (lag up to 1,168 d), 40 days of DGS2/DGS10/DTB3 in 2005-06..2006-02 (lag 8–11 d) and 1 NFCI week. With R6 these become visible later (conservative), never earlier. |
| R7 | §5.1 | Windowed download uses windows of **1,000** vintage dates (`max_vintages_per_request`). | FRED's cap is 2,000, but it reported 2,001 vintage dates for a window holding exactly 2,000 (one boundary date counted on top). Already fixed in code with a regression test, since it is an implementation parameter, not a rule. |

Notes for the Phase 4 spec (no rule change): INDPRO is rebased across vintages (first-release vs latest level differs by up to 80 index points), so `mode="realtime"` levels are not comparable across base-year changes; transforms must stay vintage-consistent (§3.4). Share of backfilled observations inside the 2005+ backtest window: BAA10Y 41%, T10Y2Y 40%, NFCI 29%, VIXCLS 26%, DGS2/DGS10/DTB3 2.7%, CPI/INDPRO/UNRATE < 1%.

## 17. Revision 3 — Phase 4 PIT transforms (APPROVED 2026-12-09, with Spec 08)

Additive; existing loaders and outputs unchanged. Full text in Spec 08 §4.

| # | Section | Change |
|---|---|---|
| R8 | §6 | `load_macro_rows(series_ids, *, as_of)`: every vintage row (synthetic backfill included) with `realtime_start ≤ κ(as_of)`, `realtime_end` **censored** to open when it falls after `κ(as_of)` (a later closing date reveals a later revision). |
| R9 | §3.4 | `core.macro_pit.derive_vintages`: vintage-consistent transforms (`log_yoy`, `ma3`, `sahm_gap`, `level`) as derived vintage tables whose rows live on the intersections of the source intervals; `visible_at(derive(R), κ) = g(visible_at(R, κ))`. Resolves the INDPRO rebasing note of R2. |
