# Spec 01 — Data Lake

| Field | Value |
|---|---|
| Status | **APPROVED — 2026-12-07** · Rev 1 (§12), Rev 2 (§13) and Rev 3 (§14) **APPROVED — 2026-12-07** |
| Package | `quant_os.data` (I/O), `quant_os.core` (pure transforms) |
| Depends on | Spec 00 (global conventions) |
| Delivery | §3–§6 prices → **Phase 0**; §7 FRED macro → **Phase 1**, superseded by **Spec 03** (Rev 3) |

---

## 1. Purpose

Build a local, reproducible, point-in-time data store that every other stage reads from. It answers one question correctly: **"What did we know about prices and macro data at the close of date `t`?"**

Out of scope: intraday data, fundamentals, non-USD assets, live trading feeds.

## 2. Layers

```
 vendor API ──▶ data/raw/  (immutable snapshots)  ──▶ data/processed/quant_os.duckdb  ──▶ loaders (numpy T×N)
                Parquet + manifest per pull             normalized tables + views          point-in-time API
```

| Layer | Location | Rule |
|---|---|---|
| **Raw** | `data/raw/{source}/{dataset}/{run_id}.parquet` | Vendor response as received, normalized only to Parquet (column names, types). Never edited. One `manifest.json` per run: URL (API key redacted), request params, UTC timestamp, row count, SHA-256 of the file. |
| **Processed** | `data/processed/quant_os.duckdb` | Validated, calendar-aligned tables (§4). Fully rebuildable from raw — deleting the DuckDB file and replaying raw snapshots must reproduce it bit-for-bit (except `ingested_at`). |
| **Access** | `quant_os.data.loaders` | Read-only, point-in-time functions returning the wide `T × N` format of Spec 00 §6. |

Neither layer is versioned in git (Spec 00, `.gitignore`).

## 3. Price source (Phase 0)

- **Provider:** **Tiingo** end-of-day API (free tier, API key via `.env`). Rationale: official API with stable terms, returns **raw** close plus `divCash` and `splitFactor`, so we can build our own total-return series and audit it.
- Providers are behind a `PriceProvider` protocol (`fetch(ticker, start, end) -> polars.DataFrame`) so a second source (e.g. Yahoo via `yfinance`, Stooq) can be added for cross-checks without touching downstream code.
- **Universe (Spec 00 §8):** `SPY, TLT, GLD, EFA, VNQ`, stored in a versioned `assets` registry (§4.1), not hardcoded in functions.
- **History start:** `2005-01-03` — first NYSE session at which all five ETFs trade (GLD listed 2004-11-18, the latest). Earlier history may be ingested but is NaN-padded per Spec 00 §4.2.

### 3.1 Total-return construction (pure, in `quant_os.core.returns`)

From raw fields — close `C_t`, cash dividend `D_t` (ex-date), split factor `s_t` (new shares per old share on the ex-date, 1 otherwise):

```
R_t = (C_t · s_t + D_t) / C_{t−1} − 1          simple total return, dividend reinvested at close of ex-date
r_t = ln(1 + R_t)                               log total return (canonical storage, Spec 00 §3)
TR_t = TR_{t0} · exp(Σ_{u≤t} r_u),  TR_{t0}=100 total-return index
```

- Vectorized with polars `shift`/`cum_sum`; no loops (CLAUDE.md rule 2).
- **Cross-check:** the vendor's `adjClose` return must match `R_t` within `|ΔR| ≤ 1e-6` on ≥ 99.5% of days; every mismatch is written to `data_quality_issues`. Large systematic mismatches fail the ingestion run.

## 4. DuckDB schema

Storage follows Spec 00 §6 (long format). All dates are `DATE`, all values `DOUBLE`.

### 4.1 `assets` — registry
| Column | Type | Notes |
|---|---|---|
| `asset_id` | VARCHAR PK | Ticker, upper case (`SPY`) |
| `name` | VARCHAR | |
| `asset_class` | VARCHAR | `equity_us`, `equity_dm_ex_us`, `rates_long`, `commodity_gold`, `real_estate` |
| `currency` | VARCHAR | `USD` |
| `exchange` | VARCHAR | `NYSE ARCA` |
| `inception_date` | DATE | First trading day per vendor |
| `source` | VARCHAR | `tiingo` |

Seeded from a committed `src/quant_os/data/registry/assets.toml`.

### 4.2 `market_observations` — raw-but-validated fields
| Column | Type | Notes |
|---|---|---|
| `date` | DATE | NYSE trading day |
| `asset_id` | VARCHAR | FK → `assets` |
| `field` | VARCHAR | `open, high, low, close, volume, dividend, split_factor, vendor_adj_close` |
| `value` | DOUBLE | |
| `source` | VARCHAR | |
| `run_id` | VARCHAR | FK → `ingestion_log` |
| `ingested_at` | TIMESTAMP | UTC |

PK `(date, asset_id, field, source)`.

### 4.3 `returns_daily` — derived (materialized table, rebuilt per run)
`date, asset_id, simple_return, log_return, tr_index, is_ffilled` — built on the master calendar with Spec 00 §4.2 forward-fill (≤ 5 days, never leading). `is_ffilled = true` marks rows whose price was carried forward.

### 4.4 `calendar_nyse`
`date` — every NYSE session from 1990-01-02 to the last completed session. Generated with `exchange_calendars` (pandas at the boundary only, converted immediately to polars).

### 4.5 `ingestion_log`
`run_id (PK, UUIDv7), source, dataset, params_json, started_at, finished_at, rows_raw, rows_loaded, status (success|partial|failed), raw_path, sha256, error`.

### 4.6 `data_quality_issues`
`run_id, entity_id (asset or series), date, check, severity (info|warn|error), detail`.

## 5. Ingestion pipeline

```
fetch ─▶ write raw snapshot + manifest ─▶ validate ─▶ upsert market_observations ─▶ rebuild returns_daily ─▶ log
```

1. **Idempotent.** Re-running the same request leaves processed tables unchanged (upsert on PK). Incremental mode fetches from `last_date − 5 sessions` to catch late corrections.
2. **Vendor revisions.** If an existing `(date, asset_id, field)` value changes, the new value wins and a `warn` issue records old vs new. History of the raw layer keeps both.
3. **Atomic.** Each run writes inside one DuckDB transaction; failure rolls back and logs `status = failed`.
4. **Network.** `httpx` with timeout 30 s, 3 retries, exponential backoff (1, 2, 4 s) on 429/5xx, client-side rate limit. API keys only from `pydantic-settings` (`TIINGO_API_KEY`, `FRED_API_KEY`); never logged, never in URLs written to manifests.

## 6. Validation checks (before load)

| Check | Severity | Action |
|---|---|---|
| Duplicate `(date, asset_id)` in vendor response | error | Fail run |
| `close ≤ 0`, `high < low`, close outside `[low, high]` | error | Drop row, log |
| Row dated on a non-NYSE session (holiday/weekend) | warn | Drop row, log |
| Missing NYSE session inside asset's live range | warn | Leave gap; forward-fill applied only in `returns_daily` (≤ 5 days) |
| `|R_t| > 25%` in one day | warn | Keep, log (flag, never delete) |
| `split_factor ∉ {1}` and not a "clean" ratio (e.g. 2, 3, 0.5, 1/3 ±1e-9) | warn | Keep, log |
| Stale price: identical close for > 5 sessions with zero volume | warn | Keep, log |
| TR vs vendor `adjClose` mismatch (§3.1) | warn / error | As in §3.1 |

## 7. FRED macro data (Phase 1)

### 7.1 Point-in-time model
Macro values are revised. We store **all vintages** from ALFRED:

`macro_observations(series_id, ref_date, value, realtime_start, realtime_end, run_id, ingested_at)`, PK `(series_id, ref_date, realtime_start)`.

- `realtime_start` = date the value was first published. Per Spec 00 §4.4, a value is **usable from the first NYSE session strictly after `realtime_start`**.
- As-of query at `t`: for each `ref_date`, take the row with the latest `realtime_start < t` (i.e. `realtime_start ≤ t − 1 session`).
- **Pre-vintage history:** when ALFRED has no vintage for an observation (backfilled history), we apply a conservative **publication lag** from the series registry (e.g. CPI: reference month end + 45 days) and flag `is_lag_assumed = true`.
- ALFRED requests are paginated (≤ 2,000 vintage dates per call).

### 7.2 Initial series registry (`src/quant_os/data/registry/fred_series.toml`)
| Series | Meaning | Freq | Revised? | Unit handling |
|---|---|---|---|---|
| `DTB3` | 3M T-bill (risk-free, Spec 00 §3) | D | No | % → decimal |
| `DGS2`, `DGS10` | 2Y, 10Y Treasury yields | D | No | % → decimal |
| `T10Y2Y` | 10Y–2Y slope | D | No | % → decimal |
| `BAMLH0A0HYM2` | HY OAS | D | No | % → decimal |
| `VIXCLS` | VIX | D | No | level |
| `NFCI` | Chicago Fed financial conditions | W | Yes | index |
| `CPIAUCSL` | CPI, SA | M | Yes | index → YoY computed downstream |
| `UNRATE` | Unemployment rate | M | Yes | % → decimal |
| `INDPRO` | Industrial production | M | Yes | index |

Unit conversion (% → decimal) happens once at ingestion (Spec 00 §3).

## 8. Public API (`quant_os.data`)

```python
ingest_prices(tickers: Sequence[str], start: date, end: date | None = None,
              provider: PriceProvider | None = None) -> IngestionReport
ingest_fred(series_ids: Sequence[str], start: date, end: date | None = None) -> IngestionReport

load_returns(assets: Sequence[str], start: date, end: date, *,
             kind: Literal["log", "simple"], as_of: date | None = None) -> ReturnPanel
load_macro(series_ids: Sequence[str], start: date, end: date, *,
           as_of: date) -> MacroPanel
```

- `ReturnPanel` / `MacroPanel`: frozen `pydantic` models holding `dates` (`np.ndarray[datetime64[D]]`), `columns` (`tuple[str, ...]`), `values` (`np.ndarray[float64]`, `T × N`, NaN where missing) and the return `kind` (typed per Spec 00 §3).
- `as_of` for prices: no row with `date > as_of`. For macro, `as_of` is **mandatory** — there is no "latest vintage" default, so look-ahead cannot happen by omission.

## 9. Dependencies to add

Runtime: `polars`, `duckdb`, `pyarrow` (DuckDB ↔ polars interchange), `numpy`, `httpx`, `pydantic`, `pydantic-settings`, `exchange-calendars`.
Dev: `pytest`, `hypothesis`, `respx` (HTTP mocking).
Plus a committed `.env.example` with `TIINGO_API_KEY=` and `FRED_API_KEY=` placeholders.

## 10. Tests

No test touches the network; HTTP is mocked with recorded fixtures. A single live smoke test is marked `@pytest.mark.network` and skipped by default.

**Math properties (`tests/math_properties/test_total_return.py`)**
- With `D = 0`, `s = 1`: `R_t = C_t / C_{t−1} − 1` exactly.
- A 2:1 split with no dividend yields `R_t` identical to the pre-split economic return.
- `TR` index is invariant to scaling all prices by a constant (hypothesis).
- `exp(Σ r) − 1` over any window equals the compounded simple return to `1e-12`.

**Dirty data (`tests/integration/test_ingest_prices.py`)**
- Vendor rows on a holiday are dropped and logged.
- Duplicate dates fail the run and roll back the DuckDB transaction.
- 3-day gap is forward-filled; 7-day gap stays NaN (Spec 00 §4.2).
- Leading NaNs for a late-listed asset are never back-filled.
- Negative / zero close is rejected.
- Re-running ingestion is idempotent (table hash unchanged).
- Vendor revision overwrites value and emits a `warn` issue.

**Point-in-time**
- `load_returns(as_of=t)` is unchanged when data after `t` is modified (Spec 00 §7 look-ahead fixture).
- `load_macro(as_of=t)` returns the first-release value of a series revised after `t`.
- A value with `realtime_start = t` is **not** visible at `as_of = t`, only at `t + 1 session`.

## 11. Decisions log

Open questions raised in the draft, resolved by the project owner on 2026-12-07:

| # | Question | Decision |
|---|---|---|
| 1 | Price provider | **Tiingo** (§3) |
| 2 | Total return | **Built in-house** from raw close, dividends and splits; cross-checked against vendor `adjClose` (§3.1) |
| 3 | History start | **2005-01-03** (§3) |
| 4 | Vendor revisions | **Overwrite in processed + `warn` issue**; the raw layer keeps both versions (§5) |
| 5 | FRED series | **§7.2 list approved** for Phase 1 |

Any change to these decisions requires a new revision of this spec and re-approval.

## 12. Revision 1 — implementation findings (APPROVED 2026-12-07)

Raised while implementing Phase 0. The code in `src/quant_os/data/` already follows this revision.

| # | Section | Change | Reason |
|---|---|---|---|
| R1 | §3.1 | *(Formula superseded by R7.)* The `adjClose` cross-check compares the vendor-adjusted return with the **vendor-convention return** `R^v_t = C_t·s_t / (C_{t−1} − D_t) − 1`, built from our raw fields; not with our economic `R_t`. Tolerance `1e-6`, match rate `≥ 99.5%` **per asset**, evaluated on consecutive rows of the fetched batch. | Vendors back-adjust CRSP-style (prior prices × `(1 − D/C_{t−1})`), which differs from our reinvest-at-ex-date-close `R_t` by ≈ `d·R + d²` on every ex-dividend day (≈ 1e-4). TLT pays monthly, so ≈ 5% of days would mismatch and every real run would fail the 99.5% gate. The new check still audits that closes, dividends and splits are mutually consistent with the vendor's own adjustment. Our economic `R_t` (§3.1) is unchanged. |
| R2 | §6 | All checks run on the fetched batch **before** loading (missing sessions within the batch's per-asset date range; extreme returns, stale prices and the cross-check on consecutive batch rows). | Stored `vendor_adj_close` values from earlier runs are on an older adjustment basis, so comparing across runs would raise false mismatches. The 5-session incremental overlap keeps run boundaries covered. |
| R3 | §8 | `ingest_prices(tickers, start=None, end=None, provider=None, *, settings=None)`: `start=None` means incremental (last stored date − 5 sessions, or 2005-01-03 if the asset has no data yet). `load_returns(..., source="tiingo", settings=None)`. | Incremental mode (§5.1) needs a way to be invoked; `settings` injects paths for tests. |
| R4 | §8 | `load_returns(as_of=t)` **recomputes** returns from observations dated `≤ t`, rather than filtering the latest `returns_daily`. | Forward-fill decisions depend on whether a later print exists. Filtering would leak hindsight: a 2-day gap ending at `t` would show as filled with zeros. Covered by a test. |
| R5 | §2 | Manifest file is `{run_id}.manifest.json` next to `{run_id}.parquet`. | One manifest per run, without overwriting. |
| R6 | §4.3 | `returns_daily` spans each source's first to last observed date on the NYSE calendar. An asset listed later has null rows before listing. | Spec 00 §4.2: leading NaNs are kept, never filled. |

## 13. Revision 2 — first real Tiingo run (APPROVED 2026-12-07)

Evidence: run `01a25279-fdd9-79a4-9faf-6edf3584a713` (27,584 rows, 2005-01-03 → 2026-12-07) failed the R1 gate on SPY, TLT, EFA and VNQ (match rate 95.4%–99.3%, all misses on ex-dividend days). Recomputed against our economic `R_t`, Tiingo `adjClose` matched on **100%** of 27,579 day pairs, with a maximum error of `6.3e-12`. Tiingo reinvests dividends at the ex-date close, exactly like §3.1.

| # | Section | Change |
|---|---|---|
| R7 | §3.1, §6 | The `adjClose` cross-check compares the vendor-adjusted return with **our** `R_t = (C_t·s_t + D_t)/C_{t−1} − 1` (the original Rev 0 wording). The R1/R2 mechanics stay: tolerance `1e-6`, match rate `≥ 99.5%` per asset, consecutive rows of the fetched batch. The vendor-convention formula `R^v_t` is removed. |
| R8 | §6 | Split-ratio check: a ratio `s` is "clean" if `s·q` or `q/s` is within a **relative** `1e-5` of an integer, for some `q ∈ 1..10`. Tiingo publishes EFA's 2005-06-09 3:1 split as `3.000003`. |

## 14. Revision 3 — Phase 1 macro moves to Spec 03 (APPROVED 2026-12-07)

Phase 1 needed far more detail on FRED/ALFRED than §7 holds. It lives in `specs/03_macro_data_lake.md`; this revision only points there.

| # | Section | Change |
|---|---|---|
| R9 | §7 | **Superseded by Spec 03 §3–§5.** The visibility rule is `realtime_start ≤ t − 1 calendar day ≤ realtime_end`; the parenthetical "`≤ t − 1 session`" of §7.1 is dropped (it disagreed with the first sentence on weekend releases). |
| R10 | §7.2 | Registry replaced by Spec 03 §4. `BAMLH0A0HYM2` is removed (FRED serves only a rolling 3-year window since April 2026) and replaced by `BAA10Y`. |
| R11 | §8 | `ingest_fred` / `load_macro` signatures replaced by Spec 03 §6; adds `load_macro_vintage` and `load_risk_free`. |
| R12 | §4.1 | `asset_class` values extended with `equity_us_small`, `equity_em`, `rates_short`, `rates_intermediate`, `inflation_linked`, `credit_ig`, `credit_hy`, `credit_em`, `commodity_broad` (Spec 03 §9). |
