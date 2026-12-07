# Changelog

All notable changes to this project are documented here. Format based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/); versioning follows [SemVer](https://semver.org/).

## [Unreleased]

### Fixed
- `adjClose` cross-check now compares against our economic total return (Spec 01 R7): Tiingo reinvests dividends at the ex-date close, so the CRSP-style formula of R1 rejected every ex-dividend day.
- Split-ratio check uses a relative `1e-5` tolerance (Spec 01 R8) so vendor-rounded ratios like `3.000003` are recognised as clean.

### Added
- `specs/02_hrp.md` approved: sample covariance on simple returns, correlation distance, Hierarchical Risk Parity (López de Prado 2016), Plotly report. Spec 00 Rev 1 adds `VAR_FLOOR` and `DEFAULT_COV_WINDOW`.
- First production load (2026-12-07): SPY, TLT, GLD, EFA, VNQ from Tiingo, 2005-01-03 to 2026-12-07. 27,585 vendor rows, 220,680 observations, status `success`, 0 data-quality issues; vendor `adjClose` matches our total return on 100% of day pairs. Phase 0 ingestion and return-computation items done.
- `quant_os.data`: Tiingo price ingestion with immutable raw Parquet snapshots + manifests, DuckDB processed layer, 8 pre-load quality checks, idempotent upserts with vendor-revision logging, and the point-in-time `load_returns` panel loader.
- `quant_os.core`: Spec 00 constants, typed errors, return conversions and vectorized total-return construction with the forward-fill policy.
- `.env.example` (`TIINGO_API_KEY`), test suite with mocked HTTP (71 tests).
- `specs/01_data_lake.md` approved: raw/processed layers, Tiingo prices, in-house total return, DuckDB schema, quality checks, point-in-time FRED design.
- `specs/00_convenciones_globales.md` approved: USD base, 252-day annualization, log/simple return split, NYSE calendar, NaN policy, `float64` precision rules.
- Project scaffolding: `uv` project (Python 3.11+), `src/quant_os` package layout, test folders, data folders.
- Master docs: `CLAUDE.md`, `ARCHITECTURE.md`, `ROADMAP.md`, `CHANGELOG.md`.
- `.gitignore` covering virtualenvs, secrets, local data, DuckDB and Parquet files.
