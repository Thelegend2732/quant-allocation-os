# Changelog

All notable changes to this project are documented here. Format based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/); versioning follows [SemVer](https://semver.org/).

## [Unreleased]

### Added
- `specs/01_data_lake.md` approved: raw/processed layers, Tiingo prices, in-house total return, DuckDB schema, quality checks, point-in-time FRED design.
- `specs/00_convenciones_globales.md` approved: USD base, 252-day annualization, log/simple return split, NYSE calendar, NaN policy, `float64` precision rules.
- Project scaffolding: `uv` project (Python 3.11+), `src/quant_os` package layout, test folders, data folders.
- Master docs: `CLAUDE.md`, `ARCHITECTURE.md`, `ROADMAP.md`, `CHANGELOG.md`.
- `.gitignore` covering virtualenvs, secrets, local data, DuckDB and Parquet files.
