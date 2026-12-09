# CLAUDE.md — Quant Allocation OS

Operating manual for any AI agent (or human) working in this repository. The rules in **Mandatory rules** are non-negotiable.

## Project

Local, institutional-grade Python engine for asset allocation: robust risk estimation, macro regime detection, portfolio optimization, stress simulation and walk-forward backtesting. See `ARCHITECTURE.md` for the data flow and `ROADMAP.md` for the phase plan.

## Stack

| Concern | Library |
|---|---|
| DataFrames | `polars` (no pandas in `src/`, except at a library boundary that demands it, converted back immediately) |
| Local storage / SQL | `duckdb` |
| Numerics | `numpy`, `scipy` |
| Convex optimization | `cvxpy` |
| ML / clustering / covariance shrinkage | `scikit-learn` |
| Econometrics | `statsmodels` |
| Regime models | own `numpy`/`scipy` implementation (Spec 08); `hmmlearn` dev-only reference |
| Schemas, config, validation | `pydantic` |
| Tests | `pytest`, `hypothesis` |
| Charts | `plotly` |
| Dashboard | `streamlit` |

Environment and packages are managed **only** with `uv` (`uv add`, `uv run`, `uv sync`). Never `pip install` directly.

## Mandatory rules

1. **Spec-First protocol.** No code is written in `src/` until a spec `.md` for that module exists in `specs/` and the user has explicitly approved it. A spec states: purpose, inputs/outputs (types, shapes, units), formulas, edge cases, and the tests that will prove it. If the implementation must deviate from the spec, update the spec first and get it re-approved.
2. **Strict vectorization.** No Python `for`/`while` loops over time series (dates/observations). Use polars expressions, numpy broadcasting, `scipy` routines or matrix algebra. Loops are allowed only over a small, fixed set of non-temporal items (e.g. a handful of optimizers, CV folds, scenarios) and must be justified in a comment.
3. **Zero look-ahead bias.** Any value used at decision time `t` may depend only on information available at the close of `t` (or earlier, per the data's publication lag). Rolling/expanding windows only — never full-sample statistics inside a backtest. Macro series must be aligned on their **release** date, not their reference period. Every module that consumes time series must include a test proving that perturbing data after `t` does not change outputs at `t`.
4. **Dirty-data tests are mandatory.** Every public function is tested against: NaNs (leading, trailing, interior), perfectly or near-collinear assets, singular / non-PSD covariance, series shorter than the estimation window, single-asset universes, and constant (zero-variance) series. Use `hypothesis` for mathematical properties (weights sum to 1, PSD-ness, scale invariance, etc.) in `tests/math_properties/`.
5. **Run only the active module's tests** to save context and time, e.g. `uv run pytest tests/math_properties/test_hrp.py -q`. Run the full suite only before a commit that closes a roadmap item.
6. **Never hardcode API keys or secrets.** Read them from environment variables (loaded from a git-ignored `.env`) via a `pydantic` settings object. Document required variables in `.env.example` with placeholder values only.

## Conventions

- Global conventions (base currency, annualization, return type, calendars, NaN policy, numerical precision) live in `specs/00_convenciones_globales.md` and override anything else.
- Code, docstrings, specs and commit messages in **English**.
- Type hints everywhere; public functions have NumPy-style docstrings with formulas and units.
- Pure functions in `core`, `risk`, `optimizers`, `regimes`, `viz`; I/O only in `data`, `api` and `scripts/`.
- Commits follow Conventional Commits (`feat:`, `fix:`, `docs:`, `test:`, `refactor:`, `chore:`). Update `CHANGELOG.md` with each user-visible change.

## Layout

```
specs/                  approved module specs (source of truth)
src/quant_os/
  core/                 types, calendars, return transforms, numerical utils
  data/                 ingestion (prices, FRED) -> DuckDB / Parquet
  risk/                 covariance estimation, shrinkage, denoising, copulas
  regimes/              HMM / macro regime detection
  optimizers/           HRP, NCO, Black-Litterman, CVaR, Risk Parity, MVO
  simulation/           stress tests, scenario & Monte Carlo engines
  backtest/             walk-forward, CPCV, transaction costs
  viz/                  pure Plotly figure builders (data in, Figure out, no I/O)
  api/                  stable public entry points
dashboard/              Streamlit app
scripts/                runnable entry points (e.g. Phase 0 HRP report)
reports/                generated HTML/CSV reports, never committed
tests/math_properties/  property-based tests (hypothesis)
tests/integration/      end-to-end pipeline tests
data/raw, data/processed  local data, never committed
```
