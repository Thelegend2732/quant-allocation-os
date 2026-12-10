"""Artifact index and loaders of the Spec 12 dashboard (I/O only; no computation, no network).

The dashboard reads what the report scripts wrote under ``reports/`` (CSV, HTML) and
``reports/cache/`` (Phase 5 PIT cache, Spec 09 backtest and fast-lane NPZ). It never opens the
DuckDB lake, never reads ``.env`` and never downloads anything.
"""

from __future__ import annotations

import datetime as dt
import hashlib
import re
from pathlib import Path
from typing import Literal

import numpy as np
import polars as pl
from pydantic import BaseModel, ConfigDict

from quant_os.simulation.regime_mc import MCPaths
from quant_os.viz.summary import FastLaneInputs

REPORTS_DIR = Path("reports")
STRESS_CACHE_SUBDIR = Path("cache/phase4_stress")
PHASE5_CACHE_SUBDIR = Path("cache/phase5")
STRESS_CACHE_VERSION = "spec09-v1"  # must equal quant_os.api.stress.STRESS_CACHE_VERSION (test T1)
SCHEMA_ROWS = 20_000  # schema inference rows: full-file inference costs ≈ 15× on the large CSVs
_KEY_RE = re.compile(r"^(\d{4}-\d{2}-\d{2})_[0-9a-f]{16}$")

ArtifactKind = Literal["csv", "html", "npz", "parquet", "dir"]


class ArtifactSpec(BaseModel):
    """A registered artifact: file name, producer command, pages, required columns."""

    model_config = ConfigDict(frozen=True)
    key: str
    filename: str
    kind: ArtifactKind
    producer: str
    pages: tuple[int, ...]
    columns: tuple[str, ...] = ()
    required: bool = True


def _csv(key: str, producer: str, pages: tuple[int, ...], columns: tuple[str, ...], required: bool = True
         ) -> ArtifactSpec:
    return ArtifactSpec(key=key, filename=f"{key}.csv", kind="csv", producer=producer, pages=pages, columns=columns,
                        required=required)


_DQ = "uv run python scripts/data_quality_report.py --out reports/"
_RISK = "uv run python scripts/run_risk_phase2.py --as-of 2026-12-07 --window 252 --out reports/"
_TAIL = "uv run python scripts/run_tail_phase2.py --as-of 2026-12-07 --window 756 --p 0.05 --out reports/"
_HRP = "uv run python scripts/run_hrp_phase0.py --as-of 2026-12-07 --window 252 --out reports/"
_REG = "uv run python scripts/run_regimes_phase4.py --as-of 2026-12-09 --out reports/"
_OPT = "uv run python scripts/run_optimizers_phase3.py --as-of 2026-12-07 --out reports/"
_BL = "uv run python scripts/run_black_litterman_phase3.py --as-of 2026-12-07 --out reports/"
_PERF = "uv run python scripts/run_performance_phase5.py --as-of 2026-12-09 --out reports/"
_ROB = "uv run python scripts/run_robustness_phase5.py --as-of 2026-12-09 --out reports/ --cache-only"
_STRESS = "uv run python scripts/run_stress_phase4.py --as-of 2026-12-09 --out reports/ --cache-only"

REGISTRY: tuple[ArtifactSpec, ...] = (
    _csv("data_quality_prices", _DQ, (1,), ("asset_id", "first_date", "last_date", "live_sessions", "adj_match_rate")),
    _csv("data_quality_macro", _DQ, (1,), ("series_id", "category", "frequency", "observations", "vintages")),
    _csv("data_quality_coverage", _DQ, (1,), ("entity_id", "kind", "year", "share")),
    _csv("data_quality_issues", _DQ, (1,), ("entity_id", "check", "severity"), required=False),
    _csv("data_quality_runs", _DQ, (1,), ("run_id", "source", "status"), required=False),
    _csv("risk_estimators_history", _RISK, (0, 2), ("date", "estimator", "condition", "frobenius_loss",
                                                    "hrp_turnover", "shrinkage", "n_factors")),
    _csv("tail_dependence_history", _TAIL, (2,), ("date", "asset_a", "asset_b", "lambda_l", "t_lambda"),
         required=False),
    _csv("tail_risk_history", _TAIL, (2,), ("date", "portfolio", "method", "alpha", "var", "es"), required=False),
    _csv("hrp_weights_history", _HRP, (2,), ("date",), required=False),
    _csv("regime_history", _REG, (3,), ("date", "state", "filtered", "predicted")),
    _csv("regime_moments_asof", _REG, (3,), ("asset", "vol_calm", "vol_neutral", "vol_stress")),
    _csv("regime_allocation_summary", _REG, (3,), ("variant", "method", "preset"), required=False),
    _csv("regime_features", _REG, (3,), ("date", "feature", "value"), required=False),
    _csv("optimizers_history", _OPT, (4,), ("date", "method", "preset", "asset", "weight", "rc_var", "ces_share")),
    _csv("optimizers_summary", _OPT, (4,), ("allocator", "preset", "turnover_annual", "vol_ann_median")),
    _csv("bl_posterior_asof", _BL, (4,), ("asset", "w_eq", "pi_ann", "mu_bl_ann"), required=False),
    _csv("performance_summary", _PERF, (0, 5), ("strategy", "sample", "cagr", "vol", "sharpe", "mdd", "calmar",
                                                "turnover_ann")),
    _csv("performance_daily", _PERF, (5,), ("sample", "strategy", "date", "wealth_net_10", "drawdown_net_10")),
    _csv("performance_tests", _PERF, (0, 5), ("strategy", "baseline", "preset", "delta_sr", "p_holm",
                                              "significant_holm")),
    _csv("performance_regimes", _PERF, (5,), ("strategy", "regime", "sharpe"), required=False),
    _csv("robustness_cscv", _ROB, (0, 5), ("split", "selected", "sr_is_ann", "sr_oos_ann", "logit")),
    _csv("robustness_dsr", _ROB, (0, 5), ("trial", "SR", "DSR N=29")),
    _csv("robustness_costs", _ROB, (0, 5), ("strategy", "variable", "value", "table")),
    _csv("robustness_paths", _ROB, (5,), ("path", "sharpe"), required=False),
    _csv("stress_episodes", _STRESS, (0, 6), ("episode", "portfolio", "headline", "cum_return", "max_drawdown")),
    _csv("stress_shocks", _STRESS, (6,), ("shock", "cov", "portfolio", "headline", "pnl")),
    _csv("stress_reverse", _STRESS, (0, 6), ("portfolio", "headline", "loss", "cov", "distance")),
    _csv("stress_horizon_risk", _STRESS, (0, 6), ("portfolio", "model", "h", "alpha", "var", "es", "es_se")),
    _csv("stress_backtest", _STRESS, (0, 6), ("scheme", "portfolio", "model", "alpha", "n", "n_exceed", "kupiec_p",
                                              "ind_p", "z2", "z2_p")),
    _csv("garch_params", _STRESS, (0, 6), ("asset", "alpha", "gamma", "beta", "persistence", "vol_next",
                                           "vol_long_run")),
)
HTML_REPORTS: tuple[tuple[str, str], ...] = (
    ("data_quality.html", "Data quality (Phase 1)"), ("hrp_phase0.html", "HRP (Phase 0)"),
    ("risk_phase2.html", "Robust covariance (Phase 2)"), ("tail_phase2.html", "Copulas and tail risk (Phase 2)"),
    ("optimizers_phase3.html", "Optimizers (Phase 3)"), ("black_litterman_phase3.html", "Black–Litterman (Phase 3)"),
    ("regimes_phase4.html", "HMM regimes (Phase 4)"), ("stress_phase4.html", "Stress and Monte Carlo (Phase 4)"),
    ("performance_phase5.html", "Realized performance (Phase 5)"),
    ("robustness_phase5.html", "Overfitting and frictions (Phase 5)"),
)
BUILD_ORDER: tuple[str, ...] = ("uv run python scripts/ingest.py prices", "uv run python scripts/ingest.py fred",
                                _DQ, _HRP, _RISK, _TAIL, _OPT, _BL, _REG, _PERF, _ROB, _STRESS)


class SchemaError(ValueError):
    """A registered table lacks required columns (E4)."""


class CacheVersionError(ValueError):
    """A cache was written by a different code version (E3)."""


class Artifact(BaseModel):
    model_config = ConfigDict(frozen=True)
    key: str
    path: Path
    kind: ArtifactKind
    producer: str
    pages: tuple[int, ...]
    present: bool
    required: bool
    as_of: dt.date | None = None
    sha: str = ""
    mtime: float = 0.0
    size: int = 0


def _sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        h.update(f.read(1 << 20))
    h.update(str(path.stat().st_size).encode())
    return h.hexdigest()[:16]


def _cache_dirs(root: Path) -> list[tuple[dt.date, Path]]:
    if not root.is_dir():
        return []
    out = [(dt.date.fromisoformat(m.group(1)), p) for p in root.iterdir()
           if p.is_dir() and (m := _KEY_RE.match(p.name))]
    return sorted(out)


class ArtifactIndex(BaseModel):
    """What is on disk under ``reports_dir`` (Spec 12 §4)."""

    model_config = ConfigDict(frozen=True)
    reports_dir: Path
    artifacts: dict[str, Artifact]
    stress_caches: dict[str, Path]  # as_of ISO → directory with the fast-lane NPZ
    phase5_caches: dict[str, Path]

    @classmethod
    def scan(cls, reports_dir: Path = REPORTS_DIR) -> ArtifactIndex:
        arts: dict[str, Artifact] = {}
        for spec in REGISTRY:  # ≈ 30 registered artifacts (non-temporal)
            p = reports_dir / spec.filename
            ok = p.is_file()
            st = p.stat() if ok else None
            arts[spec.key] = Artifact(key=spec.key, path=p, kind=spec.kind, producer=spec.producer, pages=spec.pages,
                                      present=ok, required=spec.required, sha=_sha(p) if ok else "",
                                      mtime=st.st_mtime if st else 0.0, size=st.st_size if st else 0)
        stress = {str(d): p for d, p in _cache_dirs(reports_dir / STRESS_CACHE_SUBDIR)
                  if (p / "sigmas_t.npz").is_file()}
        p5 = {str(d): p for d, p in _cache_dirs(reports_dir / PHASE5_CACHE_SUBDIR)}
        return cls(reports_dir=reports_dir, artifacts=arts, stress_caches=stress, phase5_caches=p5)

    @property
    def as_of_options(self) -> list[str]:
        """``as_of`` values with a fast-lane cache, newest first."""
        return sorted(self.stress_caches, reverse=True)

    @property
    def is_empty(self) -> bool:
        return not any(a.present for a in self.artifacts.values()) and not self.stress_caches

    def stale(self) -> frozenset[str]:
        """Stress CSVs older than the newest Spec 09 cache they were produced from (E2)."""
        if not self.stress_caches:
            return frozenset()
        newest = max((p / "manifest.json").stat().st_mtime for p in self.stress_caches.values()
                     if (p / "manifest.json").is_file()) if any(
            (p / "manifest.json").is_file() for p in self.stress_caches.values()) else 0.0
        return frozenset(k for k, a in self.artifacts.items()
                         if a.present and a.producer == _STRESS and a.mtime < newest)

    def status(self) -> pl.DataFrame:
        st = self.stale()
        rows = [{"artifact": a.path.name, "pages": ",".join(map(str, a.pages)), "present": a.present,
                 "required": a.required, "stale": a.key in st, "size_kb": round(a.size / 1024, 1),
                 "rebuild": a.producer} for a in self.artifacts.values()]
        return pl.DataFrame(rows)

    def missing_for(self, page: int) -> list[Artifact]:
        return [a for a in self.artifacts.values() if page in a.pages and a.required and not a.present]

    def html_reports(self) -> list[tuple[str, Path]]:
        return [(label, self.reports_dir / f) for f, label in HTML_REPORTS if (self.reports_dir / f).is_file()]


def load_table(index: ArtifactIndex, key: str) -> pl.DataFrame:
    """Read a registered CSV and validate its required columns (E4)."""
    spec = next((s for s in REGISTRY if s.key == key), None)
    if spec is None:
        raise KeyError(f"unknown artifact {key!r}")
    a = index.artifacts[key]
    if not a.present:
        raise FileNotFoundError(f"{a.path} is missing — run: {a.producer}")
    df = pl.read_csv(a.path, infer_schema_length=SCHEMA_ROWS, try_parse_dates=True)
    miss = [c for c in spec.columns if c not in df.columns]
    if miss:
        raise SchemaError(f"{a.path.name}: missing column(s) {', '.join(miss)} — rebuild with: {a.producer}")
    return df


def load_tables(index: ArtifactIndex, keys: list[str] | tuple[str, ...]) -> dict[str, pl.DataFrame]:
    """Present and schema-valid tables among ``keys`` (absent or invalid ones are omitted)."""
    out: dict[str, pl.DataFrame] = {}
    for k in keys:  # registered artifacts (non-temporal)
        try:
            out[k] = load_table(index, k)
        except (FileNotFoundError, SchemaError):
            continue
    return out


def load_backtest(index: ArtifactIndex, as_of: str, kind: Literal["daily", "monthly"] = "daily") -> pl.DataFrame:
    p = index.stress_caches[as_of] / f"{kind}.parquet"
    if not p.is_file():
        raise FileNotFoundError(f"{p} is missing — run: {_STRESS.replace(' --cache-only', '')}")
    return pl.read_parquet(p)


def load_fast_lane(index: ArtifactIndex, as_of: str | None = None, *, with_paths: bool = True) -> FastLaneInputs:
    """Fast-lane inputs from ``sigmas_t.npz`` (and ``paths_fhs.npz``) of the Spec 09 cache (§7)."""
    if not index.stress_caches:
        raise FileNotFoundError(f"no dashboard cache under {index.reports_dir / STRESS_CACHE_SUBDIR} — run: {_STRESS}")
    key = as_of or index.as_of_options[0]
    d = index.stress_caches[key]
    with np.load(d / "sigmas_t.npz", allow_pickle=False) as z:
        if str(z["version"]) != STRESS_CACHE_VERSION:
            raise CacheVersionError(f"{d} was written by {z['version']}, code expects {STRESS_CACHE_VERSION}")
        assets = tuple(str(x) for x in z["assets"])
        names = [str(x) for x in z["portfolio_names"]]
        corr = z["oi_corr"]
        scen = z["oi_scenarios"]
        fl = dict(
            as_of=dt.date.fromisoformat(str(z["as_of"])), t=dt.date.fromisoformat(str(z["t"])), assets=assets,
            sigmas={"Σ_stress": z["sigma_stress"], "Σ_t": z["sigma_t"], "Σ_calm": z["sigma_calm"],
                    "Σ_mix": z["sigma_mix"]},
            sessions=z["sessions"].astype("datetime64[D]"), simple=z["simple"], rf=z["rf"],
            portfolios={**dict(zip((str(x) for x in z["headline_names"]), z["headline_weights"], strict=True)),
                        **dict(zip(names, z["portfolio_weights"], strict=True))},
            headline=tuple(str(x) for x in z["headline_names"]),
            oi_cov=z["oi_cov"], oi_cov_assets=tuple(str(x) for x in z["oi_cov_assets"]),
            oi_cov_n_obs=int(z["oi_cov_n_obs"]), oi_universe=tuple(str(x) for x in z["oi_universe"]),
            oi_corr=corr if corr.size else None, oi_scenarios=scen if scen.size else None,
            oi_scenario_assets=tuple(str(x) for x in z["oi_scenario_assets"]),
            oi_scenario_n_obs=int(z["oi_scenario_n_obs"]),
            asset_classes=dict(zip((str(x) for x in z["oi_class_assets"]), (str(x) for x in z["oi_class_names"]),
                                   strict=True)))
    paths = None
    pp = d / "paths_fhs.npz"
    if with_paths and pp.is_file():
        with np.load(pp, allow_pickle=False) as z:
            paths = MCPaths(assets=tuple(str(x) for x in z["assets"]), as_of=fl["t"], kernel=str(z["kernel"]),
                            regime=str(z["regime"]), log_returns=z["log_returns"].astype(np.float64),
                            states=z["states"].astype(np.int64), seed=int(z["seed"]))
    return FastLaneInputs(**fl, paths=paths)


__all__ = [
    "BUILD_ORDER", "HTML_REPORTS", "REGISTRY", "Artifact", "ArtifactIndex", "ArtifactSpec", "CacheVersionError",
    "SchemaError", "load_backtest", "load_fast_lane", "load_table", "load_tables",
]
