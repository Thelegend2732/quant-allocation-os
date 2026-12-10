"""Spec 12 T1–T2: artifact index, staleness, rebuild commands, schema validation (fixture tree)."""

from __future__ import annotations

import os
from pathlib import Path

import polars as pl
import pytest

from quant_os.api import stress as api_stress
from quant_os.api.dashboard import (
    BUILD_ORDER,
    REGISTRY,
    STRESS_CACHE_VERSION,
    ArtifactIndex,
    CacheVersionError,
    SchemaError,
    load_backtest,
    load_fast_lane,
    load_table,
    load_tables,
)
from tests.integration.dashboard_fixture import AS_OF, T, build_reports


@pytest.fixture
def reports(tmp_path: Path) -> Path:
    return build_reports(tmp_path / "reports")


def test_t1_scan_presence_as_of_and_caches(reports: Path) -> None:
    idx = ArtifactIndex.scan(reports)
    assert not idx.is_empty
    assert idx.as_of_options == [str(AS_OF)]
    req = [s.key for s in REGISTRY if s.required]
    assert all(idx.artifacts[k].present for k in req)
    assert not idx.artifacts["bl_posterior_asof"].present  # optional, absent in the fixture
    st = idx.status()
    assert set(st.columns) >= {"artifact", "present", "stale", "rebuild"} and st.height == len(REGISTRY)
    assert all(idx.missing_for(p) == [] for p in range(7))
    assert [lbl for lbl, _ in idx.html_reports()] == ["Stress and Monte Carlo (Phase 4)"]


def test_t1_cache_version_matches_engine() -> None:
    assert STRESS_CACHE_VERSION == api_stress.STRESS_CACHE_VERSION


def test_t1_empty_tree(tmp_path: Path) -> None:
    idx = ArtifactIndex.scan(tmp_path / "nothing")
    assert idx.is_empty and idx.as_of_options == [] and idx.stale() == frozenset()
    miss = idx.missing_for(6)
    assert miss and all(a.producer in BUILD_ORDER for a in miss)  # every banner names a rebuild command
    with pytest.raises(FileNotFoundError, match="run_stress_phase4"):
        load_fast_lane(idx)


def test_t1_staleness(reports: Path) -> None:
    idx = ArtifactIndex.scan(reports)
    assert idx.stale() == frozenset()
    m = next(iter(idx.stress_caches.values())) / "manifest.json"
    future = (reports / "stress_episodes.csv").stat().st_mtime + 100
    os.utime(m, (future, future))  # backtest rebuilt after the CSVs were written (E2)
    stale = ArtifactIndex.scan(reports).stale()
    assert "stress_episodes" in stale and "performance_summary" not in stale


def test_t1_missing_required_artifact(reports: Path) -> None:
    (reports / "stress_reverse.csv").unlink()
    idx = ArtifactIndex.scan(reports)
    assert [a.key for a in idx.missing_for(6)] == ["stress_reverse"]
    assert [a.key for a in idx.missing_for(5)] == []
    with pytest.raises(FileNotFoundError, match="run_stress_phase4"):
        load_table(idx, "stress_reverse")


def test_t1_cache_version_mismatch(reports: Path) -> None:
    import numpy as np

    idx = ArtifactIndex.scan(reports)
    p = next(iter(idx.stress_caches.values())) / "sigmas_t.npz"
    with np.load(p) as z:
        data = {k: z[k] for k in z.files}
    data["version"] = np.array("spec09-v0")
    np.savez_compressed(p, **data)
    with pytest.raises(CacheVersionError):
        load_fast_lane(ArtifactIndex.scan(reports))


def test_t1_fast_lane_and_backtest_load(reports: Path) -> None:
    idx = ArtifactIndex.scan(reports)
    fl = load_fast_lane(idx)
    assert fl.t == T and fl.as_of == AS_OF and len(fl.assets) == 14
    assert set(fl.sigmas) == {"Σ_stress", "Σ_t", "Σ_calm", "Σ_mix"}
    assert "60/40" in fl.portfolios and "(a) ERC policy" in fl.portfolios
    assert fl.paths is not None and fl.paths.log_returns.dtype.name == "float64"
    assert load_fast_lane(idx, with_paths=False).paths is None
    assert load_backtest(idx, str(AS_OF)).height > 0


def test_t2_every_registered_csv_validates(reports: Path) -> None:
    idx = ArtifactIndex.scan(reports)
    for s in REGISTRY:  # registered artifacts (non-temporal)
        if idx.artifacts[s.key].present:
            df = load_table(idx, s.key)
            assert set(s.columns) <= set(df.columns)


def test_t2_dropped_column_is_a_schema_error(reports: Path) -> None:
    p = reports / "performance_summary.csv"
    pl.read_csv(p).drop("mdd").write_csv(p)
    idx = ArtifactIndex.scan(reports)
    with pytest.raises(SchemaError, match="mdd"):
        load_table(idx, "performance_summary")
    tabs = load_tables(idx, ["performance_summary", "stress_episodes"])
    assert set(tabs) == {"stress_episodes"}  # the invalid table is omitted, the others load (E4)
    with pytest.raises(KeyError):
        load_table(idx, "not_an_artifact")
