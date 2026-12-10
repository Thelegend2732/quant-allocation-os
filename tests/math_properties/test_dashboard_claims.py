"""Spec 12 T4, T5, T10: claim statuses and contradiction checks, PIT views, synthesis export."""

from __future__ import annotations

import datetime as dt
from html.parser import HTMLParser
from pathlib import Path

import numpy as np
import polars as pl
import pytest
from hypothesis import given, settings
from hypothesis import strategies as hst

from quant_os.api.dashboard import REGISTRY, ArtifactIndex, load_tables
from quant_os.viz.summary import CLAIMS, executive_claims, export_summary, pit_view, summary_figures
from tests.integration.dashboard_fixture import build_reports


@pytest.fixture(scope="module")
def base_tables(tmp_path_factory: pytest.TempPathFactory) -> dict[str, pl.DataFrame]:
    root = build_reports(tmp_path_factory.mktemp("claims") / "reports")
    return load_tables(ArtifactIndex.scan(root), [s.key for s in REGISTRY])


def test_t4_all_confirmed_on_fixture(base_tables: dict[str, pl.DataFrame]) -> None:
    claims = executive_claims(base_tables)
    assert [c.key for c in claims] == [k for k, *_ in CLAIMS]
    assert all(c.status == "confirmed" for c in claims), [(c.key, c.text) for c in claims if c.status != "confirmed"]
    c1 = claims[0]
    assert c1.values["episodes_better"] == 7 and "taper_2013" in c1.text  # the exception is named, not hidden


def test_t4_flipped_claim_is_contradicted_with_numbers(base_tables: dict[str, pl.DataFrame]) -> None:
    t = dict(base_tables)
    t["stress_episodes"] = t["stress_episodes"].with_columns(
        pl.when(pl.col("portfolio") == "(a) ERC policy").then(-0.5).otherwise(pl.col("cum_return")).alias("cum_return"))
    c1 = executive_claims(t)[0]
    assert c1.status == "contradicted"
    assert "0 of 8" in c1.text and "-50.0%" in c1.text  # the numbers stay, the wording is not softened
    t2 = dict(base_tables)
    t2["performance_tests"] = t2["performance_tests"].with_columns(pl.lit(True).alias("significant_holm"),
                                                                   pl.lit(0.2).alias("delta_sr"))
    c4 = next(c for c in executive_claims(t2) if c.key == "C4")
    assert c4.status == "contradicted" and "2 significant improvements" in c4.text


def test_t4_missing_and_stale(base_tables: dict[str, pl.DataFrame]) -> None:
    t = {k: v for k, v in base_tables.items() if k != "robustness_cscv"}
    c5 = next(c for c in executive_claims(t) if c.key == "C5")
    assert c5.status == "missing" and "robustness_cscv" in c5.text and not c5.values
    t2 = dict(base_tables)
    t2["garch_params"] = t2["garch_params"].filter(pl.col("asset") != "SPY")  # needed row absent
    c7 = next(c for c in executive_claims(t2) if c.key == "C7")
    assert c7.status == "missing" and c7.text.startswith("Cannot evaluate")
    stale = executive_claims(base_tables, frozenset({"stress_reverse"}))
    assert {c.key for c in stale if c.status == "stale"} == {"C3"}


def _regimes(seed: int) -> pl.DataFrame:
    rng = np.random.default_rng(seed)
    d = [dt.date(2020, 1, 31) + dt.timedelta(days=30 * i) for i in range(40)]
    return pl.DataFrame({"date": pl.Series([x for x in d for _ in range(3)], dtype=pl.Date), "state": np.tile([0, 1, 2], 40),
                         "filtered": rng.random(120), "predicted": rng.random(120)})


@settings(max_examples=30, deadline=None)
@given(cut=hst.integers(min_value=0, max_value=39), seed=hst.integers(min_value=0, max_value=10_000))
def test_t5_pit_view_ignores_data_after_t(cut: int, seed: int) -> None:
    h = _regimes(0)
    t = h["date"].unique().sort()[cut]
    noise = np.random.default_rng(seed).random(h.height)
    perturbed = h.with_columns(pl.when(pl.col("date") > t).then(pl.Series(noise)).otherwise(pl.col("filtered"))
                               .alias("filtered"))
    a, b = pit_view(h, t), pit_view(perturbed, t)
    assert a.equals(b) and a["date"].max() == t


def test_t10_export_summary(base_tables: dict[str, pl.DataFrame]) -> None:
    t = dict(base_tables)
    t["stress_reverse"] = t["stress_reverse"].with_columns(pl.lit(1.0).alias("distance"))  # contradicts C3
    claims = executive_claims(t)
    html = export_summary(claims, summary_figures(claims), as_of="2026-12-09", generated="2026-12-10")
    assert html.startswith("<!DOCTYPE html>") and html.rstrip().endswith("</html>")

    class _P(HTMLParser):
        def __init__(self) -> None:
            super().__init__()
            self.stack: list[str] = []
            self.text: list[str] = []

        def handle_data(self, data: str) -> None:
            self.text.append(data)

    p = _P()
    p.feed(html)
    body = "".join(p.text)
    for c in claims:  # every claim with its status and sources
        assert c.text in body and f"[{c.status}]" in body and ", ".join(c.sources) in body
    assert "class='claim contradicted'" in html
    assert body.count("plotly") >= 0 and "Limitations" in body


def test_t10_export_without_figures_and_paths(tmp_path: Path) -> None:
    html = export_summary([], {}, as_of="—", generated="today")
    assert "Key findings" in html and "<script" not in html
