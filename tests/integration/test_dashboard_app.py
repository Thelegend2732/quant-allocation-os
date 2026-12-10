"""Spec 12 T8, T9, T11: headless Streamlit tests with ``streamlit.testing.v1.AppTest`` (no browser).

Pages 0–6 and the main fast-lane controls run inside pytest on the fixture ``reports/`` tree;
skipped with a reason when the optional ``dashboard`` extra is not installed (Q1).
"""

from __future__ import annotations

import ast
import datetime as dt
import json
import socket
from collections.abc import Iterator
from pathlib import Path

import polars as pl
import pytest

pytest.importorskip("streamlit", reason="optional extra: uv sync --extra dashboard")
from streamlit.testing.v1 import AppTest  # noqa: E402

from quant_os.api.dashboard import ArtifactIndex, load_fast_lane  # noqa: E402
from quant_os.viz.summary import ALLOCATORS, custom_reverse, custom_shock  # noqa: E402
from tests.integration.dashboard_fixture import MONTHS, build_reports  # noqa: E402

DASH = Path(__file__).resolve().parents[2] / "dashboard"
PAGES = sorted((DASH / "pages").glob("*.py"))
TIMEOUT = 120


@pytest.fixture(scope="module")
def reports(tmp_path_factory: pytest.TempPathFactory) -> Path:
    return build_reports(tmp_path_factory.mktemp("app") / "reports")


@pytest.fixture
def env(reports: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[Path]:
    monkeypatch.setenv("QOS_REPORTS_DIR", str(reports))
    yield reports


def _run(path: Path) -> AppTest:
    at = AppTest.from_file(str(path), default_timeout=TIMEOUT).run()
    assert not at.exception, [e.message for e in at.exception]
    return at


def _plotly_specs(at: AppTest) -> list[dict]:
    return [json.loads(el.proto.spec) for el in at.get("plotly_chart")]


# ---------------------------------------------------------------- T9

def test_t9_pages_exist() -> None:
    assert [p.name for p in PAGES] == ["0_summary.py", "1_universe.py", "2_risk.py", "3_regimes.py",
                                       "4_allocation.py", "5_backtest.py", "6_stress.py"]


@pytest.mark.parametrize("page", PAGES, ids=lambda p: p.stem)
def test_t9_every_page_renders(env: Path, page: Path) -> None:
    at = _run(page)
    assert at.title and not at.error, [e.value for e in at.error]
    assert at.get("plotly_chart") or at.dataframe


def test_t9_app_entry_and_summary_content(env: Path) -> None:
    at = _run(DASH / "app.py")
    assert at.title[0].value.startswith("Quant Allocation OS")
    md = " ".join(m.value for m in at.markdown)
    assert md.count("✅ confirmed") == 8  # all fixture claims confirmed, shown with their status
    assert at.selectbox(key="as_of").value == "2026-12-09"


def test_t9_empty_reports_show_build_order(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("QOS_REPORTS_DIR", str(tmp_path / "empty"))
    at = _run(DASH / "app.py")
    assert at.error and "No artifacts" in at.error[0].value
    assert "scripts/ingest.py prices" in at.code[0].value
    for page in PAGES[1:]:  # E1: each analytical page shows the rebuild commands, no exception
        at = _run(page)
        assert at.error and at.code


def test_t9_dashboard_has_no_numerical_code() -> None:
    for f in [DASH / "app.py", DASH / "_common.py", *PAGES]:  # 9 files (non-temporal)
        tree = ast.parse(f.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                names = [a.name for a in node.names]
            elif isinstance(node, ast.ImportFrom):
                names = [node.module or ""]
            else:
                continue
            assert not any(n.split(".")[0] in ("numpy", "scipy", "cvxpy", "sklearn") for n in names), (f.name, names)
            assert not any(n.startswith("quant_os.data") for n in names), (f.name, names)  # T8: no lake / settings


# ---------------------------------------------------------------- T8

def test_t8_no_network_no_secrets(env: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    real_connect = socket.socket.connect

    def _guarded(self: socket.socket, addr: object) -> None:
        # loopback is allowed: asyncio's self-pipe on Windows connects to 127.0.0.1
        host = addr[0] if isinstance(addr, tuple) else str(addr)
        if host not in ("127.0.0.1", "::1", "localhost"):
            raise AssertionError(f"network access attempted: {addr}")
        return real_connect(self, addr)

    def _blocked(*_a: object, **_k: object) -> None:
        raise AssertionError("network access attempted")

    monkeypatch.setattr(socket.socket, "connect", _guarded)
    monkeypatch.setattr(socket, "create_connection", _blocked)
    for var in ("TIINGO_API_KEY", "FRED_API_KEY"):
        monkeypatch.delenv(var, raising=False)
    from quant_os.data import settings as qs

    def _no_settings(*_a: object, **_k: object) -> None:
        raise AssertionError("Settings (.env) instantiated by the dashboard")

    monkeypatch.setattr(qs.Settings, "__init__", _no_settings)
    for page in [DASH / "app.py", *PAGES]:
        _run(page)


# ---------------------------------------------------------------- T11

def test_t11_sidebar_controls(env: Path) -> None:
    # AppTest drops the sidebar on a rerun under st.navigation, so the choice is seeded in session state
    at = AppTest.from_file(str(DASH / "app.py"), default_timeout=TIMEOUT)
    at.session_state["portfolio"] = "(a) ERC policy"
    at.session_state["cost_bps"] = 20
    at.run()
    assert not at.exception
    assert at.selectbox(key="portfolio").value == "(a) ERC policy" and at.selectbox(key="cost_bps").value == 20


def test_t11_shock_calculator_and_reverse_stress(env: Path) -> None:
    fl = load_fast_lane(ArtifactIndex.scan(env))
    at = _run(PAGES[6])
    at.multiselect(key="sk_assets").set_value(["SPY", "TLT"]).run()
    at.slider(key="sk_SPY").set_value(-0.3).run()
    at.slider(key="sk_TLT").set_value(0.1).run()
    at.radio(key="sk_cov").set_value("Σ_t").run()
    assert not at.exception
    want = custom_shock(fl, fl.portfolios["60/40"], {"SPY": -0.3, "TLT": 0.1}, "Σ_t").pnl
    pnl = next(m for m in at.metric if m.label == "Portfolio P&L")
    assert pnl.value == f"{want:.2%}"
    at.slider(key="rv_loss").set_value(0.2).run()
    at.radio(key="rv_cov").set_value("Σ_calm").run()
    want_d = custom_reverse(fl, fl.portfolios["60/40"], 0.2, "Σ_calm").distance
    assert next(m for m in at.metric if m.label == "Distance (σ)").value == f"{want_d:.2f}"
    at.selectbox(key="es_base").set_value("(a) ERC policy").run()
    assert not at.exception


def test_t11_backtest_subperiod_and_errors(env: Path) -> None:
    at = _run(PAGES[6])
    at.selectbox(key="bs_model").set_value("fhs_none").run()
    at.selectbox(key="bs_alpha").set_value(0.95).run()
    assert not at.exception and at.json
    ds = at.select_slider(key="bs_range").options
    at.select_slider(key="bs_range").set_range(ds[0], ds[3]).run()  # too short → message, no exception
    assert not at.exception and any("too short" in e.value for e in at.error)


def test_t11_custom_replay_controls(env: Path) -> None:
    at = _run(PAGES[5])
    at.radio(key="rp_reb").set_value("buy_and_hold").run()
    assert not at.exception and any(m.label == "sharpe" for m in at.metric)
    short = AppTest.from_file(str(PAGES[5]), default_timeout=TIMEOUT)
    short.session_state["rp_start"] = dt.date(2026, 11, 20)  # window shorter than two months → message (E5)
    short.run()
    assert not short.exception and any("two months" in e.value for e in short.error)


@pytest.mark.parametrize("method", ALLOCATORS)
def test_t11_single_date_allocation_control(env: Path, method: str) -> None:
    at = _run(PAGES[4])
    at.selectbox(key="fl_alloc_m").set_value(method).run()
    at.radio(key="fl_alloc_p").set_value("policy").run()
    assert not at.exception
    w = at.dataframe[-1].value
    assert abs(float(w["weight"].sum()) - 1.0) < 1e-6


def test_t11_pit_view_in_regime_page(env: Path, reports: Path) -> None:
    t = MONTHS[20]
    at = _run(PAGES[3])
    at.select_slider(key="reg_t").set_value(t).run()
    before = _plotly_specs(at)
    p = reports / "regime_history.csv"
    df = pl.read_csv(p, try_parse_dates=True)
    df.with_columns(pl.when(pl.col("date") > t).then(0.123).otherwise(pl.col("filtered")).alias("filtered")).write_csv(p)
    try:
        at2 = _run(PAGES[3])
        at2.select_slider(key="reg_t").set_value(t).run()
        assert _plotly_specs(at2)[:2] == before[:2]  # data after t never reaches a view at t (rule 3)
    finally:
        df.write_csv(p)
