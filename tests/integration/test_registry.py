"""Asset and FRED registries (Spec 01 §4.1 + Rev 3, Spec 03 §4, §9)."""

from __future__ import annotations

from pathlib import Path

import pytest
from pydantic import ValidationError

from quant_os.data.registry import ASSET_CLASSES, load_asset_registry, load_fred_registry

UNIVERSE = ("SPY", "IWM", "EFA", "EEM", "VNQ", "SHY", "IEF", "TLT", "TIP", "LQD", "HYG", "EMB", "GLD", "DBC")


def test_asset_registry_is_the_approved_14_etf_universe() -> None:
    reg = load_asset_registry()
    assert sorted(reg["asset_id"]) == sorted(UNIVERSE)
    assert set(reg["asset_class"]) <= ASSET_CLASSES
    assert reg["asset_class"].n_unique() == 14  # one ETF per asset class
    assert set(reg["currency"]) == {"USD"} and set(reg["source"]) == {"tiingo"}


def test_unknown_asset_class_is_rejected(tmp_path: Path) -> None:
    bad = tmp_path / "assets.toml"
    bad.write_text(
        '[[asset]]\nasset_id = "XYZ"\nname = "x"\nasset_class = "crypto"\ncurrency = "USD"\n'
        'exchange = "NYSE ARCA"\ninception_date = 2020-01-02\nsource = "tiingo"\n',
        encoding="utf-8",
    )
    with pytest.raises(ValidationError, match="asset_class"):
        load_asset_registry(bad)


def test_fred_registry_matches_spec03() -> None:
    reg = load_fred_registry()
    assert set(reg["series_id"]) == {
        "DTB3", "DGS2", "DGS10", "T10Y2Y", "BAA10Y", "VIXCLS", "NFCI", "CPIAUCSL", "UNRATE", "INDPRO"
    }
    assert "BAMLH0A0HYM2" not in reg["series_id"]  # Q1: replaced by BAA10Y
    pct = set(reg.filter(reg["scale"] == 0.01)["series_id"])
    assert pct == {"DTB3", "DGS2", "DGS10", "T10Y2Y", "BAA10Y", "UNRATE"}
    assert (reg["assumed_lag_days"] <= reg["max_plausible_lag_days"]).all()


def test_fred_registry_rejects_inconsistent_lags(tmp_path: Path) -> None:
    bad = tmp_path / "fred.toml"
    bad.write_text(
        '[[series]]\nseries_id = "X"\nname = "x"\ncategory = "rates"\nfrequency = "M"\nunits_raw = "Percent"\n'
        "scale = 0.01\nrevised = true\nassumed_lag_days = 50\nmax_plausible_lag_days = 40\n"
        "max_staleness_sessions = 5\nbounds = [0.0, 1.0]\nhistory_start = 1990-01-01\n",
        encoding="utf-8",
    )
    with pytest.raises(ValidationError, match="assumed_lag_days"):
        load_fred_registry(bad)
