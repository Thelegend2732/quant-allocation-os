"""Versioned reference registries: assets (Spec 01 §4.1) and FRED series (Spec 03 §4)."""

from __future__ import annotations

import datetime as dt
import tomllib
from pathlib import Path
from typing import Final, Literal

import polars as pl
from pydantic import BaseModel, ConfigDict, field_validator, model_validator

_REGISTRY_DIR = Path(__file__).parent

# Spec 01 §4.1 + Rev 3 R12 (Spec 03 §9).
ASSET_CLASSES: Final[frozenset[str]] = frozenset(
    {
        "equity_us",
        "equity_us_small",
        "equity_dm_ex_us",
        "equity_em",
        "real_estate",
        "rates_short",
        "rates_intermediate",
        "rates_long",
        "inflation_linked",
        "credit_ig",
        "credit_hy",
        "credit_em",
        "commodity_gold",
        "commodity_broad",
    }
)
# Spec 06 §5.2 (Q3): broad policy groups over ``asset_class``; each class in exactly one.
ASSET_GROUPS: Final[dict[str, str]] = {
    "equity_us": "equity",
    "equity_us_small": "equity",
    "equity_dm_ex_us": "equity",
    "equity_em": "equity",
    "rates_short": "govt",
    "rates_intermediate": "govt",
    "rates_long": "govt",
    "inflation_linked": "govt",
    "credit_ig": "credit",
    "credit_hy": "credit",
    "credit_em": "credit",
    "real_estate": "real_assets",
    "commodity_gold": "real_assets",
    "commodity_broad": "real_assets",
}
# Spec 07 §5.2 (Q1): reference equilibrium weights, a rounded global multi-asset market
# portfolio proxy (Doeswijk, Lam & Swinkels 2014). A policy constant, not data: no look-ahead.
# Chosen inside the ``policy`` preset (box 25%, SHY 10%, group caps).
REFERENCE_WEIGHTS: Final[dict[str, float]] = {
    "SPY": 0.25, "IWM": 0.05, "EFA": 0.14, "EEM": 0.06,
    "SHY": 0.05, "IEF": 0.10, "TLT": 0.06, "TIP": 0.04,
    "LQD": 0.12, "HYG": 0.03, "EMB": 0.03,
    "VNQ": 0.03, "GLD": 0.02, "DBC": 0.02,
}
MACRO_CATEGORIES: Final[frozenset[str]] = frozenset(
    {"rates", "credit", "volatility", "financial_conditions", "inflation", "labor", "activity"}
)
Frequency = Literal["D", "W", "M", "Q"]


class AssetSpec(BaseModel):
    """One row of the ``assets`` table (Spec 01 §4.1)."""

    model_config = ConfigDict(frozen=True)

    asset_id: str
    name: str
    asset_class: str
    currency: str
    exchange: str
    inception_date: dt.date
    source: str

    @field_validator("asset_id")
    @classmethod
    def _upper(cls, v: str) -> str:
        if v != v.upper() or not v:
            raise ValueError(f"asset_id must be non-empty upper case, got {v!r}")
        return v

    @field_validator("asset_class")
    @classmethod
    def _known_class(cls, v: str) -> str:
        if v not in ASSET_CLASSES:
            raise ValueError(f"unknown asset_class {v!r}; allowed: {sorted(ASSET_CLASSES)}")
        return v


def load_asset_registry(path: Path | None = None) -> pl.DataFrame:
    """Read and validate the asset registry TOML into a DataFrame."""
    with open(path or _REGISTRY_DIR / "assets.toml", "rb") as fh:
        raw = tomllib.load(fh)
    specs = [AssetSpec(**row) for row in raw.get("asset", [])]
    ids = [s.asset_id for s in specs]
    if len(ids) != len(set(ids)):
        raise ValueError("duplicate asset_id in registry")
    return pl.DataFrame([s.model_dump() for s in specs]).cast({"inception_date": pl.Date})


class MacroSeriesSpec(BaseModel):
    """One row of the ``macro_series`` table (Spec 03 §4.1)."""

    model_config = ConfigDict(frozen=True)

    series_id: str
    name: str
    category: str
    frequency: Frequency
    units_raw: str
    scale: float
    revised: bool
    assumed_lag_days: int
    max_plausible_lag_days: int
    max_staleness_sessions: int
    bounds: tuple[float, float]
    history_start: dt.date

    @field_validator("series_id")
    @classmethod
    def _upper(cls, v: str) -> str:
        if v != v.upper() or not v:
            raise ValueError(f"series_id must be non-empty upper case, got {v!r}")
        return v

    @field_validator("category")
    @classmethod
    def _known_category(cls, v: str) -> str:
        if v not in MACRO_CATEGORIES:
            raise ValueError(f"unknown category {v!r}; allowed: {sorted(MACRO_CATEGORIES)}")
        return v

    @model_validator(mode="after")
    def _consistent(self) -> MacroSeriesSpec:
        if self.scale <= 0:
            raise ValueError(f"{self.series_id}: scale must be positive")
        # A backfilled row must start strictly before the first real vintage (Spec 03 §3.3):
        # period_end + assumed_lag <= period_end + max_plausible_lag < first_rt.
        if not 0 <= self.assumed_lag_days <= self.max_plausible_lag_days:
            raise ValueError(f"{self.series_id}: need 0 <= assumed_lag_days <= max_plausible_lag_days")
        if self.max_staleness_sessions < 0:
            raise ValueError(f"{self.series_id}: max_staleness_sessions must be >= 0")
        if not self.bounds[0] < self.bounds[1]:
            raise ValueError(f"{self.series_id}: bounds must be [min, max] with min < max")
        return self


MACRO_REGISTRY_SCHEMA: dict[str, pl.DataType] = {
    "series_id": pl.String(),
    "name": pl.String(),
    "category": pl.String(),
    "frequency": pl.String(),
    "units_raw": pl.String(),
    "scale": pl.Float64(),
    "revised": pl.Boolean(),
    "assumed_lag_days": pl.Int64(),
    "max_plausible_lag_days": pl.Int64(),
    "max_staleness_sessions": pl.Int64(),
    "bound_min": pl.Float64(),
    "bound_max": pl.Float64(),
    "history_start": pl.Date(),
}


def load_fred_registry(path: Path | None = None) -> pl.DataFrame:
    """Read and validate the FRED series registry TOML (Spec 03 §4.1).

    Returns one row per series with ``MACRO_REGISTRY_SCHEMA`` (``bounds`` split
    into ``bound_min`` / ``bound_max``).
    """
    with open(path or _REGISTRY_DIR / "fred_series.toml", "rb") as fh:
        raw = tomllib.load(fh)
    specs = [MacroSeriesSpec(**row) for row in raw.get("series", [])]
    ids = [s.series_id for s in specs]
    if len(ids) != len(set(ids)):
        raise ValueError("duplicate series_id in registry")
    rows = [
        {**s.model_dump(exclude={"bounds"}), "bound_min": s.bounds[0], "bound_max": s.bounds[1]}
        for s in specs
    ]
    return pl.DataFrame(rows, schema=MACRO_REGISTRY_SCHEMA)
