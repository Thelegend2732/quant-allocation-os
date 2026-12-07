"""Versioned reference registries (assets; FRED series in Phase 1)."""

from __future__ import annotations

import datetime as dt
import tomllib
from pathlib import Path

import polars as pl
from pydantic import BaseModel, ConfigDict, field_validator

_REGISTRY_DIR = Path(__file__).parent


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


def load_asset_registry(path: Path | None = None) -> pl.DataFrame:
    """Read and validate the asset registry TOML into a DataFrame."""
    with open(path or _REGISTRY_DIR / "assets.toml", "rb") as fh:
        raw = tomllib.load(fh)
    specs = [AssetSpec(**row) for row in raw.get("asset", [])]
    ids = [s.asset_id for s in specs]
    if len(ids) != len(set(ids)):
        raise ValueError("duplicate asset_id in registry")
    return pl.DataFrame([s.model_dump() for s in specs]).cast({"inception_date": pl.Date})
