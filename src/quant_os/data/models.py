"""Typed containers returned by the data layer (Spec 01 §8)."""

from __future__ import annotations

import datetime as dt
from pathlib import Path
from typing import Any, Literal

import numpy as np
from pydantic import BaseModel, ConfigDict, model_validator

ReturnKind = Literal["log", "simple"]
RunStatus = Literal["success", "partial", "failed"]


class ReturnPanel(BaseModel):
    """Wide ``T x N`` return panel (Spec 00 §6), immutable.

    Attributes
    ----------
    dates : numpy.ndarray[datetime64[D]]  shape (T,)
    columns : tuple[str, ...]             length N, order preserved from the request
    values : numpy.ndarray[float64]       shape (T, N), NaN where missing
    kind : "log" | "simple"               return type (Spec 00 §3)
    """

    model_config = ConfigDict(frozen=True, arbitrary_types_allowed=True)

    dates: np.ndarray
    columns: tuple[str, ...]
    values: np.ndarray
    kind: ReturnKind

    @model_validator(mode="after")
    def _check(self) -> ReturnPanel:
        if self.dates.dtype != np.dtype("datetime64[D]") or self.dates.ndim != 1:
            raise ValueError("dates must be a 1-D datetime64[D] array")
        if self.values.dtype != np.float64:
            raise ValueError("values must be float64 (Spec 00 §5)")
        if self.values.shape != (self.dates.shape[0], len(self.columns)):
            raise ValueError(
                f"values shape {self.values.shape} != ({self.dates.shape[0]}, {len(self.columns)})"
            )
        if np.any(np.diff(self.dates.astype(np.int64)) <= 0):
            raise ValueError("dates must be strictly increasing")
        self.dates.flags.writeable = False
        self.values.flags.writeable = False
        return self


class IngestionReport(BaseModel):
    """Summary of one ingestion run, mirrored in table ``ingestion_log``."""

    model_config = ConfigDict(frozen=True)

    run_id: str
    source: str
    dataset: str
    status: RunStatus
    tickers: tuple[str, ...]
    start: dt.date | None
    end: dt.date
    rows_raw: int
    rows_loaded: int
    issues: dict[str, int]
    raw_path: Path | None
    error: str | None = None
    params: dict[str, Any] = {}
