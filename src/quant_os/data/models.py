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


OHLCV_FIELDS: tuple[str, ...] = ("open", "high", "low", "close", "volume", "dividend", "split_factor")


class OHLCVPanel(BaseModel):
    """Raw (unadjusted) daily market fields on the NYSE calendar (Spec 11 §10.1), immutable.

    Attributes
    ----------
    dates : numpy.ndarray[datetime64[D]]  shape (T,)
    columns : tuple[str, ...]             assets, request order
    fields : tuple[str, ...]              subset of ``OHLCV_FIELDS``, request order
    values : numpy.ndarray[float64]       shape (F, T, N); NaN where the vendor has no row.
                                          ``dividend`` is 0 and ``split_factor`` 1 on sessions with a close.
    as_of : date                          knowledge cut-off (observations dated ``<= as_of``)
    """

    model_config = ConfigDict(frozen=True, arbitrary_types_allowed=True)

    dates: np.ndarray
    columns: tuple[str, ...]
    fields: tuple[str, ...]
    values: np.ndarray
    as_of: dt.date

    @model_validator(mode="after")
    def _check(self) -> OHLCVPanel:
        if self.dates.dtype != np.dtype("datetime64[D]") or self.dates.ndim != 1:
            raise ValueError("dates must be a 1-D datetime64[D] array")
        if self.values.dtype != np.float64:
            raise ValueError("values must be float64 (Spec 00 §5)")
        shape = (len(self.fields), self.dates.shape[0], len(self.columns))
        if self.values.shape != shape:
            raise ValueError(f"values shape {self.values.shape} != {shape}")
        if np.any(np.diff(self.dates.astype(np.int64)) <= 0):
            raise ValueError("dates must be strictly increasing")
        self.dates.flags.writeable = False
        self.values.flags.writeable = False
        return self

    def field(self, name: str) -> np.ndarray:
        """``(T, N)`` view of one field."""
        return self.values[self.fields.index(name)]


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


MacroMode = Literal["realtime", "vintage"]


class MacroPanel(BaseModel):
    """Session-aligned ``T x N`` macro panel (Spec 03 §6.1), immutable.

    Attributes
    ----------
    dates : numpy.ndarray[datetime64[D]]   shape (T,), NYSE sessions
    columns : tuple[str, ...]              length N, series ids in request order
    values : numpy.ndarray[float64]        shape (T, N), scaled units, NaN where unknown/stale
    ref_dates : numpy.ndarray[datetime64[D]] shape (T, N), reference period of each cell, NaT if unknown
    age_sessions : numpy.ndarray[int64]    shape (T, N), sessions since that period became visible, -1 if unknown
    is_lag_assumed : numpy.ndarray[bool]   shape (T, N), observation timing/value backfilled (§3.3)
    mode : "realtime" | "vintage"
    as_of : date                           knowledge cut-off (κ = as_of − 1 day)
    """

    model_config = ConfigDict(frozen=True, arbitrary_types_allowed=True)

    dates: np.ndarray
    columns: tuple[str, ...]
    values: np.ndarray
    ref_dates: np.ndarray
    age_sessions: np.ndarray
    is_lag_assumed: np.ndarray
    mode: MacroMode
    as_of: dt.date

    @model_validator(mode="after")
    def _check(self) -> MacroPanel:
        if self.dates.dtype != np.dtype("datetime64[D]") or self.dates.ndim != 1:
            raise ValueError("dates must be a 1-D datetime64[D] array")
        shape = (self.dates.shape[0], len(self.columns))
        checks = {
            "values": (self.values, np.dtype(np.float64)),
            "ref_dates": (self.ref_dates, np.dtype("datetime64[D]")),
            "age_sessions": (self.age_sessions, np.dtype(np.int64)),
            "is_lag_assumed": (self.is_lag_assumed, np.dtype(bool)),
        }
        for name, (arr, dtype) in checks.items():  # four fixed attributes, not a time loop
            if arr.dtype != dtype:
                raise ValueError(f"{name} must have dtype {dtype}, got {arr.dtype}")
            if arr.shape != shape:
                raise ValueError(f"{name} shape {arr.shape} != {shape}")
        if np.any(np.diff(self.dates.astype(np.int64)) <= 0):
            raise ValueError("dates must be strictly increasing")
        if self.dates.size and self.dates[-1] > np.datetime64(self.as_of, "D"):
            raise ValueError("panel has dates after as_of")
        for arr in (self.dates, self.values, self.ref_dates, self.age_sessions, self.is_lag_assumed):
            arr.flags.writeable = False
        return self


class RiskFreeSeries(BaseModel):
    """Daily simple risk-free rate on NYSE sessions (Spec 03 §6.3, Spec 00 §3), immutable.

    ``values[i] = (1 + DTB3_i)^(1/252) − 1`` with ``DTB3`` in decimals as known at
    session ``dates[i]`` (realtime mode); NaN where unknown or stale.
    """

    model_config = ConfigDict(frozen=True, arbitrary_types_allowed=True)

    dates: np.ndarray
    values: np.ndarray
    is_lag_assumed: np.ndarray
    as_of: dt.date

    @model_validator(mode="after")
    def _check(self) -> RiskFreeSeries:
        n = self.dates.shape[0]
        if self.dates.dtype != np.dtype("datetime64[D]") or self.dates.ndim != 1:
            raise ValueError("dates must be a 1-D datetime64[D] array")
        if self.values.dtype != np.float64 or self.values.shape != (n,):
            raise ValueError("values must be float64 with shape (T,)")
        if self.is_lag_assumed.dtype != np.dtype(bool) or self.is_lag_assumed.shape != (n,):
            raise ValueError("is_lag_assumed must be bool with shape (T,)")
        for arr in (self.dates, self.values, self.is_lag_assumed):
            arr.flags.writeable = False
        return self
