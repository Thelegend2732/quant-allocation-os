"""FRED / ALFRED client (Spec 03 §5.1, §5.2).

Every vintage row of a series is requested with ``output_type=1`` over the whole
real-time axis, so each row carries its ``[realtime_start, realtime_end]``
interval. Rows are returned **as received** (strings, FRED's ``"."`` kept);
parsing and scaling happen in :mod:`quant_os.data.macro`.

FRED takes the API key as a query parameter, so this module is the only place
that ever sees it: request descriptions for manifests drop ``api_key`` and every
error message is scrubbed of the key (Spec 03 §5.2, G8).
"""

from __future__ import annotations

import datetime as dt
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any, Final, Protocol, runtime_checkable

import httpx
import polars as pl

from quant_os.core.errors import ConfigurationError, ProviderError

REALTIME_MIN: Final[str] = "1776-07-04"  # FRED's earliest real-time date
REALTIME_MAX: Final[str] = "9999-12-31"  # FRED's open-ended real-time date

RAW_SCHEMA: dict[str, pl.DataType] = {
    "series_id": pl.String(),
    "date": pl.String(),
    "value": pl.String(),
    "realtime_start": pl.String(),
    "realtime_end": pl.String(),
}


class FredBadRequest(ProviderError):
    """FRED answered HTTP 400 (bad parameters, too many vintage dates, unknown series)."""


@dataclass(frozen=True)
class VintageFetch:
    """Raw vintage rows of one series plus the (key-free) requests that produced them."""

    raw: pl.DataFrame
    requests: list[dict[str, Any]] = field(default_factory=list)
    windowed: bool = False


@runtime_checkable
class MacroProvider(Protocol):
    """Interface every macro source implements (mirrors ``PriceProvider``)."""

    source: str

    def fetch_metadata(self, series_id: str) -> dict[str, Any]:
        """Series metadata with at least ``frequency_short`` and ``units``."""
        ...

    def fetch_vintages(self, series_id: str, observation_start: dt.date) -> VintageFetch:
        """Every vintage row of ``series_id`` from ``observation_start`` on, as received."""
        ...


class FredProvider:
    """FRED / ALFRED REST API (https://fred.stlouisfed.org/docs/api/fred/).

    Parameters
    ----------
    api_key : str
        FRED API key (from ``FRED_API_KEY``). Never logged, never in manifests.
    min_interval : float
        Client-side throttle between requests, seconds (Spec 03 §5.1: <= 1 req/s).
    page_limit : int
        ``limit`` for ``series/observations`` (FRED maximum: 100,000).
    vintage_page_limit : int
        ``limit`` for ``series/vintagedates`` (FRED maximum: 10,000).
    max_vintages_per_request : int
        Window size, in vintage dates, used only if FRED rejects the single
        full-history request for having too many vintage dates. FRED's cap is
        2,000, but on the first live run (2026-12-08) it counted 2,001 dates in a
        window holding exactly 2,000 vintages (one boundary date is counted on top),
        so the default keeps a wide margin.
    """

    source = "fred"
    base_url = "https://api.stlouisfed.org/fred"

    def __init__(
        self,
        api_key: str,
        *,
        timeout: float = 30.0,
        retries: int = 3,
        backoff: tuple[float, ...] = (1.0, 2.0, 4.0),
        min_interval: float = 1.0,
        sleep: Callable[[float], None] = time.sleep,
        client: httpx.Client | None = None,
        page_limit: int = 100_000,
        vintage_page_limit: int = 10_000,
        max_vintages_per_request: int = 1_000,
    ) -> None:
        if not api_key:
            raise ConfigurationError("FRED API key is empty; set FRED_API_KEY in .env")
        if page_limit < 1 or vintage_page_limit < 1 or max_vintages_per_request < 1:
            raise ValueError("page limits and window size must be positive")
        self._key = api_key
        self._client = client or httpx.Client(timeout=timeout)
        self._retries = retries
        self._backoff = backoff
        self._min_interval = min_interval
        self._sleep = sleep
        self._last_request = -float("inf")
        self.page_limit = page_limit
        self.vintage_page_limit = vintage_page_limit
        self.max_vintages_per_request = max_vintages_per_request

    # ------------------------------------------------------------------ HTTP
    def _scrub(self, text: str) -> str:
        return text.replace(self._key, "***")

    def _get(self, path: str, params: dict[str, str]) -> dict[str, Any]:
        url = f"{self.base_url}/{path}"
        full = {**params, "api_key": self._key, "file_type": "json"}
        # Loop over retry attempts (bounded, non-temporal): allowed by CLAUDE.md rule 2.
        last_error = ""
        for attempt in range(self._retries + 1):
            wait = self._min_interval - (time.monotonic() - self._last_request)
            if wait > 0:
                self._sleep(wait)
            self._last_request = time.monotonic()
            try:
                resp = self._client.get(url, params=full)
            except httpx.TransportError as exc:  # message may embed the URL: never echo it
                last_error = f"transport error: {type(exc).__name__}"
            else:
                if resp.status_code == 200:
                    try:
                        payload = resp.json()
                    except ValueError as exc:
                        raise ProviderError(f"FRED {path}: response is not JSON") from exc
                    if not isinstance(payload, dict):
                        raise ProviderError(f"FRED {path}: unexpected payload type {type(payload).__name__}")
                    return payload
                if resp.status_code == 400:
                    raise FredBadRequest(self._scrub(f"FRED HTTP 400 on {path}: {_error_message(resp)}"))
                if resp.status_code != 429 and resp.status_code < 500:
                    raise ProviderError(
                        self._scrub(f"FRED HTTP {resp.status_code} on {path}: {_error_message(resp)}")
                    )
                last_error = f"HTTP {resp.status_code}"
            if attempt < self._retries:
                self._sleep(self._backoff[min(attempt, len(self._backoff) - 1)])
        raise ProviderError(f"FRED request {path} failed after {self._retries + 1} attempts ({last_error})")

    @staticmethod
    def describe(path: str, params: dict[str, str]) -> dict[str, Any]:
        """Manifest entry for a request: URL and params **without** ``api_key``."""
        return {"url": f"{FredProvider.base_url}/{path}", "params": {k: v for k, v in params.items() if k != "api_key"}}

    # ------------------------------------------------------------- endpoints
    def fetch_metadata(self, series_id: str) -> dict[str, Any]:
        payload = self._get("series", {"series_id": series_id})
        seriess = payload.get("seriess")
        if not isinstance(seriess, list) or len(seriess) != 1:
            raise ProviderError(f"FRED series metadata for {series_id} is malformed")
        return dict(seriess[0])

    def _observations(
        self, series_id: str, observation_start: dt.date, rt_start: str, rt_end: str, requests: list[dict[str, Any]]
    ) -> list[dict[str, Any]]:
        rows: list[dict[str, Any]] = []
        offset = 0
        # Loop over result pages (bounded by count / page_limit), not over observations.
        while True:
            params = {
                "series_id": series_id,
                "observation_start": observation_start.isoformat(),
                "realtime_start": rt_start,
                "realtime_end": rt_end,
                "output_type": "1",
                "sort_order": "asc",
                "limit": str(self.page_limit),
                "offset": str(offset),
            }
            requests.append(self.describe("series/observations", params))
            payload = self._get("series/observations", params)
            page = payload.get("observations")
            if not isinstance(page, list):
                raise ProviderError(f"FRED observations for {series_id} lack an 'observations' list")
            rows.extend(page)
            offset += len(page)
            total = int(payload.get("count", offset))
            if not page or offset >= total:
                return rows

    def vintage_dates(self, series_id: str, requests: list[dict[str, Any]]) -> list[str]:
        """Every vintage date of ``series_id`` (ISO strings, ascending)."""
        dates: list[str] = []
        offset = 0
        while True:  # pages of vintage dates (bounded), not a time-series loop
            params = {
                "series_id": series_id,
                "realtime_start": REALTIME_MIN,
                "realtime_end": REALTIME_MAX,
                "sort_order": "asc",
                "limit": str(self.vintage_page_limit),
                "offset": str(offset),
            }
            requests.append(self.describe("series/vintagedates", params))
            payload = self._get("series/vintagedates", params)
            page = payload.get("vintage_dates")
            if not isinstance(page, list):
                raise ProviderError(f"FRED vintage dates for {series_id} are malformed")
            dates.extend(str(d) for d in page)
            offset += len(page)
            if not page or offset >= int(payload.get("count", offset)):
                return dates

    def realtime_windows(self, vintages: list[str]) -> list[tuple[str, str]]:
        """Split the real-time axis into windows of ``max_vintages_per_request`` vintages.

        Windows are contiguous and cover ``[REALTIME_MIN, REALTIME_MAX]`` exactly:
        ``[v_0, v_k − 1d], [v_k, v_2k − 1d], …, [v_m, REALTIME_MAX]`` with the
        first start widened to ``REALTIME_MIN``.
        """
        if not vintages:
            return [(REALTIME_MIN, REALTIME_MAX)]
        starts = vintages[:: self.max_vintages_per_request]
        ends = [
            (dt.date.fromisoformat(s) - dt.timedelta(days=1)).isoformat() for s in starts[1:]
        ] + [REALTIME_MAX]
        return list(zip([REALTIME_MIN, *starts[1:]], ends, strict=True))

    def fetch_vintages(self, series_id: str, observation_start: dt.date) -> VintageFetch:
        requests: list[dict[str, Any]] = []
        windowed = False
        try:
            rows = self._observations(series_id, observation_start, REALTIME_MIN, REALTIME_MAX, requests)
        except FredBadRequest as exc:
            if "vintage" not in str(exc).lower():
                raise
            # FRED caps the number of vintage dates per request: fetch window by window.
            # Clipped intervals are re-joined by ``core.macro_pit.coalesce_intervals``.
            windowed = True
            rows = []
            # Loop over a bounded set of real-time windows (non-temporal batching).
            for lo, hi in self.realtime_windows(self.vintage_dates(series_id, requests)):
                rows.extend(self._observations(series_id, observation_start, lo, hi, requests))
        frame = (
            pl.DataFrame(rows, schema={k: pl.String() for k in RAW_SCHEMA if k != "series_id"})
            if rows
            else pl.DataFrame(schema={k: v for k, v in RAW_SCHEMA.items() if k != "series_id"})
        )
        frame = frame.with_columns(pl.lit(series_id).alias("series_id")).select(list(RAW_SCHEMA))
        return VintageFetch(raw=frame.cast(RAW_SCHEMA), requests=requests, windowed=windowed)  # type: ignore[arg-type]


def _error_message(resp: httpx.Response) -> str:
    try:
        body = resp.json()
    except ValueError:
        return resp.text[:200]
    if isinstance(body, dict) and "error_message" in body:
        return str(body["error_message"])[:200]
    return resp.text[:200]
