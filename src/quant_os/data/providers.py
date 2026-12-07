"""Price providers (Spec 01 §3, §5.4).

A provider returns the vendor response *normalized only in names and types*
(the raw layer) and knows how to map it to the canonical field set.
"""

from __future__ import annotations

import datetime as dt
import re
import time
from collections.abc import Callable
from typing import Any, Protocol, runtime_checkable

import httpx
import polars as pl

from quant_os.core.errors import ConfigurationError, ProviderError

CANONICAL_FIELDS: tuple[str, ...] = (
    "open",
    "high",
    "low",
    "close",
    "volume",
    "dividend",
    "split_factor",
    "vendor_adj_close",
)

CANONICAL_SCHEMA: dict[str, pl.DataType] = {
    "date": pl.Date(),
    "asset_id": pl.String(),
    **{f: pl.Float64() for f in CANONICAL_FIELDS},
}


@runtime_checkable
class PriceProvider(Protocol):
    """Interface every price source implements."""

    source: str

    def fetch(self, ticker: str, start: dt.date, end: dt.date) -> pl.DataFrame:
        """Raw, name/type-normalized vendor rows for one ticker in ``[start, end]``."""
        ...

    def to_canonical(self, raw: pl.DataFrame) -> pl.DataFrame:
        """Map raw rows to ``CANONICAL_SCHEMA``."""
        ...

    def describe_request(self, ticker: str, start: dt.date, end: dt.date) -> dict[str, Any]:
        """Request metadata for the run manifest. Must never contain secrets."""
        ...


def _snake(name: str) -> str:
    return re.sub(r"(?<!^)(?=[A-Z])", "_", name).lower()


class TiingoProvider:
    """Tiingo end-of-day prices (https://www.tiingo.com/documentation/end-of-day).

    The API key travels only in the ``Authorization`` header, never in URLs,
    so it cannot leak into manifests or logs.
    """

    source = "tiingo"
    base_url = "https://api.tiingo.com"
    _required = (
        "date",
        "open",
        "high",
        "low",
        "close",
        "volume",
        "adjClose",
        "divCash",
        "splitFactor",
    )
    raw_schema: dict[str, pl.DataType] = {
        "ticker": pl.String(),
        "date": pl.Date(),
        "open": pl.Float64(),
        "high": pl.Float64(),
        "low": pl.Float64(),
        "close": pl.Float64(),
        "volume": pl.Float64(),
        "adj_open": pl.Float64(),
        "adj_high": pl.Float64(),
        "adj_low": pl.Float64(),
        "adj_close": pl.Float64(),
        "adj_volume": pl.Float64(),
        "div_cash": pl.Float64(),
        "split_factor": pl.Float64(),
    }

    def __init__(
        self,
        api_key: str,
        *,
        timeout: float = 30.0,
        retries: int = 3,
        backoff: tuple[float, ...] = (1.0, 2.0, 4.0),
        min_interval: float = 0.5,
        sleep: Callable[[float], None] = time.sleep,
        client: httpx.Client | None = None,
    ) -> None:
        if not api_key:
            raise ConfigurationError("Tiingo API key is empty; set TIINGO_API_KEY in .env")
        self._headers = {"Authorization": f"Token {api_key}", "Content-Type": "application/json"}
        self._client = client or httpx.Client(timeout=timeout)
        self._retries = retries
        self._backoff = backoff
        self._min_interval = min_interval
        self._sleep = sleep
        self._last_request = -float("inf")

    def _url(self, ticker: str) -> str:
        return f"{self.base_url}/tiingo/daily/{ticker.lower()}/prices"

    @staticmethod
    def _params(start: dt.date, end: dt.date) -> dict[str, str]:
        return {
            "startDate": start.isoformat(),
            "endDate": end.isoformat(),
            "format": "json",
            "resampleFreq": "daily",
        }

    def describe_request(self, ticker: str, start: dt.date, end: dt.date) -> dict[str, Any]:
        return {"url": self._url(ticker), "params": self._params(start, end)}

    def _get(self, ticker: str, start: dt.date, end: dt.date) -> httpx.Response:
        # Loop over retry attempts (bounded, non-temporal): allowed by CLAUDE.md rule 2.
        last_error = ""
        for attempt in range(self._retries + 1):
            wait = self._min_interval - (time.monotonic() - self._last_request)
            if wait > 0:
                self._sleep(wait)
            self._last_request = time.monotonic()
            try:
                resp = self._client.get(
                    self._url(ticker), params=self._params(start, end), headers=self._headers
                )
            except httpx.TransportError as exc:
                last_error = f"transport error: {type(exc).__name__}"
            else:
                if resp.status_code == 200:
                    return resp
                if resp.status_code != 429 and resp.status_code < 500:
                    raise ProviderError(
                        f"Tiingo HTTP {resp.status_code} for {ticker}: {resp.text[:200]}"
                    )
                last_error = f"HTTP {resp.status_code}"
            if attempt < self._retries:
                self._sleep(self._backoff[min(attempt, len(self._backoff) - 1)])
        raise ProviderError(
            f"Tiingo request for {ticker} failed after {self._retries + 1} attempts ({last_error})"
        )

    def fetch(self, ticker: str, start: dt.date, end: dt.date) -> pl.DataFrame:
        payload = self._get(ticker, start, end).json()
        if not isinstance(payload, list):
            raise ProviderError(f"Tiingo returned a non-list payload for {ticker}: {payload!r:.200}")
        if not payload:
            return pl.DataFrame(schema=self.raw_schema)
        missing = [k for k in self._required if k not in payload[0]]
        if missing:
            raise ProviderError(f"Tiingo payload for {ticker} lacks fields {missing}")
        df = pl.DataFrame(payload, infer_schema_length=None)
        df = df.rename({c: _snake(c) for c in df.columns})
        df = df.with_columns(
            pl.lit(ticker.upper()).alias("ticker"),
            pl.col("date").cast(pl.String).str.slice(0, 10).str.to_date("%Y-%m-%d"),
        )
        for col in self.raw_schema:
            if col not in df.columns:
                df = df.with_columns(pl.lit(None).alias(col))
        return df.select(list(self.raw_schema)).cast(self.raw_schema)  # type: ignore[arg-type]

    def to_canonical(self, raw: pl.DataFrame) -> pl.DataFrame:
        return raw.select(
            "date",
            pl.col("ticker").alias("asset_id"),
            "open",
            "high",
            "low",
            "close",
            "volume",
            pl.col("div_cash").alias("dividend"),
            "split_factor",
            pl.col("adj_close").alias("vendor_adj_close"),
        ).cast(CANONICAL_SCHEMA)  # type: ignore[arg-type]
