"""Shared fixtures: synthetic Tiingo payloads and a mocked Tiingo HTTP API.

No test touches the network. Payloads are generated with numpy (vectorized)
and follow Tiingo's JSON field names. ``adjClose`` is a total-return series with
dividends reinvested at the ex-date close, which is how Tiingo adjusts (verified on
real data, Spec 01 §13), so the cross-check of Spec 01 §3.1 holds.
"""

from __future__ import annotations

import datetime as dt
import re
from collections.abc import Iterator
from pathlib import Path
import httpx
import numpy as np
import polars as pl
import pytest
import respx

from quant_os.data.calendar import nyse_sessions
from quant_os.data.providers import TiingoProvider
from quant_os.data.settings import Settings

API_KEY = "test-key-DO-NOT-LEAK-123"
TICKERS = ("SPY", "TLT", "GLD", "EFA", "VNQ")
WINDOW = (dt.date(2019, 1, 2), dt.date(2020, 12, 31))


def make_payload(
    sessions: pl.Series,
    seed: int = 0,
    *,
    start_price: float = 100.0,
    vol: float = 0.01,
    div_every: int = 63,
    div_yield: float = 0.005,
    splits: dict[dt.date, float] | None = None,
    perturb_after: dt.date | None = None,
    perturb_seed: int = 999,
) -> pl.DataFrame:
    """Synthetic Tiingo daily rows on ``sessions``.

    ``close`` is a geometric random walk divided by the cumulative split factor;
    cash dividends are paid every ``div_every`` sessions. With
    ``perturb_after``, returns after that date come from a different RNG stream
    (a consistent "vendor revision" of the future).
    """
    dates = sessions.to_numpy().astype("datetime64[D]")
    n = dates.shape[0]
    rng = np.random.default_rng(seed)
    r = rng.normal(2e-4, vol, n)
    r[0] = 0.0
    if perturb_after is not None:
        mask = dates > np.datetime64(perturb_after, "D")
        r[mask] = np.random.default_rng(perturb_seed).normal(2e-4, vol, int(mask.sum()))
    econ = start_price * np.exp(np.cumsum(r))
    split = np.ones(n)
    if splits:
        idx = np.searchsorted(dates, np.array(list(splits), dtype="datetime64[D]"))
        split[idx] = np.array(list(splits.values()), dtype=np.float64)
    close = econ / np.cumprod(split)
    div = np.zeros(n)
    pay = np.arange(div_every, n, div_every)
    div[pay] = div_yield * close[pay - 1]

    growth = np.ones(n)
    growth[1:] = (close[1:] * split[1:] + div[1:]) / close[:-1]
    tr = np.cumprod(growth)
    suffix = tr / tr[-1] * close[-1] / close  # adj ends at the last close
    adj = close * suffix

    spread = np.abs(rng.normal(0, 0.005, n))
    high = close * (1 + spread)
    low = close * (1 - spread)
    open_ = low + rng.uniform(0, 1, n) * (high - low)
    volume = rng.integers(1_000_000, 5_000_000, n).astype(np.float64)
    return pl.DataFrame(
        {
            "date": np.char.add(dates.astype(str), "T00:00:00.000Z"),
            "close": close,
            "high": high,
            "low": low,
            "open": open_,
            "volume": volume,
            "adjClose": adj,
            "adjHigh": high * suffix,
            "adjLow": low * suffix,
            "adjOpen": open_ * suffix,
            "adjVolume": volume / suffix,
            "divCash": div,
            "splitFactor": split,
        }
    )


class FakeTiingo:
    """In-memory Tiingo: ``data[ticker] -> payload frame``; filters by start/end params."""

    def __init__(self) -> None:
        self.data: dict[str, pl.DataFrame] = {}
        self.calls: list[httpx.Request] = []
        self.scripted: list[httpx.Response] = []  # responses served before real data

    def handler(self, request: httpx.Request, ticker: str) -> httpx.Response:
        self.calls.append(request)
        if self.scripted:
            return self.scripted.pop(0)
        if request.headers.get("Authorization") != f"Token {API_KEY}":
            return httpx.Response(401, json={"detail": "Invalid token"})
        rows = self.data.get(ticker.upper())
        if rows is None:
            return httpx.Response(404, json={"detail": "Not found"})
        lo = request.url.params["startDate"]
        hi = request.url.params["endDate"]
        day = pl.col("date").str.slice(0, 10)
        return httpx.Response(200, json=rows.filter(day.is_between(pl.lit(lo), pl.lit(hi))).to_dicts())


@pytest.fixture(scope="session")
def sessions() -> pl.Series:
    return nyse_sessions(*WINDOW)


@pytest.fixture
def fake_tiingo(sessions: pl.Series) -> Iterator[FakeTiingo]:
    fake = FakeTiingo()
    for i, t in enumerate(TICKERS):
        fake.data[t] = make_payload(sessions, seed=i, start_price=50.0 + 25 * i)
    with respx.mock(base_url="https://api.tiingo.com", assert_all_called=False) as router:
        router.get(url__regex=re.compile(r"/tiingo/daily/(?P<ticker>[a-z]+)/prices")).mock(
            side_effect=fake.handler
        )
        yield fake


@pytest.fixture
def sleeps() -> list[float]:
    return []


@pytest.fixture
def provider(sleeps: list[float]) -> TiingoProvider:
    return TiingoProvider(API_KEY, min_interval=0.0, sleep=sleeps.append)


@pytest.fixture
def settings(tmp_path: Path) -> Settings:
    return Settings(_env_file=None, TIINGO_API_KEY=API_KEY, QOS_DATA_DIR=tmp_path)  # type: ignore[call-arg]


# ------------------------------------------------------------ FRED (Spec 03)
from tests.fred_fake import FRED_KEY, FRED_URL, FakeFred  # noqa: E402

from quant_os.data.fred import FredProvider  # noqa: E402


@pytest.fixture
def fake_fred() -> Iterator[FakeFred]:
    fake = FakeFred()
    with respx.mock(assert_all_called=False) as router:
        router.get(url__regex=FRED_URL).mock(side_effect=fake.handler)
        yield fake


@pytest.fixture
def fred_provider(sleeps: list[float]) -> FredProvider:
    return FredProvider(FRED_KEY, min_interval=0.0, sleep=sleeps.append)
