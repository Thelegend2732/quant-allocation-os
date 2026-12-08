"""In-memory FRED / ALFRED API for tests (no network).

``FakeFred.rows[series_id]`` holds the *true* vintage rows
``(date, value, realtime_start, realtime_end)`` as ISO strings. The fake answers
``series``, ``series/observations`` (``output_type=1``) and ``series/vintagedates``
like FRED does: intervals are **clipped** to the requested real-time window, and
results are paginated with ``limit`` / ``offset``. With ``max_vintages`` set,
a request whose real-time window spans more vintage dates than that is rejected
with HTTP 400, which exercises the windowed download path.
"""

from __future__ import annotations

import datetime as dt
import re
from typing import Any

import httpx
import polars as pl

from quant_os.data.registry import load_fred_registry

FRED_KEY = "fred-test-key-DO-NOT-LEAK-456"
OPEN = "9999-12-31"


class FakeFred:
    def __init__(self) -> None:
        self.rows: dict[str, list[dict[str, str]]] = {}
        self.meta: dict[str, dict[str, Any]] = {
            r["series_id"]: {"id": r["series_id"], "frequency_short": r["frequency"], "units": r["units_raw"]}
            for r in load_fred_registry().to_dicts()
        }
        self.calls: list[httpx.Request] = []
        self.scripted: list[httpx.Response] = []
        self.max_vintages: int | None = None

    # ------------------------------------------------------------ helpers
    def _vintages(self, sid: str, lo: str, hi: str) -> list[str]:
        return sorted({r["realtime_start"] for r in self.rows.get(sid, []) if lo <= r["realtime_start"] <= hi})

    @staticmethod
    def _bad(msg: str) -> httpx.Response:
        return httpx.Response(400, json={"error_code": 400, "error_message": f"Bad Request.  {msg}"})

    def handler(self, request: httpx.Request) -> httpx.Response:
        self.calls.append(request)
        if self.scripted:
            return self.scripted.pop(0)
        p = request.url.params
        if p.get("api_key") != FRED_KEY:
            return self._bad("The value for variable api_key is not registered.")
        path = request.url.path.removeprefix("/fred/")
        sid = p.get("series_id", "")
        if sid not in self.rows and sid not in self.meta:
            return self._bad("The series does not exist.")
        if path == "series":
            return httpx.Response(200, json={"seriess": [self.meta[sid]]})
        lo, hi = p.get("realtime_start", "1776-07-04"), p.get("realtime_end", OPEN)
        limit, offset = int(p.get("limit", "100000")), int(p.get("offset", "0"))
        if path == "series/vintagedates":
            dates = self._vintages(sid, lo, hi)
            return httpx.Response(
                200, json={"count": len(dates), "offset": offset, "limit": limit, "vintage_dates": dates[offset : offset + limit]}
            )
        if path == "series/observations":
            # FRED counts one boundary date on top of the vintages inside the window
            # (observed live 2026-12-08: 2,001 reported for a 2,000-vintage window).
            if self.max_vintages is not None and len(self._vintages(sid, lo, hi)) + 1 > self.max_vintages:
                return self._bad(f"The number of vintage dates exceeds the maximum of {self.max_vintages}.")
            start = p.get("observation_start", "0000-01-01")
            hits = [
                {**r, "realtime_start": max(r["realtime_start"], lo), "realtime_end": min(r["realtime_end"], hi)}
                for r in self.rows.get(sid, [])
                if r["date"] >= start and r["realtime_start"] <= hi and r["realtime_end"] >= lo
            ]
            hits.sort(key=lambda r: (r["date"], r["realtime_start"]))
            return httpx.Response(
                200,
                json={
                    "realtime_start": lo,
                    "realtime_end": hi,
                    "count": len(hits),
                    "offset": offset,
                    "limit": limit,
                    "observations": hits[offset : offset + limit],
                },
            )
        return httpx.Response(404, json={"error_message": "Not Found"})


# ---------------------------------------------------------------- builders
def iso(d: dt.date) -> str:
    return d.isoformat()


def daily_rows(sessions: pl.Series, values: list[float] | None = None, *, lag_days: int = 1) -> list[dict[str, str]]:
    """One unrevised vintage per session, published ``lag_days`` after the reference date."""
    dates = sessions.to_list()
    vals = values if values is not None else [0.01 + 1e-4 * (i % 50) for i in range(len(dates))]
    return [
        {"date": iso(d), "value": f"{v:.4f}", "realtime_start": iso(d + dt.timedelta(days=lag_days)), "realtime_end": OPEN}
        for d, v in zip(dates, vals, strict=True)
    ]


def month_starts(first: dt.date, n: int) -> list[dt.date]:
    return [dt.date(first.year + (first.month - 1 + k) // 12, (first.month - 1 + k) % 12 + 1, 1) for k in range(n)]


def monthly_revised_rows(
    first: dt.date, n: int, *, release_day: int = 12, revision: float = 0.5, base: float = 250.0
) -> list[dict[str, str]]:
    """CPI-like series: month ``m`` is first released on day ``release_day`` of month
    ``m+1`` with value ``base + k``, then revised by ``+revision`` at the next release
    (day ``release_day`` of month ``m+2``), never again."""
    out: list[dict[str, str]] = []
    months = month_starts(first, n + 2)
    for k in range(n):
        ref, rel1, rel2 = months[k], months[k + 1].replace(day=release_day), months[k + 2].replace(day=release_day)
        v = base + k
        out.append({"date": iso(ref), "value": f"{v:.3f}", "realtime_start": iso(rel1), "realtime_end": iso(rel2 - dt.timedelta(days=1))})
        out.append({"date": iso(ref), "value": f"{v + revision:.3f}", "realtime_start": iso(rel2), "realtime_end": OPEN})
    return out


FRED_URL = re.compile(r"https://api\.stlouisfed\.org/fred/.*")
