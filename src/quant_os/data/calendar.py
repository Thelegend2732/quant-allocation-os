"""NYSE master calendar (Spec 00 §4.1, Spec 01 §4.4)."""

from __future__ import annotations

import datetime as dt
from functools import lru_cache

import numpy as np
import polars as pl

CALENDAR_START = dt.date(1990, 1, 2)


@lru_cache(maxsize=8)
def _sessions(start: dt.date, end: dt.date) -> pl.Series:
    import exchange_calendars as xcals  # pandas lives behind this boundary only

    cal = xcals.get_calendar("XNYS", start=start.isoformat(), end=end.isoformat())
    days = cal.sessions.to_numpy().astype("datetime64[D]")
    return pl.Series("date", days, dtype=pl.Date)


def nyse_sessions(start: dt.date = CALENDAR_START, end: dt.date | None = None) -> pl.Series:
    """NYSE trading sessions in ``[start, end]`` as a sorted ``Date`` series.

    ``end`` defaults to today (the last session that can have completed).
    """
    end = end or dt.date.today()
    if start > end:
        raise ValueError(f"start {start} is after end {end}")
    return _sessions(start, end).clone()


def shift_sessions(sessions: pl.Series, anchor: dt.date, n: int) -> dt.date:
    """Session ``n`` sessions before ``anchor`` (``n >= 0``), clipped to the first session."""
    arr = sessions.to_numpy()
    idx = int(np.searchsorted(arr, np.datetime64(anchor, "D"), side="right")) - 1
    return sessions[max(idx - n, 0)]
