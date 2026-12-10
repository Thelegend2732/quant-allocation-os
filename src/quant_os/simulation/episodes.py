"""Historical stress episode library and peak-to-trough resolution (Spec 09 §4.1). Pure.

Episodes are data-derived: the window is ``(peak, trough]`` of a reference total-return
series inside a search interval, found with a vectorized running-maximum drawdown
(no loop over dates). ``gfc_lehman`` is the only fixed window (Q2).
"""

from __future__ import annotations

import datetime as dt

import numpy as np
import numpy.typing as npt
from pydantic import BaseModel, ConfigDict, model_validator

from quant_os.core.errors import InsufficientDataError

FloatArray = npt.NDArray[np.float64]


class Episode(BaseModel):
    """One stress episode: a search interval on a reference series or fixed dates."""

    model_config = ConfigDict(frozen=True)
    key: str
    reference: str
    search_start: dt.date | None = None
    search_end: dt.date | None = None
    start: dt.date | None = None  # fixed peak (exclusive window start); overrides the search
    end: dt.date | None = None  # fixed trough (inclusive)
    story: str = ""

    @model_validator(mode="after")
    def _check(self) -> Episode:
        fixed = self.start is not None and self.end is not None
        search = self.search_start is not None and self.search_end is not None
        if fixed == search:
            raise ValueError(f"{self.key}: give either (start, end) or (search_start, search_end)")
        lo, hi = (self.start, self.end) if fixed else (self.search_start, self.search_end)
        if lo >= hi:  # type: ignore[operator]
            raise ValueError(f"{self.key}: empty interval")
        return self


class ResolvedEpisode(BaseModel):
    """A resolved window ``(peak, trough]`` on the session calendar."""

    model_config = ConfigDict(frozen=True)
    key: str
    reference: str
    peak: dt.date
    trough: dt.date
    reference_drawdown: float  # ≤ 0, reference series peak → trough
    n_sessions: int  # sessions in (peak, trough]
    story: str = ""


STRESS_EPISODES: tuple[Episode, ...] = (
    Episode(key="gfc", reference="SPY", search_start=dt.date(2007, 6, 1), search_end=dt.date(2009, 12, 31),
            story="Global financial crisis, SPY peak to trough"),
    Episode(key="gfc_lehman", reference="SPY", start=dt.date(2008, 9, 12), end=dt.date(2009, 3, 9),
            story="Pre-Lehman close to the SPY trough"),
    Episode(key="euro_2011", reference="SPY", search_start=dt.date(2011, 4, 1), search_end=dt.date(2011, 12, 31),
            story="Euro sovereign crisis and US downgrade"),
    Episode(key="taper_2013", reference="TLT", search_start=dt.date(2013, 4, 1), search_end=dt.date(2013, 12, 31),
            story="Taper tantrum (rates shock, measured on TLT)"),
    Episode(key="q4_2018", reference="SPY", search_start=dt.date(2018, 9, 1), search_end=dt.date(2018, 12, 31),
            story="Q4 2018 Fed tightening sell-off"),
    Episode(key="covid", reference="SPY", search_start=dt.date(2020, 1, 1), search_end=dt.date(2020, 12, 31),
            story="Covid crash"),
    Episode(key="rates_2022", reference="SPY", search_start=dt.date(2022, 1, 1), search_end=dt.date(2022, 12, 31),
            story="2022 inflation and rates shock (stocks and bonds down)"),
    Episode(key="tariffs_2025", reference="SPY", search_start=dt.date(2025, 1, 1), search_end=dt.date(2025, 6, 30),
            story="2025 tariff shock"),
)


def max_drawdown_window(returns: npt.ArrayLike) -> tuple[int, int, float]:
    """Peak / trough indices and max drawdown of ``Π(1 + r)`` (vectorized).

    ``W_0 = 1`` precedes the first return; indices refer to ``W`` (length ``T + 1``), so the
    window of returns is ``r[peak:trough]`` (i.e. sessions ``peak+1 … trough`` of ``W``).
    Returns ``(peak, trough, drawdown ≤ 0)``; ``(0, 0, 0.0)`` if the series never falls.
    """
    r = np.asarray(returns, dtype=np.float64)
    if r.ndim != 1 or not np.isfinite(r).all():
        raise ValueError("returns must be a finite 1-D array")
    w = np.concatenate([[1.0], np.cumprod(1.0 + r)])
    dd = w / np.maximum.accumulate(w) - 1.0
    trough = int(np.argmin(dd))
    if dd[trough] >= 0.0:
        return 0, 0, 0.0
    peak = int(np.argmax(w[: trough + 1]))
    return peak, trough, float(dd[trough])


def resolve_episode(ep: Episode, sessions: npt.ArrayLike, reference_returns: npt.ArrayLike) -> ResolvedEpisode:
    """Resolve ``ep`` on a session calendar with the reference asset's simple returns (§4.1).

    Raises
    ------
    InsufficientDataError
        The interval has no session or the reference has a NaN inside it.
    """
    s = np.asarray(sessions).astype("datetime64[D]")
    r = np.asarray(reference_returns, dtype=np.float64)
    if ep.start is not None and ep.end is not None:
        m = (s > np.datetime64(ep.start)) & (s <= np.datetime64(ep.end))
        if not m.any() or not np.isfinite(r[m]).all():
            raise InsufficientDataError(f"{ep.key}: reference not available on the fixed window")
        w = np.concatenate([[1.0], np.cumprod(1.0 + r[m])])
        dd = float(np.min(w / np.maximum.accumulate(w) - 1.0))
        return ResolvedEpisode(key=ep.key, reference=ep.reference, peak=ep.start, trough=ep.end,
                               reference_drawdown=dd, n_sessions=int(m.sum()), story=ep.story)
    m = (s >= np.datetime64(ep.search_start)) & (s <= np.datetime64(ep.search_end))
    idx = np.flatnonzero(m)
    if idx.size < 2 or idx[0] == 0 or not np.isfinite(r[idx]).all():
        raise InsufficientDataError(f"{ep.key}: reference not available on the search interval")
    # W_0 sits at the session before the interval so the interval's first session can be the peak.
    peak, trough, dd = max_drawdown_window(r[idx])
    base = idx[0] - 1
    return ResolvedEpisode(key=ep.key, reference=ep.reference, peak=s[base + peak].astype(dt.date),
                           trough=s[base + trough].astype(dt.date), reference_drawdown=dd,
                           n_sessions=int(trough - peak), story=ep.story)
