"""Point-in-time read access (Spec 01 §8; Spec 03 §6 for macro)."""

from __future__ import annotations

import datetime as dt
from collections.abc import Sequence

import numpy as np
import polars as pl

from quant_os.core.errors import InsufficientDataError
from quant_os.core.macro_pit import censor_realtime_end, knowledge_date, long_panel, visible_at
from quant_os.core.returns import annual_to_daily_rate, total_return_frame
from quant_os.data import store
from quant_os.data.models import (
    OHLCV_FIELDS,
    MacroMode,
    MacroPanel,
    OHLCVPanel,
    ReturnKind,
    ReturnPanel,
    RiskFreeSeries,
)
from quant_os.data.settings import Settings


def load_returns(
    assets: Sequence[str],
    start: dt.date,
    end: dt.date,
    *,
    kind: ReturnKind,
    as_of: dt.date | None = None,
    source: str = "tiingo",
    settings: Settings | None = None,
) -> ReturnPanel:
    """Daily total returns as a wide ``T x N`` panel on the NYSE calendar.

    Parameters
    ----------
    assets : sequence of str
        Asset ids; column order of the result follows this order.
    start, end : date
        Inclusive window.
    kind : {"log", "simple"}
        Return type (Spec 00 §3). Required: there is no default.
    as_of : date, optional
        Knowledge date. If given, returns are **recomputed** from observations
        dated ``<= as_of`` only, so neither values nor forward-fill decisions can
        depend on later data (CLAUDE.md rule 3). The window is truncated at
        ``as_of``. ``None`` reads the latest materialized ``returns_daily``.

    Returns
    -------
    ReturnPanel
        Rows are every NYSE session in the window; NaN where an asset has no
        return (before listing, first observation, unfilled gaps).

    Raises
    ------
    ValueError
        Empty/duplicate assets, unknown assets, or ``start > end``.
    InsufficientDataError
        No NYSE session in the (possibly truncated) window.
    """
    settings = settings or Settings()
    cols = tuple(a.strip().upper() for a in assets)
    if not cols:
        raise ValueError("assets must not be empty")
    if len(set(cols)) != len(cols):
        raise ValueError(f"duplicate assets in {cols}")
    if start > end:
        raise ValueError(f"start {start} is after end {end}")
    if kind not in ("log", "simple"):
        raise ValueError(f"kind must be 'log' or 'simple', got {kind!r}")
    stop = min(end, as_of) if as_of is not None else end

    con = store.connect(settings.db_path, read_only=True)
    try:
        known = set(store.query(con, "SELECT asset_id FROM assets")["asset_id"])
        unknown = sorted(set(cols) - known)
        if unknown:
            raise ValueError(f"unknown assets: {unknown}")
        sessions = store.sessions_from_db(con)
        if as_of is None:
            frame = store.query(
                con, "SELECT * FROM returns_daily WHERE date BETWEEN ? AND ?", [start, stop]
            )
        else:
            frame = total_return_frame(store.observations_wide(con, source, as_of=as_of), sessions)
    finally:
        con.close()

    window = sessions.filter(sessions.is_between(start, stop)).alias("date").to_frame()
    if window.height == 0:
        raise InsufficientDataError(f"no NYSE session between {start} and {stop}")

    value_col = "log_return" if kind == "log" else "simple_return"
    long = frame.filter(pl.col("asset_id").is_in(list(cols))).select("date", "asset_id", value_col)
    wide = window.join(
        long.pivot(on="asset_id", index="date", values=value_col) if long.height else window,
        on="date",
        how="left",
    )
    wide = wide.with_columns(
        [pl.lit(None, dtype=pl.Float64).alias(c) for c in cols if c not in wide.columns]
    ).sort("date")
    values = wide.select(cols).cast(pl.Float64).to_numpy().astype(np.float64, copy=True)
    dates = wide["date"].to_numpy().astype("datetime64[D]")
    return ReturnPanel(dates=dates, columns=cols, values=values, kind=kind)


def load_ohlcv(
    assets: Sequence[str],
    start: dt.date,
    end: dt.date,
    *,
    as_of: dt.date,
    fields: Sequence[str] = OHLCV_FIELDS,
    source: str = "tiingo",
    settings: Settings | None = None,
) -> OHLCVPanel:
    """Raw daily OHLCV, dividends and split factors, point-in-time (Spec 11 §10.1).

    Only observations dated ``<= as_of`` are read and the window is truncated at
    ``as_of`` (CLAUDE.md rule 3). Values are the vendor's **unadjusted** fields; no
    forward fill. ``dividend`` (cash per share on the ex-date) is 0 and
    ``split_factor`` (new shares per old) is 1 on any session with a close and no
    corporate action, NaN where there is no row.

    Parameters
    ----------
    assets : sequence of str
        Asset ids; column order follows this order.
    start, end : date
        Inclusive window.
    as_of : date
        Knowledge date (required: the loader exists for PIT backtests).
    fields : sequence of str
        Subset of ``OHLCV_FIELDS``.

    Raises
    ------
    ValueError
        Empty/duplicate/unknown assets or fields, ``start > end``.
    InsufficientDataError
        No NYSE session in the window.
    """
    settings = settings or Settings()
    cols = tuple(a.strip().upper() for a in assets)
    flds = tuple(fields)
    if not cols:
        raise ValueError("assets must not be empty")
    if len(set(cols)) != len(cols):
        raise ValueError(f"duplicate assets in {cols}")
    bad = sorted(set(flds) - set(OHLCV_FIELDS))
    if not flds or bad or len(set(flds)) != len(flds):
        raise ValueError(f"fields must be distinct values of {OHLCV_FIELDS}, got {flds}")
    if start > end:
        raise ValueError(f"start {start} is after end {end}")
    stop = min(end, as_of)
    con = store.connect(settings.db_path, read_only=True)
    try:
        known = set(store.query(con, "SELECT asset_id FROM assets")["asset_id"])
        unknown = sorted(set(cols) - known)
        if unknown:
            raise ValueError(f"unknown assets: {unknown}")
        sessions = store.sessions_from_db(con)
        frame = store.query(
            con,
            """
            SELECT date, asset_id, field, max(value) AS value
            FROM market_observations
            WHERE source = ? AND date BETWEEN ? AND ? AND date <= ?
              AND field IN ('open', 'high', 'low', 'close', 'volume', 'dividend', 'split_factor')
              AND asset_id IN (SELECT unnest(?))
            GROUP BY date, asset_id, field
            """,
            [source, start, stop, as_of, list(cols)],
        )
    finally:
        con.close()
    window = sessions.filter(sessions.is_between(start, stop)).alias("date").to_frame()
    if window.height == 0:
        raise InsufficientDataError(f"no NYSE session between {start} and {stop}")
    dates = window["date"].to_numpy().astype("datetime64[D]")
    t_n, n = dates.shape[0], len(cols)
    cube = {f: np.full((t_n, n), np.nan) for f in OHLCV_FIELDS}
    if frame.height:
        d = frame["date"].to_numpy().astype("datetime64[D]")
        pos = np.searchsorted(dates, d)
        on_cal = (pos < t_n) & (dates[np.minimum(pos, t_n - 1)] == d)
        col_ix = {c: j for j, c in enumerate(cols)}
        aj = np.array([col_ix[a] for a in frame["asset_id"].to_list()])
        fv = frame["field"].to_numpy()
        vals = frame["value"].to_numpy().astype(np.float64)
        for f in OHLCV_FIELDS:  # seven fixed fields (non-temporal)
            m = on_cal & (fv == f)
            cube[f][pos[m], aj[m]] = vals[m]
    has_close = ~np.isnan(cube["close"])
    cube["dividend"] = np.where(has_close, np.nan_to_num(cube["dividend"], nan=0.0), np.nan)
    cube["split_factor"] = np.where(has_close, np.nan_to_num(cube["split_factor"], nan=1.0), np.nan)
    values = np.stack([cube[f] for f in flds]).astype(np.float64)
    return OHLCVPanel(dates=dates, columns=cols, fields=flds, values=values, as_of=as_of)


RISK_FREE_SERIES = "DTB3"


def _macro_connection(settings: Settings):  # type: ignore[no-untyped-def]
    con = store.connect(settings.db_path, read_only=True)
    if not store.has_table(con, "macro_series"):
        con.close()
        raise FileNotFoundError(f"no macro data in {settings.db_path}; run ingest_fred first")
    return con


def _macro_registry(con, ids: tuple[str, ...]) -> pl.DataFrame:  # type: ignore[no-untyped-def]
    reg = store.query(con, "SELECT series_id, max_staleness_sessions FROM macro_series")
    unknown = sorted(set(ids) - set(reg["series_id"]))
    if unknown:
        raise ValueError(f"unknown macro series: {unknown}")
    return reg


def load_macro(
    series_ids: Sequence[str],
    start: dt.date,
    end: dt.date,
    *,
    as_of: dt.date,
    mode: MacroMode,
    settings: Settings | None = None,
) -> MacroPanel:
    """Macro series as known at each NYSE session, as a ``T x N`` panel (Spec 03 §6.1).

    Parameters
    ----------
    series_ids : sequence of str
        FRED ids from the registry; column order follows this order.
    start, end : date
        Inclusive window; truncated at ``as_of``.
    as_of : date
        Knowledge cut-off, **mandatory**: only vintage rows with
        ``realtime_start ≤ as_of − 1 day`` are read.
    mode : {"realtime", "vintage"}
        **Mandatory.** ``"realtime"``: each session ``s`` sees the vintage of
        ``κ(s) = s − 1 day``. ``"vintage"``: every session sees the values of the
        vintage of ``κ(as_of)``, each observation still placed at its first
        publication. Both are free of look-ahead.
    settings : Settings, optional

    Returns
    -------
    MacroPanel
        Values in scaled units (decimals for percent series). NaN where the
        series has no observation yet, the latest one was deleted, or it is older
        than ``max_staleness_sessions``.

    Raises
    ------
    ValueError
        Empty/duplicate/unknown series, ``start > end`` or invalid ``mode``.
    InsufficientDataError
        No NYSE session in the (truncated) window.
    FileNotFoundError
        No processed database or no macro tables.
    """
    settings = settings or Settings()
    ids = tuple(s.strip().upper() for s in series_ids)
    if not ids:
        raise ValueError("series_ids must not be empty")
    if len(set(ids)) != len(ids):
        raise ValueError(f"duplicate series in {ids}")
    if start > end:
        raise ValueError(f"start {start} is after end {end}")
    if mode not in ("realtime", "vintage"):
        raise ValueError(f"mode must be 'realtime' or 'vintage', got {mode!r}")
    stop = min(end, as_of)

    con = _macro_connection(settings)
    try:
        reg = _macro_registry(con, ids)
        calendar = store.sessions_from_db(con)
        rows = store.macro_rows(con, list(ids), max_realtime_start=knowledge_date(as_of))
    finally:
        con.close()

    window = calendar.filter(calendar.is_between(start, stop))
    if window.len() == 0:
        raise InsufficientDataError(f"no NYSE session between {start} and {stop}")
    staleness = dict(zip(reg["series_id"], reg["max_staleness_sessions"], strict=True))
    long = long_panel(rows, window, calendar, ids, staleness, mode=mode, as_of=as_of)

    dates = window.to_numpy().astype("datetime64[D]")
    t_idx = np.searchsorted(dates, long["date"].to_numpy().astype("datetime64[D]"))
    n_idx = long["series_id"].replace_strict({s: i for i, s in enumerate(ids)}, return_dtype=pl.Int64).to_numpy()
    shape = (dates.shape[0], len(ids))
    values = np.full(shape, np.nan, dtype=np.float64)
    ref = np.full(shape, np.datetime64("NaT"), dtype="datetime64[D]")
    age = np.full(shape, -1, dtype=np.int64)
    flag = np.zeros(shape, dtype=bool)
    values[t_idx, n_idx] = long["value"].fill_null(np.nan).to_numpy().astype(np.float64)
    ref[t_idx, n_idx] = long["ref_date"].to_numpy().astype("datetime64[D]")
    age[t_idx, n_idx] = long["age_sessions"].to_numpy()
    flag[t_idx, n_idx] = long["is_lag_assumed"].to_numpy()
    return MacroPanel(
        dates=dates, columns=ids, values=values, ref_dates=ref, age_sessions=age,
        is_lag_assumed=flag, mode=mode, as_of=as_of,
    )


def load_macro_vintage(series_id: str, *, as_of: dt.date, settings: Settings | None = None) -> pl.DataFrame:
    """Full history of one series as known at ``κ(as_of) = as_of − 1 day`` (Spec 03 §6.2).

    The vintage-consistent input for transforms such as YoY (Spec 03 §3.4).

    Returns
    -------
    polars.DataFrame
        ``ref_date | value | realtime_start | is_lag_assumed`` at native frequency,
        sorted by ``ref_date``; ``value`` is null where the observation exists in
        that vintage without a value (FRED ``"."``).
    """
    settings = settings or Settings()
    sid = series_id.strip().upper()
    con = _macro_connection(settings)
    try:
        _macro_registry(con, (sid,))
        kappa = knowledge_date(as_of)
        rows = store.macro_rows(con, [sid], max_realtime_start=kappa)
    finally:
        con.close()
    return (
        visible_at(rows, kappa)
        .select("ref_date", "value", "realtime_start", "is_lag_assumed")
        .sort("ref_date")
    )


def load_risk_free(
    start: dt.date, end: dt.date, *, as_of: dt.date, settings: Settings | None = None
) -> RiskFreeSeries:
    """Daily simple risk-free rate from ``DTB3`` (Spec 03 §6.3, Spec 00 §3).

    ``r_f,daily = (1 + y)^(1/252) − 1`` with ``y`` the 3M T-bill rate in decimals,
    as known at each session (``mode="realtime"``). NaN where ``DTB3`` is unknown
    or stale beyond its registry limit.
    """
    panel = load_macro([RISK_FREE_SERIES], start, end, as_of=as_of, mode="realtime", settings=settings)
    return RiskFreeSeries(
        dates=panel.dates.copy(),
        values=annual_to_daily_rate(panel.values[:, 0]),
        is_lag_assumed=panel.is_lag_assumed[:, 0].copy(),
        as_of=as_of,
    )


def load_macro_rows(
    series_ids: Sequence[str], *, as_of: dt.date, settings: Settings | None = None
) -> tuple[pl.DataFrame, dict[str, int], pl.Series]:
    """Censored vintage rows known at ``κ(as_of)`` (Spec 03 Rev 3 R8, Spec 08 §4.2).

    Returns
    -------
    rows : DataFrame (``VINTAGE_SCHEMA``)
        Every real and synthetic row with ``realtime_start ≤ κ(as_of)``; a
        ``realtime_end`` after ``κ(as_of)`` is reported as open (a later closing date
        would reveal a later revision).
    max_staleness : dict
        ``series_id -> max_staleness_sessions`` from the registry.
    calendar : Series[Date]
        NYSE sessions stored in the database.
    """
    settings = settings or Settings()
    ids = tuple(s.strip().upper() for s in series_ids)
    if not ids or len(set(ids)) != len(ids):
        raise ValueError(f"series_ids must be non-empty and unique, got {ids}")
    con = _macro_connection(settings)
    try:
        reg = _macro_registry(con, ids)
        calendar = store.sessions_from_db(con)
        rows = store.macro_rows(con, list(ids), max_realtime_start=knowledge_date(as_of))
    finally:
        con.close()
    staleness = {
        s: int(v) for s, v in zip(reg["series_id"], reg["max_staleness_sessions"], strict=True) if s in ids
    }
    return censor_realtime_end(rows, as_of), staleness, calendar
