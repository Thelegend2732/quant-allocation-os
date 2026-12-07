"""Point-in-time read access (Spec 01 §8)."""

from __future__ import annotations

import datetime as dt
from collections.abc import Sequence

import numpy as np
import polars as pl

from quant_os.core.errors import InsufficientDataError
from quant_os.core.returns import total_return_frame
from quant_os.data import store
from quant_os.data.models import ReturnKind, ReturnPanel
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
