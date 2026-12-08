"""Point-in-time HRP entry points (Spec 02 §5.1). I/O happens here, not in the math."""

from __future__ import annotations

import datetime as dt
from collections.abc import Sequence
from typing import Any, Literal

import numpy as np
import polars as pl
from pydantic import BaseModel, ConfigDict, model_validator

from quant_os.core.constants import DEFAULT_COV_WINDOW
from quant_os.data import store
from quant_os.data.calendar import nyse_sessions, shift_sessions
from quant_os.data.loaders import load_returns
from quant_os.data.settings import Settings
from quant_os.optimizers.hrp import HRPResult, hrp_weights
from quant_os.risk.covariance import cov_to_corr, estimation_window
from quant_os.risk.estimators import estimate_covariance
from quant_os.risk.specs import CovarianceSpec


class HRPHistory(BaseModel):
    """HRP decisions on a set of rebalance dates (Spec 02 §5.2).

    ``weights[k]`` is the decision taken at the close of ``dates[k]``; per Spec 00
    §4.4 it would be executed at the close of the next session.
    """

    model_config = ConfigDict(frozen=True, arbitrary_types_allowed=True)

    dates: np.ndarray
    assets: tuple[str, ...]
    weights: np.ndarray
    results: tuple[HRPResult, ...]

    @model_validator(mode="after")
    def _check(self) -> HRPHistory:
        if self.weights.shape != (self.dates.shape[0], len(self.assets)):
            raise ValueError("weights must have shape (len(dates), len(assets))")
        self.dates.flags.writeable = False
        self.weights.flags.writeable = False
        return self

    def to_frame(self) -> pl.DataFrame:
        """Wide frame ``date | asset...`` of decision weights."""
        data: dict[str, Any] = {"date": self.dates.astype("datetime64[D]")}
        data.update({a: self.weights[:, j] for j, a in enumerate(self.assets)})
        return pl.DataFrame(data).with_columns(pl.col("date").cast(pl.Date))


def month_end_sessions(start: dt.date, end: dt.date) -> list[dt.date]:
    """Last NYSE session of each calendar month, restricted to ``[start, end]``.

    The calendar is extended past ``end`` so that a partial month is never mistaken
    for a complete one: ``end`` counts only if it truly is the month's last session.
    """
    cal = nyse_sessions(start, end + dt.timedelta(days=40)).alias("date").to_frame()
    last = (
        cal.group_by(pl.col("date").dt.truncate("1mo"))
        .agg(pl.col("date").max().alias("last"))
        .filter(pl.col("last").is_between(start, end))
        .sort("last")
    )
    return last["last"].to_list()


def _allocation(
    assets: Sequence[str],
    as_of: dt.date,
    sessions: pl.Series,
    window: int,
    settings: Settings,
    hrp_kwargs: dict[str, Any],
    estimator: CovarianceSpec | None = None,
    cluster_estimator: CovarianceSpec | None = None,
) -> HRPResult:
    start = shift_sessions(sessions, as_of, window - 1)
    panel = load_returns(assets, start, as_of, kind="simple", as_of=as_of, settings=settings)
    win = estimation_window(panel, as_of, window)
    policy = hrp_kwargs.get("on_degenerate", "raise")
    cov = estimate_covariance(win, estimator, on_degenerate=policy)
    clustering_corr = None
    if cluster_estimator is not None:
        tree_cov = estimate_covariance(win, cluster_estimator, on_degenerate=policy)
        if tree_cov.assets != cov.assets:  # same window and policy: cannot differ
            raise ValueError("cluster_estimator produced a different asset set")
        clustering_corr = cov_to_corr(tree_cov.matrix)[0]
    res = hrp_weights(cov, as_of=as_of, clustering_corr=clustering_corr, **hrp_kwargs)
    params = dict(res.params)
    params["cluster_estimator"] = None if cluster_estimator is None else cluster_estimator.label()
    return res.model_copy(update={"params": params})


def _db_sessions(settings: Settings) -> pl.Series:
    con = store.connect(settings.db_path, read_only=True)
    try:
        return store.sessions_from_db(con)
    finally:
        con.close()


def hrp_allocation(
    assets: Sequence[str],
    as_of: dt.date,
    *,
    window: int = DEFAULT_COV_WINDOW,
    settings: Settings | None = None,
    estimator: CovarianceSpec | None = None,
    cluster_estimator: CovarianceSpec | None = None,
    **hrp_kwargs: Any,
) -> HRPResult:
    """HRP weights at the close of ``as_of`` using only data known then.

    Loads simple returns with ``load_returns(..., as_of=as_of)`` (Spec 01 R4), takes
    the last ``window`` sessions, estimates the covariance with ``estimator``
    (default: sample, Spec 04 Q10) and runs HRP. With ``cluster_estimator`` the HRP
    tree is built on that estimator's correlation (Spec 02 Rev 2 R2–R3).
    ``hrp_kwargs`` are forwarded to ``hrp_weights``.
    """
    settings = settings or Settings()
    return _allocation(assets, as_of, _db_sessions(settings), window, settings, hrp_kwargs,
                       estimator, cluster_estimator)


def hrp_history(
    assets: Sequence[str],
    start: dt.date,
    end: dt.date,
    *,
    rebalance: Literal["M"] = "M",
    window: int = DEFAULT_COV_WINDOW,
    settings: Settings | None = None,
    estimator: CovarianceSpec | None = None,
    cluster_estimator: CovarianceSpec | None = None,
    **hrp_kwargs: Any,
) -> HRPHistory:
    """HRP decisions at every month-end session in ``[start, end]`` (Spec 02 §5.1, Q8).

    Each date ``t_k`` reloads data with ``as_of=t_k``: no information after ``t_k``
    (not even forward-fill decisions) reaches the decision at ``t_k``.

    Raises
    ------
    InsufficientDataError
        A rebalance date lacks a full estimation window (no partial history).
    ValueError
        No rebalance date in the range or unsupported ``rebalance``.
    """
    if rebalance != "M":
        raise ValueError(f"only monthly rebalance ('M') is supported, got {rebalance!r}")
    settings = settings or Settings()
    sessions = _db_sessions(settings)
    dates = month_end_sessions(start, end)
    if not dates:
        raise ValueError(f"no month-end session between {start} and {end}")
    # Loop over rebalance dates (~12/year), a small discrete set (ARCHITECTURE.md);
    # each iteration is fully vectorized inside.
    results = tuple(
        _allocation(assets, t, sessions, window, settings, hrp_kwargs, estimator, cluster_estimator)
        for t in dates
    )
    return HRPHistory(
        dates=np.array(dates, dtype="datetime64[D]"),
        assets=results[0].assets,
        weights=np.vstack([r.weights for r in results]),
        results=results,
    )
