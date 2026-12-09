"""Walk-forward selection meta-strategy (Spec 11 §7). Pure.

At each decision ``t_k`` choose the trial with the best trailing net Sharpe over the ``L`` sessions
ending at the close of ``t_k`` (returns known at ``t_k``) and hold that trial's own PIT weights
``w_k^{(n*)}``. The first decision is ``t_36``: the first ``t_k`` with ``L`` sessions of history (B3).
Vectorized with cumulative sums (no loop over dates).
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import numpy.typing as npt
from pydantic import BaseModel, ConfigDict

from quant_os.backtest.replay import WeightSchedule
from quant_os.core.constants import WFS_LOOKBACK
from quant_os.core.errors import DataIntegrityError, InsufficientDataError


class WalkForwardSelection(BaseModel):
    """Output of ``walk_forward_selection``.

    ``schedule`` starts at the first decision with a full lookback; ``chosen (K',)`` is the trial index
    selected at each of its decisions; ``trailing_sr (K' × M)`` the daily Sharpes used for the choice.
    """

    model_config = ConfigDict(frozen=True, arbitrary_types_allowed=True)

    schedule: WeightSchedule
    chosen: np.ndarray
    trailing_sr: np.ndarray
    labels: tuple[str, ...]
    lookback: int


def walk_forward_selection(labels: Sequence[str], schedules: Sequence[WeightSchedule], returns: npt.ArrayLike,
                           return_dates: npt.ArrayLike, *, lookback: int = WFS_LOOKBACK,
                           label: str = "WFS 36m") -> WalkForwardSelection:
    """Compose the walk-forward selection schedule.

    Parameters
    ----------
    labels, schedules : M trials with **identical** decision dates and assets.
    returns : (T × M)
        Realized daily (net, excess) returns of the trials on ``return_dates``; finite.
    return_dates : (T,) datetime64[D], strictly increasing.
    lookback : int
        Trailing window ``L`` in sessions.

    Formulas
    --------
    ``n*(t_k) = argmax_n mean_L(x_n)/std_L(x_n)`` over the ``L`` returns dated ``≤ t_k`` (first index on ties).

    Raises
    ------
    ValueError
        Mismatched inputs. ``DataIntegrityError``: non-finite returns. ``InsufficientDataError``:
        no decision with a full lookback.
    """
    if len(labels) != len(schedules) or not schedules:
        raise ValueError("one schedule per label is required")
    ref = schedules[0]
    for s in schedules[1:]:  # M trials (non-temporal)
        if s.assets != ref.assets or not np.array_equal(s.dates, ref.dates):
            raise ValueError(f"{s.label}: trials must share decision dates and assets")
    x = np.asarray(returns, dtype=np.float64)
    d = np.asarray(return_dates).astype("datetime64[D]")
    if x.shape != (d.shape[0], len(schedules)):
        raise ValueError(f"returns must be (T, M) = ({d.shape[0]}, {len(schedules)}), got {x.shape}")
    if not np.all(np.isfinite(x)):
        raise DataIntegrityError("trial returns contain non-finite values")
    if lookback < 2:
        raise ValueError("lookback must be ≥ 2")
    known = np.searchsorted(d, ref.dates, side="right")  # returns dated ≤ t_k
    ok = known >= lookback
    if not ok.any():
        raise InsufficientDataError(f"no decision with {lookback} sessions of history")
    hi = known[ok]
    lo = hi - lookback
    c1 = np.vstack([np.zeros((1, x.shape[1])), np.cumsum(x, axis=0)])
    c2 = np.vstack([np.zeros((1, x.shape[1])), np.cumsum(x * x, axis=0)])
    s1, s2 = c1[hi] - c1[lo], c2[hi] - c2[lo]
    var = (s2 - s1 * s1 / lookback) / (lookback - 1.0)
    with np.errstate(invalid="ignore", divide="ignore"):
        sr = np.where(var > 0, (s1 / lookback) / np.sqrt(np.where(var > 0, var, 1.0)), -np.inf)
    chosen = np.argmax(sr, axis=1)
    w_all = np.stack([s.weights for s in schedules])  # (M, K, N)
    k_idx = np.flatnonzero(ok)
    weights = w_all[chosen, k_idx]
    sched = WeightSchedule(label=label, dates=ref.dates[ok], assets=ref.assets, weights=weights)
    return WalkForwardSelection(schedule=sched, chosen=chosen.astype(np.int64), trailing_sr=sr,
                                labels=tuple(labels), lookback=int(lookback))


__all__ = ["WalkForwardSelection", "walk_forward_selection"]
