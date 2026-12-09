"""Linear proportional transaction costs (Spec 10 §6). Pure.

``cost_k(c) = c · ‖w_k − w̃_{f_k}‖₁ = 2c · TO_k`` with ``c`` per side (decimal) and ``w̃`` the
weights drifted mark-to-market to the fill close (A3). Applied by ``replay``.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import numpy.typing as npt

from quant_os.core.constants import BPS


def linear_cost(turnover_one_way: npt.ArrayLike, cost_bps: float) -> np.ndarray:
    """Fraction of wealth paid at each fill: ``2 · c · TO`` (``c`` in bp per side)."""
    return 2.0 * float(cost_bps) * BPS * np.asarray(turnover_one_way, dtype=np.float64)


def apply_cost(gross: npt.ArrayLike, cost: npt.ArrayLike) -> np.ndarray:
    """``R^c = (1 + R)(1 − cost) − 1`` (cost paid at the close, after that day's return)."""
    return (1.0 + np.asarray(gross, dtype=np.float64)) * (1.0 - np.asarray(cost, dtype=np.float64)) - 1.0


def break_even_cost(grid_bps: Sequence[float], delta_sr: Sequence[float]) -> float:
    """Cost (bp per side) at which ``ΔSR(c)`` crosses zero, by linear interpolation on the grid.

    ``+inf`` if ΔSR stays positive over the grid and its slope is not negative, ``nan`` if ΔSR is
    already ≤ 0 at zero cost. Beyond the grid the last segment is extrapolated linearly.
    """
    g = np.asarray(grid_bps, dtype=np.float64)
    d = np.asarray(delta_sr, dtype=np.float64)
    if not np.all(np.isfinite(d)) or d[0] <= 0.0:
        return float("nan")
    neg = np.flatnonzero(d <= 0.0)
    if neg.size:
        j = int(neg[0])
        return float(g[j - 1] + (g[j] - g[j - 1]) * d[j - 1] / (d[j - 1] - d[j]))
    slope = (d[-1] - d[-2]) / (g[-1] - g[-2])
    return float("inf") if slope >= 0.0 else float(g[-1] - d[-1] / slope)
