"""Global constants defined by Spec 00 (global conventions).

Every module imports these values; none may redefine them as literals.
"""

from __future__ import annotations

from typing import Final

# §1 Base currency
BASE_CURRENCY: Final[str] = "USD"

# §2 Time and annualization
TRADING_DAYS: Final[int] = 252
PERIODS_PER_YEAR: Final[dict[str, int]] = {
    "daily": TRADING_DAYS,
    "weekly": 52,
    "monthly": 12,
    "quarterly": 4,
}

# §4 Missing data
MAX_FFILL_DAYS: Final[int] = 5
MIN_COVERAGE: Final[float] = 0.95

# §4.3 / Rev 1 R2: default covariance estimation window (sessions)
DEFAULT_COV_WINDOW: Final[int] = TRADING_DAYS

# §5 Numerical precision
RTOL: Final[float] = 1e-9
ATOL: Final[float] = 1e-12
WEIGHT_SUM_TOL: Final[float] = 1e-8
WEIGHT_ZERO_THRESHOLD: Final[float] = 1e-6
PSD_REL_TOL: Final[float] = 1e-10
VAR_FLOOR: Final[float] = 1e-14  # Rev 1 R1: daily variance at or below this is degenerate
CONDITION_NUMBER_WARN: Final[float] = 1e10
DEFAULT_SEED: Final[int] = 42

# Spec 04 §9.6 — robust covariance defaults (module defaults, not Spec 00 conventions)
DEFAULT_EWMA_HALF_LIFE: Final[float] = 63.0  # sessions (one quarter)
RMT_KDE_BANDWIDTH: Final[float] = 0.01
RMT_MIN_ASSETS: Final[int] = 4
MP_SIGMA2_BOUNDS: Final[tuple[float, float]] = (1e-5, 1.0 - 1e-5)
MP_GRID_POINTS: Final[int] = 1000
EVAL_HORIZON: Final[int] = 21  # Spec 04 Q12: ex-post evaluation horizon (sessions)
