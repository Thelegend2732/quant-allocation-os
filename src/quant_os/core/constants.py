"""Global constants defined by Spec 00 (global conventions).

Every module imports these values; none may redefine them as literals.
"""

from __future__ import annotations

import datetime as _dt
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

# Spec 05 §9.6 — copulas, tail dependence and tail risk (module defaults)
DEFAULT_COPULA_WINDOW: Final[int] = 3 * TRADING_DAYS  # 756 sessions (Q2)
TAIL_QUANTILE: Final[float] = 0.05
TAIL_GRID: Final[tuple[float, ...]] = (0.01, 0.025, 0.05, 0.10, 0.20)
TAIL_MIN_COUNT: Final[int] = 25  # minimum k = floor(p T) for empirical tail dependence
TIE_WARN_FRACTION: Final[float] = 0.20
T_COPULA_NU_BOUNDS: Final[tuple[float, float]] = (2.0, 50.0)
NEAR_CORR_MAX_ITER: Final[int] = 100
CORR_EIG_FLOOR: Final[float] = 1e-8
GPD_TAIL_FRACTION: Final[float] = 0.10
GPD_MIN_EXCEEDANCES: Final[int] = 30
ES_LEVELS: Final[tuple[float, ...]] = (0.95, 0.99)
COPULA_SIM_PATHS: Final[int] = 100_000

# Spec 06 — optimizers and constraint engine (module constants, not Spec 00 conventions)
DEFAULT_CVAR_ALPHA: Final[float] = 0.95
DEFAULT_SCENARIO_WINDOW: Final[int] = DEFAULT_COPULA_WINDOW  # 756 sessions (Q4)
CONSTRAINT_TOL: Final[float] = WEIGHT_SUM_TOL  # strict compliance of every constraint
BINDING_TOL: Final[float] = 1e-7  # slack at or below this marks a constraint as binding
RB_TOL: Final[float] = 1e-12  # risk-budget residual of the Newton solver
RB_MAX_ITER: Final[int] = 100
FRONTIER_POINTS: Final[int] = 20
OPT_SCENARIO_PATHS: Final[int] = 20_000  # copula scenarios for optimization (Q4)
DEFAULT_SOLVER: Final[str] = "CLARABEL"

# Spec 07 — Black-Litterman return model and mean-variance (module constants)
DEFAULT_RISK_AVERSION: Final[float] = 2.5  # δ, frequency-free (He & Litterman 1999; Q2)
DEFAULT_TARGET_SHARPE: Final[float] = 0.35  # annualized SR* of w_eq when delta="target_sharpe"
DEFAULT_BL_TAU: Final[float] = 0.05  # τ (Q4)
VIEW_SIGNAL_IC: Final[float] = 0.10  # κ in q = κ·σ_ann(p)·s (Grinold-Kahn; Q9)
MOMENTUM_LOOKBACK: Final[int] = TRADING_DAYS  # 12-month window (sessions)
MOMENTUM_SKIP: Final[int] = 21  # skip the last month (12-1 momentum)
MOMENTUM_N: Final[int] = 3  # assets per leg
MACRO_Z_WINDOW: Final[int] = 5 * TRADING_DAYS  # 1,260 sessions for macro z-scores
SIGNAL_Z_CLIP: Final[float] = 3.0
MAX_SHARPE_K_FLOOR: Final[float] = 1e-12  # Charnes-Cooper scale below this ⇒ unbounded

# Spec 08 — macro regimes (HMM), regime-conditional moments, dynamic policies

REGIME_FEATURE_START: Final[_dt.date] = _dt.date(1991, 1, 31)  # first regime date (§5.5)
FEATURE_MIN_COUNT_SHARE: Final[float] = 2.0 / 3.0  # window aggregates: ≥ 2/3 non-null inputs
HMM_N_STATES: Final[int] = 3  # Q6
HMM_MIN_TRAIN: Final[int] = 120  # monthly rows (10 years), Q7
HMM_N_INIT: Final[int] = 5  # random EM starts (+ warm start)
HMM_MAX_ITER: Final[int] = 500
HMM_TOL: Final[float] = 1e-6  # relative change of the log-likelihood
HMM_VAR_FLOOR: Final[float] = 1e-3  # emission variance floor on standardized features
HMM_TRANS_PSEUDOCOUNT: Final[float] = 1.0  # Dirichlet pseudo-count per transition cell
REGIME_PRIOR_OBS: Final[float] = 126.0  # ν_0 = κ_0 sessions of NIW shrinkage (Q10)
REGIME_MIN_OBS: Final[int] = 3 * TRADING_DAYS  # 756 sessions in the regime window
VT_TARGET_VOL: Final[float] = 0.08  # vol-target overlay σ*, annualized (Q12)
VT_MIN_SCALE: Final[float] = 0.25  # minimum risky share s_min (Q12)
STRESS_WEIGHTS: Final[dict[str, float]] = {  # canonical labelling (§6.4), / 5 applied in code
    "ln_vix": 1.0, "credit": 1.0, "nfci": 1.0, "unemp_gap": 1.0, "ip_yoy": -1.0,
}
