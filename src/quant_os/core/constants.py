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
MP_CERT_STEP: Final[float] = 1e-4  # Spec 04 Rev 3: side step of the local-minimum certificate
MP_CERT_REL_GRAD: Final[float] = 1e-6  # Spec 04 Rev 3: |g|·max(x, h) ≤ tol·f(x)
DETONE_GAP_TOL: Final[float] = 1e-6  # Spec 04 Rev 2: min relative gap (λ_m − λ_{m+1})/λ_1 to detone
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

# Spec 10 — realized performance and out-of-sample evaluation (module constants, Q9)
COST_GRID_BPS: Final[tuple[float, ...]] = (0.0, 5.0, 10.0, 20.0)  # linear cost per side, bp (Q4)
HEADLINE_COST_BPS: Final[float] = 10.0
BPS: Final[float] = 1e-4
DUP_TE_TOL: Final[float] = 1e-4  # annualized TE at or below which two series are one trial (A2)
BOOT_REPS: Final[int] = 5000  # Ledoit-Wolf studentized circular block bootstrap (Q5)
BOOT_BLOCK_MIN: Final[int] = 5  # sessions
BOOT_BLOCK_MAX: Final[int] = 63  # sessions
ROLLING_WINDOW: Final[int] = 3 * TRADING_DAYS  # 36-month rolling Sharpe / vol (756 sessions)
MZ_MIN_CV: Final[float] = 0.15  # Mincer-Zarnowitz reported only if CV(ex-ante variance) ≥ this (Rev 1 R6)
EPISODES: Final[dict[str, tuple[_dt.date, _dt.date]]] = {  # calendar windows, inclusive (Q8)
    "GFC 2008-09": (_dt.date(2008, 1, 2), _dt.date(2009, 12, 31)),
    "Covid H1-2020": (_dt.date(2020, 1, 2), _dt.date(2020, 6, 30)),
    "2022 inflation shock": (_dt.date(2022, 1, 3), _dt.date(2022, 12, 30)),
    "2025-26 recent": (_dt.date(2025, 1, 2), _dt.date(2026, 12, 9)),
}

# ---------------------------------------------------------------- Spec 11 (CPCV, overfitting, frictions)
CSCV_BLOCKS: Final[int] = 16  # S contiguous blocks of whole holding periods (Q2)
CSCV_TEST: Final[int] = 8  # k test blocks per split; CSCV uses k = S/2
CV_EMBARGO: Final[int] = 21  # sessions removed from IS after each OOS block (Q3, B2)
CSCV_SENS_BLOCKS: Final[tuple[int, ...]] = (8, 12, 16, 20)
CSCV_SENS_EMBARGO: Final[tuple[int, ...]] = (0, 21, 63)
WFS_LOOKBACK: Final[int] = 3 * TRADING_DAYS  # walk-forward selection trailing window, 36 months (B3)
WFS_SENS_LOOKBACK: Final[tuple[int, ...]] = (TRADING_DAYS, 3 * TRADING_DAYS, 5 * TRADING_DAYS)
COST_GRID_BPS_S11: Final[tuple[float, ...]] = (0.0, 5.0, 10.0, 25.0, 50.0)  # per side, uniform (Q7)
TIER_COSTS_BPS: Final[dict[str, float]] = {  # per-asset half-spread + fees per side (assumption, Q7)
    "SPY": 2.0, "IEF": 2.0, "SHY": 2.0, "TLT": 2.0, "GLD": 2.0,
    "EFA": 4.0, "EEM": 4.0, "IWM": 4.0, "LQD": 4.0, "TIP": 4.0, "VNQ": 4.0,
    "HYG": 8.0, "EMB": 8.0, "DBC": 8.0,
}
SLIP_KAPPA_GRID: Final[tuple[float, ...]] = (0.0, 0.02, 0.05, 0.10)  # fraction of daily vol per side (Q8)
SLIP_KAPPA: Final[float] = 0.05
SLIP_VOL_HALF_LIFE: Final[int] = 21  # EWMA half-life (sessions) of σ_{i,t}
SLIP_VOL_MIN_OBS: Final[int] = 21
IMPACT_Y: Final[float] = 0.5  # square-root law constant
AUM_GRID: Final[tuple[float, ...]] = (1e7, 1e8, 1e9, 1e10)  # USD
AUM_HEADLINE: Final[float] = 1e9
ADV_WINDOW: Final[int] = 20  # trailing sessions of raw dollar volume (B1)
REGIME_MULT_GRID: Final[tuple[tuple[float, float, float], ...]] = ((1.0, 1.0, 2.0), (1.0, 1.5, 3.0))
MINTRL_ALPHA: Final[float] = 0.05

# ---------------------------------------------------------------- Spec 09 (stress, regime-switching MC)
MC_PATHS: Final[int] = 10_000  # headline Monte Carlo paths (Q9)
MC_BLOCK: Final[int] = 1_000  # paths per independent seed block (prefix-stable extension, §9)
MC_MONTH_SESSIONS: Final[int] = 21  # sessions per simulated regime month (§6.1)
MC_MIN_POOL: Final[int] = 252  # minimum sessions in a regime residual pool (E9)
MC_HORIZONS: Final[tuple[int, ...]] = (1, 10, 21, 63)  # sessions (Q7)
MC_H_MAX: Final[int] = 63
MC_ALPHAS: Final[tuple[float, ...]] = (0.95, 0.99)
GARCH_MIN_OBS: Final[int] = 500  # below: EWMA fallback (E8)
GARCH_INIT_WINDOW: Final[int] = 63  # sessions for σ²_1
GARCH_PERSIST_MARGIN: Final[float] = 1e-3  # π = α + γ/2 + β ≤ 1 − margin (P3)
GARCH_NU_BOUNDS: Final[tuple[float, float]] = (2.1, 100.0)
SHOCK_HORIZON: Final[int] = 21  # sessions (Q4)
REVERSE_LOSSES: Final[tuple[float, ...]] = (0.10, 0.20)
Z2_NULL_REPS: Final[int] = 1_000  # Acerbi-Székely null draws (§8.2)
HIST_VAR_WINDOW: Final[int] = 756  # trailing sessions of the historical reference estimator
STRESSED_WINDOW: Final[int] = 250  # stressed-ES reference window (§8.1 iii)
