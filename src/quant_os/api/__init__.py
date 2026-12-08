"""Stable public entry points."""

from quant_os.api.allocation import (
    allocation,
    allocation_ex_post,
    allocation_histories,
    allocation_history,
    asset_class_map,
    growth_since,
    optimization_inputs,
    return_model,
    risk_free_at,
)

from quant_os.api.hrp import HRPHistory, hrp_allocation, hrp_history, month_end_sessions
from quant_os.api.risk import RiskHistory, covariance_history, ex_post_evaluation
from quant_os.api.tail import (
    DependenceHistory,
    TailRiskHistory,
    dependence_history,
    log_window,
    tail_risk_history,
    var_backtest,
)

__all__ = [
    "allocation",
    "allocation_ex_post",
    "allocation_histories",
    "allocation_history",
    "asset_class_map",
    "growth_since",
    "optimization_inputs",
    "return_model",
    "risk_free_at",
    "DependenceHistory",
    "TailRiskHistory",
    "dependence_history",
    "log_window",
    "tail_risk_history",
    "var_backtest",
    "HRPHistory",
    "RiskHistory",
    "covariance_history",
    "ex_post_evaluation",
    "hrp_allocation",
    "hrp_history",
    "month_end_sessions",
]
