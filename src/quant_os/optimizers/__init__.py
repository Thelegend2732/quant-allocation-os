"""Portfolio optimizers (Spec 02: HRP; Spec 06: constraint engine and risk-based allocators;
Spec 07: Black-Litterman return model and mean-variance)."""

from quant_os.optimizers.base import (
    AllocationHistory,
    AllocationResult,
    ConstraintReport,
    ConstraintStatus,
    CVaRSpec,
    EqualWeightSpec,
    ExAnteRisk,
    ExpectedReturnReport,
    GMVSpec,
    HERCSpec,
    HRPSpec,
    InverseVolSpec,
    MeanVarianceSpec,
    NCOSpec,
    OptimizationInputs,
    OptimizerSpec,
    RiskBudgetSpec,
    ScenarioSet,
    SolverReport,
)
from quant_os.optimizers.baselines import equal_weight, gmv_long_only, inverse_vol
from quant_os.optimizers.clustering import ClusterTree, build_tree, optimal_n_clusters
from quant_os.optimizers.constraints import (
    ConstraintSet,
    GroupLimit,
    ResolvedConstraints,
    check_feasibility,
    constraint_preset,
    drift_weights,
    finalize_weights,
    project_weights,
    resolve_constraints,
)
from quant_os.optimizers.cvar import CVaRSolution, Frontier, cvar_weights, efficient_frontier
from quant_os.optimizers.engine import allocate, as_allocation
from quant_os.optimizers.herc import herc_weights
from quant_os.optimizers.hrp import (
    HRPResult,
    LinkageMethod,
    cluster_variance,
    hrp_tree,
    hrp_weights,
    ivp_weights,
    recursive_bisection,
)
from quant_os.optimizers.black_litterman import (
    BlackLittermanSpec,
    EquilibriumSpec,
    HistoricalMeanSpec,
    PriorSpec,
    ReturnModelSpec,
    black_litterman,
    build_return_model,
    equilibrium_weights,
    idzorek_omega,
    implied_returns,
    risk_aversion,
)
from quant_os.optimizers.mean_variance import (
    MVFrontier,
    max_sharpe_weights,
    min_variance_target,
    mv_frontier,
    sharpe_ratio,
    utility_weights,
)
from quant_os.optimizers.nco import nco_weights
from quant_os.optimizers.return_model import BLPosterior, ReturnModel
from quant_os.optimizers.views import (
    HeLitterman,
    Idzorek,
    Inactive,
    Leg,
    Manual,
    PickSet,
    SignalViewSpec,
    ViewCandidate,
    ViewSpec,
    active_views,
    build_pick_matrix,
    default_signal_views,
    load_view_file,
    parse_views,
)
from quant_os.optimizers.risk_budgeting import (
    RBSolution,
    risk_budgeting_cvx,
    risk_budgeting_newton,
    variance_contributions,
)

__all__ = [
    "BLPosterior", "BlackLittermanSpec", "EquilibriumSpec", "ExpectedReturnReport",
    "HeLitterman", "HistoricalMeanSpec", "Idzorek", "Inactive", "Leg", "MVFrontier", "Manual",
    "MeanVarianceSpec", "PickSet", "PriorSpec", "ReturnModel", "ReturnModelSpec",
    "SignalViewSpec", "ViewCandidate", "ViewSpec", "active_views", "black_litterman",
    "build_pick_matrix", "build_return_model", "default_signal_views", "equilibrium_weights",
    "idzorek_omega", "implied_returns", "load_view_file", "max_sharpe_weights",
    "min_variance_target", "mv_frontier", "parse_views", "risk_aversion", "sharpe_ratio",
    "utility_weights",
    "AllocationHistory", "AllocationResult", "CVaRSolution", "CVaRSpec", "ClusterTree",
    "ConstraintReport", "ConstraintSet", "ConstraintStatus", "EqualWeightSpec", "ExAnteRisk",
    "Frontier", "GMVSpec", "GroupLimit", "HERCSpec", "HRPResult", "HRPSpec", "InverseVolSpec",
    "LinkageMethod", "NCOSpec", "OptimizationInputs", "OptimizerSpec", "RBSolution",
    "ResolvedConstraints", "RiskBudgetSpec", "ScenarioSet", "SolverReport", "allocate",
    "as_allocation", "build_tree", "check_feasibility", "cluster_variance", "constraint_preset",
    "cvar_weights", "drift_weights", "efficient_frontier", "equal_weight", "finalize_weights",
    "gmv_long_only", "herc_weights", "hrp_tree", "hrp_weights", "inverse_vol", "ivp_weights",
    "nco_weights", "optimal_n_clusters", "project_weights", "recursive_bisection",
    "resolve_constraints", "risk_budgeting_cvx", "risk_budgeting_newton",
    "variance_contributions",
]
