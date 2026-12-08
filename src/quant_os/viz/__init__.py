"""Pure Plotly figure builders (Spec 02 §8, Spec 04 §10, Spec 05 §12)."""

from quant_os.viz.hrp import (
    SERIES_COLORS,
    allocation_figure,
    asset_colors,
    correlation_figure,
    weights_history_figure,
)
from quant_os.viz.risk import (
    conditioning_history_figure,
    correlation_comparison_figure,
    estimator_colors,
    hrp_stability_figure,
    oos_loss_figure,
    scree_figure,
    shrinkage_history_figure,
    spectrum_figure,
    weights_by_estimator_figure,
)
from quant_os.viz.tail import (
    component_es_figure,
    dependence_heatmaps_figure,
    dependence_history_figure,
    es_comparison_figure,
    pair_group,
    pairwise_matrix_figure,
    rho_vs_lambda_figure,
    tail_concentration_figure,
    tail_dendrogram_figure,
)

__all__ = [
    "component_es_figure",
    "dependence_heatmaps_figure",
    "dependence_history_figure",
    "es_comparison_figure",
    "pair_group",
    "pairwise_matrix_figure",
    "rho_vs_lambda_figure",
    "tail_concentration_figure",
    "tail_dendrogram_figure",
    "SERIES_COLORS",
    "allocation_figure",
    "asset_colors",
    "conditioning_history_figure",
    "correlation_comparison_figure",
    "correlation_figure",
    "estimator_colors",
    "hrp_stability_figure",
    "oos_loss_figure",
    "scree_figure",
    "shrinkage_history_figure",
    "spectrum_figure",
    "weights_by_estimator_figure",
    "weights_history_figure",
]
