"""Recurring concepts: prototypes per window, distances between windows, and the concepts they form."""

from .analysis import MEASURES, STRATEGIES, RecurringConceptAnalyzer
from .full_window_storage import WINDOW_MEASURES, FullWindowStorage
from .methods import (
    cluster_windows,
    clustered_labels_accuracy,
    create_prototypes_for_stream,
    get_drift_from_clusters,
    median_mask,
    median_mask_2d,
    prepare_dataset_from_generator,
    threshold_test,
)

__all__ = [
    "MEASURES",
    "STRATEGIES",
    "WINDOW_MEASURES",
    "FullWindowStorage",
    "RecurringConceptAnalyzer",
    "cluster_windows",
    "clustered_labels_accuracy",
    "create_prototypes_for_stream",
    "get_drift_from_clusters",
    "median_mask",
    "median_mask_2d",
    "prepare_dataset_from_generator",
    "threshold_test",
]

try:
    from .visualization import (
        plot_cluster_timeline,
        plot_distance_matrix,
        plot_distance_to_all_windows,
        plot_prototype_comparison,
        plot_threshold_analysis_results,
        plot_window_detail,
    )
except ImportError:
    pass
else:
    __all__ += [
        "plot_cluster_timeline",
        "plot_distance_matrix",
        "plot_distance_to_all_windows",
        "plot_prototype_comparison",
        "plot_threshold_analysis_results",
        "plot_window_detail",
    ]
