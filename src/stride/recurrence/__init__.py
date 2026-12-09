"""Recurring concepts: prototypes per window, distances between windows, and the concepts they form."""

from .analysis import MEASURES, STRATEGIES, RecurringConceptAnalyzer
from .full_window_storage import WINDOW_MEASURES, FullWindowStorage
from .summary import (
    WINDOW_SUMMARY_COLUMNS,
    class_counts,
    nearest_prototype_class,
    prototype_counts,
    prototype_coverage,
    prototype_feature_statistics,
    summarize_windows,
)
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
    "WINDOW_SUMMARY_COLUMNS",
    "FullWindowStorage",
    "RecurringConceptAnalyzer",
    "class_counts",
    "cluster_windows",
    "clustered_labels_accuracy",
    "create_prototypes_for_stream",
    "get_drift_from_clusters",
    "median_mask",
    "median_mask_2d",
    "nearest_prototype_class",
    "prepare_dataset_from_generator",
    "prototype_counts",
    "prototype_coverage",
    "prototype_feature_statistics",
    "summarize_windows",
    "threshold_test",
]

try:
    from .visualization import (
        describe_window,
        plot_class_shares,
        plot_cluster_timeline,
        plot_distance_matrix,
        plot_distance_to_all_windows,
        plot_prototype_comparison,
        plot_prototype_counts,
        plot_threshold_analysis_results,
        plot_window_class_counts,
        plot_window_prototypes,
    )
except ImportError:
    pass
else:
    __all__ += [
        "describe_window",
        "plot_class_shares",
        "plot_cluster_timeline",
        "plot_distance_matrix",
        "plot_distance_to_all_windows",
        "plot_prototype_comparison",
        "plot_prototype_counts",
        "plot_threshold_analysis_results",
        "plot_window_class_counts",
        "plot_window_prototypes",
    ]
