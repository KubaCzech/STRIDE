"""Class-conditional X-means clustering, reference cluster tracking and permutation-tested drift detection."""

from .clustering import ClusterDriftDetector
from .matching import assign_to_reference, map_new_clusters_to_old, merge_clusters
from .statistics import STATISTICS, calculate_shift_significance, cluster_statistics
from .summary import CLUSTER_CHANGE_COLUMNS, applied_threshold, statistic_shifts, summarize_cluster_changes
from .xmeans import bic_score, reshape_clusters, run_xmeans

__all__ = [
    "CLUSTER_CHANGE_COLUMNS",
    "STATISTICS",
    "ClusterDriftDetector",
    "applied_threshold",
    "assign_to_reference",
    "bic_score",
    "calculate_shift_significance",
    "cluster_statistics",
    "map_new_clusters_to_old",
    "merge_clusters",
    "reshape_clusters",
    "run_xmeans",
    "statistic_shifts",
    "summarize_cluster_changes",
]

try:
    from .visualization import (
        plot_centers_shift,
        plot_cluster_changes_by_class,
        plot_cluster_fate,
        plot_clustering_heatmap,
        plot_clusters_by_class,
        plot_drift_clustered,
        plot_feature_shift_heatmap,
        plot_permutation_histogram,
        plot_permutation_tests,
    )
except ImportError:
    pass
else:
    __all__ += [
        "plot_centers_shift",
        "plot_cluster_changes_by_class",
        "plot_cluster_fate",
        "plot_clustering_heatmap",
        "plot_clusters_by_class",
        "plot_drift_clustered",
        "plot_feature_shift_heatmap",
        "plot_permutation_histogram",
        "plot_permutation_tests",
    ]
