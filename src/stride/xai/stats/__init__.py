"""Data-layer detectors that compare two windows per class and feature, and their plots."""

from .descriptive_statistics import DescriptiveStatisticsDetector, StatisticsType, class_statistics, relative_change
from .statistical_tests import StatisticalTestsDetector, StatisticalTestType, binned_divergences

__all__ = [
    "DescriptiveStatisticsDetector",
    "StatisticalTestType",
    "StatisticalTestsDetector",
    "StatisticsType",
    "binned_divergences",
    "class_statistics",
    "relative_change",
]

try:
    from .visualization import (
        PlotOptions,
        plot_boxplot,
        plot_ecdf,
        plot_histogram,
        plot_kde,
        plot_qq,
        plot_statistic_shift_heatmap,
        plot_test_heatmap,
        plot_violin,
    )

    __all__ += [
        "PlotOptions",
        "plot_boxplot",
        "plot_ecdf",
        "plot_histogram",
        "plot_kde",
        "plot_qq",
        "plot_statistic_shift_heatmap",
        "plot_test_heatmap",
        "plot_violin",
    ]
except ImportError:
    pass
