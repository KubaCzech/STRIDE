"""Regression tests for the feature distribution plots."""

import unittest

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.figure import Figure

from stride.xai.stats import (
    DescriptiveStatisticsDriftDetector,
    StatisticalTestsDriftDetector,
    StatisticalTestType,
    StatisticsType,
)
from stride.xai.stats.visualization import (
    PlotOptions,
    plot_boxplot,
    plot_ecdf,
    plot_histogram,
    plot_kde,
    plot_qq,
    plot_statistic_shift_heatmap,
    plot_test_heatmap,
)


class TestDistributionPlots(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(0)
        self.X_before = pd.DataFrame({"a": rng.normal(0, 1, 200), "b": rng.normal(0, 1, 200)})
        self.X_after = pd.DataFrame({"a": rng.normal(1, 1, 200), "b": rng.normal(0, 1, 200)})
        self.y = np.repeat([0, 1], 100)

    def tearDown(self):
        plt.close("all")

    def test_text_class_labels(self):
        y = np.where(self.y == 0, "neg", "pos")

        fig = plot_ecdf(self.X_before, y, self.X_after, y)

        self.assertEqual({ax.get_title() for ax in fig.axes if ax.get_title()}, {"Class neg", "Class pos"})

    def test_boxplot_shows_the_median_by_default(self):
        fig = plot_boxplot(self.X_before, self.y, self.X_after, self.y)

        self.assertIsInstance(fig, Figure)
        self.assertEqual([t.get_text() for t in fig.axes[0].get_legend().get_texts()], ["Median"])

    def test_kde_with_constant_feature(self):
        X_before = self.X_before.assign(b=1.0)

        plot_kde(X_before, self.y, self.X_after, self.y)

    def test_qq_pairs_quantiles_of_both_blocks(self):
        fig = plot_qq(self.X_before[["a"]], self.y, self.X_after[["a"]], self.y)

        points = fig.axes[0].collections[0].get_offsets()
        self.assertEqual(len(points), 99)
        # The second block is shifted by +1, so its quantiles lie about 1 above the first block's.
        self.assertAlmostEqual(float(np.median(points[:, 1] - points[:, 0])), 1.0, delta=0.3)

    def test_all_plots_render(self):
        for plot, kwargs in (
            (plot_boxplot, {"show_": PlotOptions.Both}),
            (plot_histogram, {}),
            (plot_kde, {}),
            (plot_ecdf, {}),
            (plot_qq, {}),
        ):
            with self.subTest(plot=plot.__name__):
                plot(self.X_before, self.y, self.X_after, self.y, **kwargs)


class TestClassFeatureHeatmaps(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(0)
        self.X_before = pd.DataFrame({"a": rng.normal(5, 1, 200), "b": rng.normal(5, 1, 200)})
        self.X_after = pd.DataFrame({"a": rng.normal(10, 1, 200), "b": rng.normal(5, 1, 200)})
        self.y = np.where(np.arange(200) % 2 == 0, "neg", "pos")

    def tearDown(self):
        plt.close("all")

    def test_statistic_shift_heatmap_has_one_cell_per_class_and_feature(self):
        detector = DescriptiveStatisticsDriftDetector(self.X_before, self.y, self.X_after, self.y)
        detector.detect([StatisticsType.Mean, StatisticsType.ImbalanceRatio])

        fig = plot_statistic_shift_heatmap(detector.stat_shifts)

        ax = fig.axes[0]
        self.assertEqual([t.get_text() for t in ax.get_yticklabels()], ["neg", "pos"])
        # The class-ratio pseudo-feature of the detector is not a feature column.
        self.assertEqual([t.get_text() for t in ax.get_xticklabels()], ["a", "b"])
        changes = [float(t.get_text().replace("−", "-").rstrip("%")) for t in ax.texts]
        self.assertEqual(len(changes), 4)
        # Feature "a" doubles in both classes, feature "b" does not change.
        self.assertAlmostEqual(changes[0], 100, delta=15)
        self.assertAlmostEqual(changes[1], 0, delta=15)

    def test_statistic_shift_heatmap_rejects_a_statistic_that_was_not_computed(self):
        detector = DescriptiveStatisticsDriftDetector(self.X_before, self.y, self.X_after, self.y)
        detector.detect(StatisticsType.Mean)

        with self.assertRaises(ValueError):
            plot_statistic_shift_heatmap(detector.stat_shifts, statistic="median")

    def test_test_heatmap_marks_the_cells_that_signal_drift(self):
        detector = StatisticalTestsDriftDetector(self.X_before, self.y, self.X_after, self.y)
        detector.detect(StatisticalTestType.KolmogorovSmirnov)
        fig, ax = plt.subplots()

        returned = plot_test_heatmap(detector.drift_details["kolmogorov_smirnov"], ax=ax, cbar=False)

        self.assertIs(returned, fig)
        marks = ax.collections[-1].get_offsets()
        # Only feature "a" (first column) drifts, in both classes.
        self.assertEqual(sorted(marks[:, 0].tolist()), [0.5, 0.5])
        self.assertEqual(len(fig.axes), 1)

    def test_test_heatmap_rejects_an_unknown_value(self):
        detector = StatisticalTestsDriftDetector(self.X_before, self.y, self.X_after, self.y)
        detector.detect(StatisticalTestType.KolmogorovSmirnov)

        with self.assertRaises(ValueError):
            plot_test_heatmap(detector.drift_details["kolmogorov_smirnov"], value="js_div")


if __name__ == "__main__":
    unittest.main()
