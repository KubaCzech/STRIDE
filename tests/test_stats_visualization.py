"""Regression tests for the feature distribution plots."""

import inspect
import os
import tempfile
import unittest

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.figure import Figure

from stride.xai.stats import DescriptiveStatisticsDetector, StatisticalTestsDetector, StatisticalTestType, StatisticsType
from stride.xai.stats.visualization import (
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
            (plot_boxplot, {"show_": PlotOptions.Mean}),
            (plot_histogram, {"bins": 10}),
            (plot_violin, {}),
            (plot_violin, {"show_": PlotOptions.Both}),
            (plot_kde, {}),
            (plot_ecdf, {}),
            (plot_qq, {}),
        ):
            with self.subTest(plot=plot.__name__, **kwargs):
                fig = plot(self.X_before, self.y, self.X_after, self.y, **kwargs)
                self.assertIsInstance(fig, Figure)
                # One panel per feature (rows) and class (columns).
                self.assertEqual(len(fig.axes), 4)

    def test_signatures_name_the_windows(self):
        for plot in (plot_boxplot, plot_histogram, plot_violin, plot_kde, plot_ecdf, plot_qq):
            with self.subTest(plot=plot.__name__):
                parameters = list(inspect.signature(plot).parameters)
                self.assertEqual(parameters[:4], ["X_before", "y_before", "X_after", "y_after"])
                self.assertEqual(parameters[-2:], ["sharey", "save"])

    def test_an_unknown_option_raises(self):
        for plot in (plot_boxplot, plot_violin):
            with self.subTest(plot=plot.__name__), self.assertRaises(ValueError):
                plot(self.X_before, self.y, self.X_after, self.y, show_="median")

    def test_panels_share_the_y_axis_on_request(self):
        shared = plot_histogram(self.X_before, self.y, self.X_after, self.y)
        separate = plot_histogram(self.X_before, self.y, self.X_after, self.y, sharey=False)

        self.assertEqual(len(shared.axes[0].get_shared_y_axes().get_siblings(shared.axes[0])), 4)
        self.assertEqual(len(separate.axes[0].get_shared_y_axes().get_siblings(separate.axes[0])), 1)

    def test_panel_of_a_class_missing_from_one_window_is_hidden(self):
        fig = plot_ecdf(self.X_before, self.y, self.X_after, np.zeros(200, dtype=int))

        self.assertEqual([ax.get_visible() for ax in fig.axes], [True, False, True, False])

    def test_save_writes_the_figure(self):
        with tempfile.TemporaryDirectory() as folder:
            path = os.path.join(folder, "ecdf.png")
            plot_ecdf(self.X_before, self.y, self.X_after, self.y, save=path)
            self.assertGreater(os.path.getsize(path), 0)


class TestClassFeatureHeatmaps(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(0)
        self.X_before = pd.DataFrame({"a": rng.normal(5, 1, 200), "b": rng.normal(5, 1, 200)})
        self.X_after = pd.DataFrame({"a": rng.normal(10, 1, 200), "b": rng.normal(5, 1, 200)})
        self.y = np.where(np.arange(200) % 2 == 0, "neg", "pos")

    def tearDown(self):
        plt.close("all")

    def test_statistic_shift_heatmap_has_one_cell_per_class_and_feature(self):
        detector = DescriptiveStatisticsDetector([StatisticsType.Mean, StatisticsType.ImbalanceRatio])
        result = detector.detect(self.X_before, self.y, self.X_after, self.y)

        fig = plot_statistic_shift_heatmap(result)

        ax = fig.axes[0]
        self.assertEqual([t.get_text() for t in ax.get_yticklabels()], ["neg", "pos"])
        # The imbalance ratio has no feature, so it adds no column.
        self.assertEqual([t.get_text() for t in ax.get_xticklabels()], ["a", "b"])
        changes = [float(t.get_text().replace("−", "-").rstrip("%")) for t in ax.texts]
        self.assertEqual(len(changes), 4)
        # Feature "a" doubles in both classes, feature "b" does not change.
        self.assertAlmostEqual(changes[0], 100, delta=15)
        self.assertAlmostEqual(changes[1], 0, delta=15)

    def test_statistic_shift_heatmap_accepts_the_evidence_table(self):
        result = DescriptiveStatisticsDetector("std").detect(self.X_before, self.y, self.X_after, self.y)

        fig = plot_statistic_shift_heatmap(result.evidence, statistic="std")

        self.assertEqual(len(fig.axes[0].texts), 4)

    def test_statistic_shift_heatmap_rejects_a_statistic_that_was_not_computed(self):
        result = DescriptiveStatisticsDetector(StatisticsType.Mean).detect(self.X_before, self.y, self.X_after, self.y)

        with self.assertRaises(ValueError):
            plot_statistic_shift_heatmap(result, statistic="median")
        with self.assertRaises(ValueError):
            plot_statistic_shift_heatmap(
                DescriptiveStatisticsDetector("imbalance_ratio").detect(self.X_before, self.y, self.X_after, self.y),
                statistic="imbalance_ratio",
            )

    def test_test_heatmap_marks_the_cells_that_signal_drift(self):
        detector = StatisticalTestsDetector(StatisticalTestType.KolmogorovSmirnov)
        result = detector.detect(self.X_before, self.y, self.X_after, self.y)
        fig, ax = plt.subplots()

        returned = plot_test_heatmap(result, ax=ax, cbar=False)

        self.assertIs(returned, fig)
        marks = ax.collections[-1].get_offsets()
        # Only feature "a" (first column) drifts, in both classes.
        self.assertEqual(sorted(marks[:, 0].tolist()), [0.5, 0.5])
        self.assertEqual(len(fig.axes), 1)

    def test_test_heatmap_shows_the_chosen_test_and_value(self):
        result = StatisticalTestsDetector(["kolmogorov_smirnov", "wasserstein"]).detect(
            self.X_before, self.y, self.X_after, self.y
        )

        distance = plot_test_heatmap(result, StatisticalTestType.Wasserstein)
        p_value = plot_test_heatmap(result, "kolmogorov_smirnov", value="p_value")

        self.assertEqual(distance.axes[0].get_title(), "Wasserstein: value")
        self.assertEqual(p_value.axes[0].get_title(), "Kolmogorov smirnov: p-value")
        shown = [float(t.get_text()) for t in distance.axes[0].texts]
        expected = result.evidence.loc[result.evidence["measure"] == "wasserstein", "value"]
        np.testing.assert_allclose(sorted(shown), sorted(expected.round(2)), atol=0.006)

    def test_test_heatmap_leaves_a_class_missing_from_one_window_blank(self):
        y_after = np.full(200, "neg")

        result = StatisticalTestsDetector("kolmogorov_smirnov").detect(self.X_before, self.y, self.X_after, y_after)
        fig = plot_test_heatmap(result)

        ax = fig.axes[0]
        self.assertEqual([t.get_text() for t in ax.get_yticklabels()], ["neg", "pos"])
        # Only the two cells of the class present in both windows carry a value.
        self.assertEqual(len(ax.texts), 2)
        shown = ax.collections[0].get_array().reshape(2, 2)
        self.assertFalse(np.ma.getmaskarray(shown)[0].any())
        self.assertTrue(np.ma.getmaskarray(shown)[1].all())

    def test_test_heatmap_rejects_what_was_not_computed(self):
        result = StatisticalTestsDetector(StatisticalTestType.Wasserstein).detect(self.X_before, self.y, self.X_after, self.y)

        with self.assertRaises(ValueError):
            plot_test_heatmap(result, "jensen_shannon")
        with self.assertRaises(ValueError):
            plot_test_heatmap(result, "wasserstein", value="p_value")


if __name__ == "__main__":
    unittest.main()
