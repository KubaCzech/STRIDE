"""Regression tests for the cluster drift plots."""

import unittest

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from stride.results import DetectionResult, Explanation, evidence_frame
from stride.xai.clustering.visualization import (
    cluster_color,
    colors,
    plot_centers_shift,
    plot_cluster_changes_by_class,
    plot_cluster_fate,
    plot_clustering_heatmap,
    plot_clusters_by_class,
    plot_drift_clustered,
    plot_feature_shift_heatmap,
    plot_permutation_tests,
)


def _draw(plot, X_before, X_after, y, labels_before, labels_after):
    """Call a scatter plot of the clusters with the arguments it takes: only one of them needs the classes."""
    if plot is plot_clusters_by_class:
        return plot(X_before, y, X_after, y, labels_before, labels_after)
    return plot(X_before, X_after, labels_before, labels_after)


class TestClusterPlots(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(0)
        self.X_before = pd.DataFrame(rng.normal(size=(120, 3)), columns=["a", "b", "c"])
        self.X_after = pd.DataFrame(rng.normal(size=(120, 3)), columns=["a", "b", "c"])

    def tearDown(self):
        plt.close("all")

    def test_more_clusters_than_palette_colours(self):
        n_clusters = len(colors) + 10
        labels_old = np.arange(120) % n_clusters
        labels_new = (np.arange(120) + 5) % (n_clusters + 3)
        y = np.zeros(120, dtype=int)

        for plot in (plot_centers_shift, plot_drift_clustered, plot_clusters_by_class):
            with self.subTest(plot=plot.__name__):
                _draw(plot, self.X_before, self.X_after, y, labels_old, labels_new)

    def test_string_class_labels(self):
        y = np.where(np.arange(120) % 2 == 0, "pos", "neg")
        labels = np.arange(120) % 4

        fig = plot_clusters_by_class(self.X_before, y, self.X_after, y, labels, labels)

        titles = {ax.get_title() for ax in fig.axes}
        self.assertIn("Before Drift – Class neg", titles)
        self.assertIn("After Drift – Class pos", titles)

    def test_clusters_by_class_shares_axes_between_before_and_after(self):
        y = np.where(np.arange(120) % 2 == 0, "pos", "neg")
        labels = np.arange(120) % 4
        X_after = self.X_after + 10  # the class moves far away from its position before

        fig = plot_clusters_by_class(self.X_before, y, X_after, y, labels, labels)

        before, after = fig.axes[0], fig.axes[1]
        self.assertEqual(before.get_xlim(), after.get_xlim())
        self.assertEqual(before.get_ylim(), after.get_ylim())
        # The shared range covers both blocks, and the right panel keeps its tick labels.
        self.assertGreater(before.get_xlim()[1] - before.get_xlim()[0], 5)
        self.assertTrue(after.yaxis.get_tick_params()["labelleft"])

    def test_clusters_by_class_plots_only_the_selected_classes(self):
        y = np.where(np.arange(120) % 2 == 0, "pos", "neg")
        labels = np.arange(120) % 4

        fig = plot_clusters_by_class(self.X_before, y, self.X_after, y, labels, labels, classes=["pos"])

        self.assertEqual([ax.get_title() for ax in fig.axes], ["Before Drift – Class pos", "After Drift – Class pos"])
        with self.assertRaises(ValueError):
            plot_clusters_by_class(self.X_before, y, self.X_after, y, labels, labels, classes=["other"])

    def test_cluster_colour_is_stable_and_cycles(self):
        self.assertEqual(cluster_color(3), colors[3])
        self.assertEqual(cluster_color(np.int64(len(colors) + 3)), colors[3])

    def test_axes_are_named_after_the_features_of_2d_data(self):
        X_before, X_after = self.X_before[["a", "b"]], self.X_after[["a", "b"]]
        labels, y = np.arange(120) % 3, np.zeros(120, dtype=int)

        for plot in (plot_centers_shift, plot_drift_clustered, plot_clusters_by_class):
            with self.subTest(plot=plot.__name__):
                fig = _draw(plot, X_before, X_after, y, labels, labels)
                self.assertEqual({(ax.get_xlabel(), ax.get_ylabel()) for ax in fig.axes}, {("a", "b")})

    def test_axes_name_principal_components_of_reduced_data(self):
        labels, y = np.arange(120) % 3, np.zeros(120, dtype=int)

        fig = plot_drift_clustered(self.X_before, self.X_after, labels, labels)

        self.assertEqual(fig.axes[0].get_xlabel(), "Component 1")
        self.assertEqual(fig.axes[0].get_ylabel(), "Component 2")

    def test_cluster_changes_by_class_counts_cluster_fates_per_class(self):
        y = np.where(np.arange(120) < 60, "neg", "pos")
        # Class "neg": clusters 0 and 1 before; 0 and 2 after. Class "pos": cluster 3 in both blocks.
        labels_old = np.where(np.arange(120) < 60, np.arange(120) % 2, 3)
        labels_new = np.where(np.arange(120) < 60, (np.arange(120) % 2) * 2, 3)

        fig = plot_cluster_changes_by_class(self.X_before, y, self.X_after, y, labels_old, labels_new)

        panels = {ax.get_title(): ax.texts[0].get_text() for ax in fig.axes if ax.get_visible()}
        self.assertEqual(panels["Class neg"], "1 tracked\n1 disappeared\n1 appeared")
        self.assertEqual(panels["Class pos"], "1 tracked\n0 disappeared\n0 appeared")
        # Three features are projected onto two components.
        self.assertEqual(fig.axes[0].get_ylabel(), "Component 2")


def _result(strength, null, drift, statuses):
    """Result of the detector with the parts that the summary plots read."""
    details = {
        "null_strengths": None if null is None else np.array(null),
        "clusters": pd.DataFrame({"cluster": range(len(statuses)), "status": statuses}),
    }
    return DetectionResult("cluster_drift_detector", drift=drift, strength=strength, details=details)


class TestDetectionSummaryPlots(unittest.TestCase):
    def setUp(self):
        self.results = {
            "drift": _result(0.8, [0.2, 0.3, 0.4], True, ["tracked", "disappeared", "appeared", "appeared"]),
            "control": _result(0.3, [0.2, 0.3, 0.4], False, ["tracked", "tracked"]),
        }

    def tearDown(self):
        plt.close("all")

    def test_permutation_tests_show_one_row_per_detection(self):
        fig = plot_permutation_tests(self.results)

        ax = fig.axes[0]
        self.assertEqual([t.get_text() for t in ax.get_yticklabels()], ["drift", "control"])
        observed = [line for line in ax.lines if line.get_marker() == "o"]
        self.assertEqual([float(line.get_xdata()[0]) for line in observed], [0.8, 0.3])
        # Only the detected drift is drawn as a filled marker.
        self.assertNotEqual(observed[0].get_markerfacecolor(), "white")
        self.assertEqual(observed[1].get_markerfacecolor(), "white")

    def test_permutation_tests_require_permutation_results(self):
        self.results["control"] = _result(0.3, None, False, ["tracked"])

        with self.assertRaises(ValueError):
            plot_permutation_tests(self.results)

    def test_cluster_fate_stacks_tracked_disappeared_and_appeared_clusters(self):
        fig, ax = plt.subplots()

        returned = plot_cluster_fate(self.results, ax=ax)

        self.assertIs(returned, fig)
        widths = {(c.get_label(), i): bar.get_width() for c in ax.containers for i, bar in enumerate(c)}
        self.assertEqual(widths[("Tracked", 0)], 1)
        self.assertEqual(widths[("Disappeared", 0)], 1)
        self.assertEqual(widths[("Appeared", 0)], 2)
        self.assertEqual(widths[("Tracked", 1)], 2)
        self.assertEqual(widths[("Appeared", 1)], 0)

    def test_cluster_fate_reads_explanations_and_cluster_tables(self):
        clusters = self.results["drift"].details["clusters"]
        explanation = Explanation("cluster_drift_detector", tables={"clusters": clusters})

        fig = plot_cluster_fate({"explanation": explanation, "table": clusters})

        widths = {(c.get_label(), i): bar.get_width() for c in fig.axes[0].containers for i, bar in enumerate(c)}
        self.assertEqual(widths[("Appeared", 0)], 2)
        self.assertEqual(widths[("Appeared", 1)], 2)


def _evidence(shifts: dict, threshold: float = 0.2) -> pd.DataFrame:
    """Evidence table with the change of the statistics per cluster and feature."""
    rows = [
        {
            "class": "A",
            "feature": feature,
            "measure": statistic,
            "value": value,
            "flagged": abs(value) > threshold,
            "cluster": cluster,
            "threshold": threshold,
        }
        for cluster, features in shifts.items()
        for feature, statistics in features.items()
        for statistic, value in statistics.items()
    ]
    rows.insert(0, {**rows[0], "feature": None, "measure": "cluster_count", "value": 0.0, "flagged": False, "cluster": None})
    frame = evidence_frame(rows)
    frame["cluster"] = frame["cluster"].astype("Int64")
    return frame


class TestShiftHeatmaps(unittest.TestCase):
    def setUp(self):
        nan = float("nan")
        self.evidence = _evidence(
            {
                0: {"a": {"mean": 0.9, "median": 0.8, "std": 0.05}, "b": {"mean": -0.4, "median": nan, "std": 0.0}},
                3: {"a": {"mean": 0.01, "median": 0.02, "std": -0.3}, "b": {"mean": 0.1, "median": 0.1, "std": 0.1}},
                # A cluster that appeared: its statistics have no change.
                4: {"a": {"mean": nan, "median": nan, "std": nan}, "b": {"mean": nan, "median": nan, "std": nan}},
            }
        )
        self.result = DetectionResult("cluster_drift_detector", drift=True, evidence=self.evidence)

    def tearDown(self):
        plt.close("all")

    def test_heatmaps_draw_on_given_axes(self):
        fig, (left, right) = plt.subplots(1, 2)

        self.assertIs(plot_clustering_heatmap(self.result, ax=left), fig)
        self.assertIs(plot_feature_shift_heatmap(self.result, ax=right), fig)

        self.assertEqual(left.get_xlabel(), "(Cluster, Feature)")
        self.assertTrue(right.get_title().startswith("Change of the mean per cluster"))

    def test_clustering_heatmap_marks_shifts_above_threshold_as_drift(self):
        fig = plot_clustering_heatmap(self.result)

        ax = fig.axes[0]
        legend = {t.get_text(): p.get_facecolor() for t, p in zip(ax.get_legend().get_texts(), ax.get_legend().get_patches())}
        self.assertIn("|value| > 0.2 (drift)", legend)
        # Drift is drawn in red, values within the threshold in a neutral colour.
        self.assertGreater(legend["|value| > 0.2 (drift)"][0], legend["|value| > 0.2 (drift)"][1])
        self.assertLess(legend["Within threshold"][0], 0.9)
        self.assertEqual(
            [t.get_text() for t in ax.get_xticklabels()],
            ["Cluster0:a", "Cluster0:b", "Cluster3:a", "Cluster3:b", "Cluster4:a", "Cluster4:b"],
        )
        self.assertEqual([t.get_text() for t in ax.get_yticklabels()], ["mean", "median", "std"])
        cells = ax.collections[0].get_array().reshape(3, 6)
        np.testing.assert_array_equal(cells[0], [1, 1, 0, 0, 2, 2])  # mean
        np.testing.assert_array_equal(cells[1], [1, 2, 0, 0, 2, 2])  # median
        np.testing.assert_array_equal(cells[2], [0, 0, 1, 0, 2, 2])  # std

    def test_feature_shift_heatmap_shows_signed_shift_per_feature_and_tracked_cluster(self):
        fig = plot_feature_shift_heatmap(self.result, cluster_names={0: "0 (class A)", 3: "3 (class B)"})

        ax = fig.axes[0]
        self.assertEqual([t.get_text() for t in ax.get_xticklabels()], ["0 (class A)", "3 (class B)"])
        self.assertEqual([t.get_text() for t in ax.get_yticklabels()], ["a", "b"])
        annotations = [t.get_text() for t in ax.texts]
        self.assertEqual(annotations, ["+0.90", "+0.01", "−0.40", "+0.10"])
        # The two cells beyond the threshold are outlined.
        self.assertEqual(len(ax.patches), 2)

    def test_feature_shift_heatmap_of_another_statistic_leaves_missing_values_empty(self):
        fig = plot_feature_shift_heatmap(self.evidence, statistic="median")

        self.assertEqual([t.get_text() for t in fig.axes[0].texts], ["+0.80", "+0.02", "+0.10"])

    def test_heatmaps_read_an_explanation(self):
        explanation = Explanation("cluster_drift_detector", tables={"clusters": pd.DataFrame(), "evidence": self.evidence})

        fig = plot_feature_shift_heatmap(explanation, statistic="std")

        self.assertEqual([t.get_text() for t in fig.axes[0].get_xticklabels()], ["0", "3"])

    def test_heatmaps_need_statistics_of_tracked_clusters(self):
        untracked = self.evidence[self.evidence["cluster"] == 4]

        with self.assertRaises(ValueError):
            plot_feature_shift_heatmap(untracked)
        with self.assertRaises(ValueError):
            plot_feature_shift_heatmap(self.evidence, statistic="max")
        with self.assertRaises(ValueError):
            plot_clustering_heatmap(self.evidence[self.evidence["measure"] == "cluster_count"])


if __name__ == "__main__":
    unittest.main()
