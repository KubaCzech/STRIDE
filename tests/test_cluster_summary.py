"""The tables and the histogram that report what a cluster detection found."""

import dataclasses
import unittest
import warnings

try:
    import pyclustering  # noqa: F401
except ImportError as error:
    raise unittest.SkipTest("the cluster detector needs the optional package pyclustering") from error

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.figure import Figure

from stride.clustering import (
    CLUSTER_CHANGE_COLUMNS,
    STATISTICS,
    ClusterDriftDetector,
    applied_threshold,
    statistic_shifts,
    summarize_cluster_changes,
)
from stride.exceptions import ConfigurationError, DataValidationError

try:
    from stride.clustering import plot_permutation_histogram

    HAS_PLOTS = True
except ImportError:
    HAS_PLOTS = False

CENTERS = {0: [(0, 0), (0, 4)], 1: [(8, 0), (8, 4), (8, 8)]}


def _blobs(centers_per_class: dict, seed: int, scale: float = 0.2) -> tuple[pd.DataFrame, np.ndarray]:
    rng = np.random.default_rng(seed)
    X = np.vstack([rng.normal(c, scale, size=(60, 2)) for centers in centers_per_class.values() for c in centers])
    y = np.repeat(list(centers_per_class), [60 * len(c) for c in centers_per_class.values()])
    return pd.DataFrame(X, columns=["x0", "x1"]), y


def _detect(after: dict, **params):
    warnings.filterwarnings("ignore")
    params = {"n_permutations": 0, "random_state": 0, **params}
    return ClusterDriftDetector(**params).detect(*_blobs(CENTERS, seed=0), *_blobs(after, seed=1))


class TestClusterChanges(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # Class 0 gains a blob high up on x1; class 1 does not change.
        cls.appeared = _detect({0: [*CENTERS[0], (0, 8)], 1: CENTERS[1]}, alpha=0.01)
        # Class 1 loses its third blob; one blob of class 0 moves along x0. The windows are clustered
        # separately and their clusters paired, so the moved blob is tracked.
        cls.changed = _detect({0: [(1.5, 0), (0, 4)], 1: CENTERS[1][:2]}, matching="independent")

    def test_one_row_per_cluster_with_the_documented_columns(self):
        table = summarize_cluster_changes(self.appeared)

        self.assertEqual(tuple(table.columns), CLUSTER_CHANGE_COLUMNS)
        self.assertEqual(sorted(table["cluster"]), sorted(self.appeared.details["clusters"]["cluster"]))
        self.assertEqual(list(table.index), list(range(len(table))))

    def test_an_appeared_cluster_comes_first_and_is_located_by_its_features(self):
        table = summarize_cluster_changes(self.appeared)
        first = table.iloc[0]

        self.assertEqual(table["class"].tolist(), [0, 0, 0, 1, 1, 1])
        self.assertEqual((first["changes"], first["n_before"], first["n_after"]), ("appeared", 0, 60))
        self.assertAlmostEqual(first["share_after"], 1 / 3)
        self.assertTrue(np.isnan(first["centroid_shift"]) and np.isnan(first["spread_change"]))
        # The new blob lies above the class on x1.
        self.assertEqual(first["key_features"], "x1 +2.00σ")
        self.assertEqual(set(table.loc[table["class"] == 1, "changes"]), {"unchanged"})
        self.assertEqual(set(table.loc[table["class"] == 1, "key_features"]), {""})

    def test_a_cluster_present_in_both_windows_reports_its_shift(self):
        table = summarize_cluster_changes(self.changed)
        clusters = self.changed.details["clusters"].set_index("cluster")

        self.assertIn("disappeared", set(table["changes"]))
        tracked = table[~table["changes"].isin(["appeared", "disappeared"])]
        self.assertFalse(tracked.empty)
        for row in tracked.itertuples(index=False):
            self.assertEqual(row.centroid_shift, clusters.loc[row.cluster, "centroid_shift"])
            self.assertEqual(row.spread_change, clusters.loc[row.cluster, "spread_change"])
        moved = tracked[tracked["changes"].str.contains("moved")]
        self.assertEqual(len(moved), 1)
        self.assertEqual(moved.iloc[0]["class"], 0)
        self.assertTrue(moved.iloc[0]["key_features"].startswith("x0 +"), moved.iloc[0]["key_features"])

    def test_the_number_of_named_features_is_limited(self):
        self.assertEqual(set(summarize_cluster_changes(self.appeared, top_features=0)["key_features"]), {""})
        for value in (-1, 1.5):
            with self.assertRaises(ConfigurationError):
                summarize_cluster_changes(self.appeared, top_features=value)

    def test_the_share_change_decides_about_grew_and_shrank(self):
        clusters = self.changed.details["clusters"].copy()
        # A tracked cluster whose share of its class falls from 40 % to 10 %.
        tracked = clusters.index[clusters["status"] == "tracked"][0]
        clusters.loc[tracked, ["share_before", "share_after"]] = [0.4, 0.1]
        result = dataclasses.replace(self.changed, details={**self.changed.details, "clusters": clusters})
        number = clusters.loc[tracked, "cluster"]

        def changes(min_share_change: float) -> str:
            table = summarize_cluster_changes(result, min_share_change=min_share_change)
            return table.loc[table["cluster"] == number, "changes"].iloc[0]

        self.assertIn("shrank", changes(0.05))
        self.assertIn("shrank", changes(0.3))
        self.assertNotIn("shrank", changes(0.31))
        with self.assertRaises(ConfigurationError):
            summarize_cluster_changes(self.changed, min_share_change=1.5)

    def test_thresholds_are_read_from_the_evidence(self):
        evidence = self.appeared.evidence

        for measure in ("centroid_shift", "spread", "mean"):
            expected = evidence.loc[evidence["measure"] == measure, "threshold"].iloc[0]
            self.assertEqual(applied_threshold(self.appeared, measure), expected)
        with self.assertRaises(DataValidationError):
            applied_threshold(self.appeared, "no such measure")

    def test_statistic_shifts_have_one_row_per_tracked_cluster_and_feature(self):
        table = statistic_shifts(self.appeared)
        clusters = self.appeared.details["clusters"]
        tracked = clusters.loc[clusters["status"] == "tracked", "cluster"]

        self.assertEqual(list(table.columns), ["cluster", "feature", *STATISTICS])
        self.assertEqual(len(table), 2 * len(tracked))
        self.assertEqual(set(table["cluster"]), set(tracked))
        self.assertEqual(set(table["feature"]), {"x0", "x1"})
        evidence = self.appeared.evidence
        row = table.iloc[0]
        value = evidence[
            (evidence["cluster"] == row["cluster"]) & (evidence["feature"] == row["feature"]) & (evidence["measure"] == "std")
        ]["value"].iloc[0]
        self.assertEqual(row["std"], value)


@unittest.skipUnless(HAS_PLOTS, "matplotlib or seaborn not installed")
class TestPermutationHistogram(unittest.TestCase):
    def tearDown(self):
        plt.close("all")

    def test_the_histogram_shows_the_permuted_and_the_observed_strength(self):
        result = _detect({0: [*CENTERS[0], (0, 8)], 1: CENTERS[1]}, n_permutations=10)

        fig = plot_permutation_histogram(result)

        self.assertIsInstance(fig, Figure)
        ax = fig.axes[0]
        self.assertEqual(sum(patch.get_height() for patch in ax.patches), 10)
        self.assertEqual(ax.lines[0].get_xdata()[0], result.strength)
        self.assertEqual(ax.get_title(), "Permutation test")

    def test_it_draws_on_given_axes(self):
        result = _detect({0: [*CENTERS[0], (0, 8)], 1: CENTERS[1]}, n_permutations=10)
        fig, ax = plt.subplots()

        self.assertIs(plot_permutation_histogram(result, ax=ax), fig)

    def test_a_result_without_permutations_is_rejected(self):
        with self.assertRaises(DataValidationError):
            plot_permutation_histogram(_detect(CENTERS))


if __name__ == "__main__":
    unittest.main()
