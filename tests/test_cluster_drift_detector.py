"""Tests for class handling, the drift criteria and the contract of the cluster drift detector."""

import importlib.util
import os
import pickle
import subprocess
import sys
import textwrap
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.preprocessing import StandardScaler

from stride.base import Layer
from stride.exceptions import ConfigurationError, DimensionalityError
from stride.results import EVIDENCE_COLUMNS, DetectionResult, Explanation
from stride.xai.clustering import ClusterDriftDetector, cluster_statistics
from stride.xai.clustering._comparison import CRITERIA, Settings, drift_strength, measure_clusters
from stride.xai.clustering.matching import merge_clusters

HAS_PYCLUSTERING = importlib.util.find_spec("pyclustering") is not None
HAS_MATPLOTLIB = importlib.util.find_spec("matplotlib") is not None and importlib.util.find_spec("seaborn") is not None
SRC_DIR = Path(__file__).resolve().parents[1] / "src"

CENTERS_A = [(0, 0), (0, 4)]
CENTERS_B = [(8, 0), (8, 4), (8, 8)]


def _make_blobs(centers_per_class: dict, n_per_blob: int, seed: int) -> tuple[pd.DataFrame, np.ndarray]:
    """Well-separated 2-D Gaussian blobs, shuffled so class samples are interleaved."""
    rng = np.random.default_rng(seed)
    X, y = [], []
    for klass, centers in centers_per_class.items():
        for center in centers:
            X.append(rng.normal(center, 0.2, size=(n_per_blob, 2)))
            y.extend([klass] * n_per_blob)
    X = np.vstack(X)
    y = np.array(y)
    order = rng.permutation(len(y))
    return pd.DataFrame(X[order], columns=["x0", "x1"]), y[order]


def _windows(centers_before: dict, centers_after: dict) -> tuple[pd.DataFrame, np.ndarray, pd.DataFrame, np.ndarray]:
    return (*_make_blobs(centers_before, n_per_blob=60, seed=0), *_make_blobs(centers_after, n_per_blob=60, seed=1))


def _detect(centers_before: dict, centers_after: dict, **kwargs) -> tuple[ClusterDriftDetector, tuple, DetectionResult]:
    data = _windows(centers_before, centers_after)
    detector = ClusterDriftDetector(**kwargs)
    return detector, data, detector.detect(*data)


def _status(result: DetectionResult) -> dict[int, str]:
    clusters = result.details["clusters"]
    return dict(zip(clusters["cluster"], clusters["status"]))


def _same_partition(a: np.ndarray, b: np.ndarray) -> bool:
    """Whether two label arrays describe the same partition up to renaming."""
    return len(set(zip(a, b))) == len(set(a)) == len(set(b))


def _assert_labels_follow_class_clustering(test: unittest.TestCase, detector, data, result) -> None:
    """Cluster labels must be derived from each class's own samples.

    The reference window is always partitioned exactly as X-Means partitions that
    class alone.  The detection window is, in ``"independent"`` matching, likewise its own
    X-Means partition; in ``"reference"`` matching every new sample that is not in an
    appeared cluster carries the nearest reference cluster *of its own class*.
    """
    from stride.xai.clustering.xmeans import reshape_clusters, run_xmeans

    X_before, y_before, X_after, y_after = data
    scaler = StandardScaler().fit(X_before)
    X_old, X_new = scaler.transform(X_before), scaler.transform(X_after)
    labels_old, labels_new = result.details["cluster_labels_before"], result.details["cluster_labels_after"]

    blocks = [(X_old, y_before, labels_old, True), (X_new, y_after, labels_new, detector.matching == "independent")]
    for X, y, labels, own_clustering in blocks:
        for klass in np.unique(y):
            mask = y == klass
            if own_clustering:
                _, clusters = run_xmeans(X[mask], detector.k_init, detector.k_max, detector.random_state)
                test.assertTrue(
                    _same_partition(labels[mask], reshape_clusters(clusters)),
                    f"cluster labels of class {klass!r} do not match its own clustering",
                )
                continue

            old_ids = set(labels_old[y_before == klass])
            tracked = [k for k in sorted(old_ids) if k in set(labels[mask])]
            in_tracked = np.isin(labels[mask], tracked)
            if not tracked:
                continue
            centers = np.array([X_old[labels_old == k].mean(axis=0) for k in tracked])
            nearest = np.asarray(tracked)[np.linalg.norm(X[mask][:, None] - centers[None], axis=2).argmin(axis=1)]
            test.assertTrue(
                np.array_equal(labels[mask][in_tracked], nearest[in_tracked]),
                f"new samples of class {klass!r} are not assigned to their nearest reference cluster",
            )


def _settings(**changes) -> Settings:
    values = {
        "k_init": 2,
        "k_max": 10,
        "thr_clusters": 1,
        "thr_centroid_shift": 0.15,
        "thr_centroid_disappear": 0.5,
        "thr_desc_stats": 0.2,
        "thr_spread": 0.1,
        "weights": (0.4, 0.25, 0.25, 0.1),
        "random_state": 42,
        "matching": "reference",
        "alpha": None,
        "xmeans_repeat": 1,
        "novelty_quantile": 0.95,
    }
    return Settings(**{**values, **changes})


def _measure(X_before, X_after, labels_before, labels_after, y_before=None, y_after=None, **changes):
    """Measure hand-made clusters, by default all of one class."""
    X_before, X_after = np.asarray(X_before, dtype=float), np.asarray(X_after, dtype=float)
    y_before = np.zeros(len(X_before), dtype=int) if y_before is None else np.asarray(y_before)
    y_after = np.zeros(len(X_after), dtype=int) if y_after is None else np.asarray(y_after)
    classes = sorted(set(y_before.tolist()) | set(y_after.tolist()))
    names = [f"f{i}" for i in range(X_before.shape[1])]
    labels = np.asarray(labels_before), np.asarray(labels_after)
    return measure_clusters(X_before, y_before, X_after, y_after, *labels, classes, names, _settings(**changes))


class TestMergeClusters(unittest.TestCase):
    def test_follows_given_class_order(self):
        y = np.array(["a", "b", "a", "b", "b"])
        # outer order: "b" first, then "a" (not sorted)
        clusters = [[[0, 2], [1]], [[0], [1]]]  # class "b": 2 clusters, class "a": 2 clusters

        labels = merge_clusters(clusters, y, classes=["b", "a"])

        np.testing.assert_array_equal(labels, [2, 0, 3, 1, 0])

    def test_class_absent_from_block(self):
        y = np.array([0, 0, 0])
        clusters = [[[0, 1], [2]], []]  # class 1 has no samples in this block

        labels = merge_clusters(clusters, y, classes=[0, 1])

        np.testing.assert_array_equal(labels, [0, 0, 1])

    def test_rejects_mismatched_classes(self):
        with self.assertRaises(ValueError):
            merge_clusters([[[0]]], np.array([0]), classes=[0, 1])


class TestClusterStatistics(unittest.TestCase):
    def test_change_is_absolute_difference_on_standardised_data(self):
        # Features are standardised, so a mean moving from 0.01 to 0.11 is a 0.1-sigma
        # change; a relative change would report it as +1000%.
        X_old = np.array([[0.0], [0.02]])
        X_new = np.array([[0.1], [0.12]])
        labels = np.array([0, 0])

        table = cluster_statistics(X_old, X_new, labels, labels, ["f"]).set_index("statistic")

        self.assertEqual(list(table.columns), ["cluster", "feature", "before", "after", "change"])
        self.assertAlmostEqual(table.loc["mean", "change"], 0.1)
        self.assertAlmostEqual(table.loc["median", "change"], 0.1)
        self.assertAlmostEqual(table.loc["std", "change"], 0.0)
        self.assertAlmostEqual(table.loc["mean", "before"], 0.01)

    def test_feature_names_come_from_the_frame_or_are_numbered(self):
        frame = pd.DataFrame({"a": [0.0, 1.0], "b": [2.0, 3.0]})
        labels = np.array([0, 0])

        self.assertEqual(list(cluster_statistics(frame, frame, labels, labels)["feature"].unique()), ["a", "b"])
        self.assertEqual(
            list(cluster_statistics(frame.to_numpy(), frame.to_numpy(), labels, labels)["feature"].unique()), ["x0", "x1"]
        )

    def test_cluster_missing_from_one_window_has_no_change(self):
        X = np.array([[0.0], [1.0], [5.0], [6.0]])

        table = cluster_statistics(X, X[:2], np.array([0, 0, 1, 1]), np.array([0, 0]), ["f"])

        gone = table[table["cluster"] == 1]
        self.assertTrue(gone["before"].notna().all())
        self.assertTrue(gone["after"].isna().all())
        self.assertTrue(gone["change"].isna().all())


class TestCriteria(unittest.TestCase):
    """The four criteria on hand-made clusters, so no clustering library is needed."""

    def test_single_sample_cluster_in_the_reference_window(self):
        # A cluster of one sample has no spread; the change is then absolute instead of a division by zero.
        comparison = _measure([[0.0, 0.0]], [[0.0, 0.0], [1.0, 0.0]], [0], [0, 0])

        spread = next(row for row in comparison.evidence if row["measure"] == "spread")
        self.assertAlmostEqual(spread["value"], 0.5)
        self.assertEqual((spread["before"], spread["after"]), (0.0, 0.5))

    def test_statistic_that_cannot_be_computed_is_not_counted(self):
        # The standard deviation of one sample is missing, so it is neither flagged nor evaluated.
        comparison = _measure([[0.0]], [[0.5], [0.5]], [0], [0, 0])

        rows = {row["measure"]: row for row in comparison.evidence}
        self.assertTrue(np.isnan(rows["std"]["value"]))
        self.assertFalse(rows["std"]["flagged"])
        self.assertTrue(rows["mean"]["flagged"])
        statistics = next(c for c in comparison.criteria if c["criterion"] == "statistics")
        self.assertEqual((statistics["n_evaluated"], statistics["n_flagged"]), (2, 2))

    def test_a_decrease_is_flagged_like_an_increase(self):
        X = np.array([[0.0], [0.2]])
        up = {row["measure"]: row for row in _measure(X, X + 0.5, [0, 0], [0, 0]).evidence}
        down = {row["measure"]: row for row in _measure(X, X - 0.5, [0, 0], [0, 0]).evidence}

        self.assertTrue(up["mean"]["flagged"] and down["mean"]["flagged"])
        self.assertAlmostEqual(down["mean"]["value"], -0.5)
        self.assertTrue(up["centroid_shift"]["flagged"] and down["centroid_shift"]["flagged"])

    def test_appeared_and_disappeared_clusters_count_once(self):
        X_before = np.array([[0.0], [0.1], [5.0], [5.1]])
        X_after = np.array([[0.0], [0.1], [9.0], [9.1]])

        comparison = _measure(X_before, X_after, [0, 0, 1, 1], [0, 0, 2, 2])

        self.assertEqual([c["status"] for c in comparison.clusters], ["tracked", "disappeared", "appeared"])
        count = comparison.evidence[0]
        self.assertEqual((count["measure"], count["value"], count["before"], count["after"]), ("cluster_count", 2.0, 2.0, 2.0))
        for row in comparison.evidence:
            if row["cluster"] in (1, 2):
                self.assertTrue(np.isnan(row["value"]), row)
                self.assertFalse(row["flagged"])
        evaluated = {c["criterion"]: c["n_evaluated"] for c in comparison.criteria}
        self.assertEqual(evaluated, {"cluster_count": 1, "statistics": 3, "centroid_shift": 1, "spread": 1})
        # The statistics of the two clusters are still reported for the window they exist in.
        gone = next(row for row in comparison.evidence if row["cluster"] == 1 and row["measure"] == "mean")
        self.assertAlmostEqual(gone["before"], 5.05)
        self.assertTrue(np.isnan(gone["after"]))

    def test_strength_is_the_weighted_share_of_flagged_measurements(self):
        rows = [
            {"measure": "cluster_count", "value": 1.0, "flagged": True},
            {"measure": "cluster_count", "value": 0.0, "flagged": False},
            {"measure": "mean", "value": 0.5, "flagged": True},
            {"measure": "median", "value": 0.0, "flagged": False},
            {"measure": "std", "value": np.nan, "flagged": False},
            {"measure": "std", "value": 0.0, "flagged": False},
            {"measure": "std", "value": 0.0, "flagged": False},
            {"measure": "centroid_shift", "value": 1.0, "flagged": True},
            {"measure": "spread", "value": 0.0, "flagged": False},
        ]

        criteria, strength = drift_strength(rows, (0.4, 0.25, 0.25, 0.1))

        self.assertEqual([c["criterion"] for c in criteria], list(CRITERIA))
        self.assertEqual([c["n_evaluated"] for c in criteria], [2, 4, 1, 1])
        self.assertAlmostEqual(strength, 0.4 * 0.5 + 0.25 * 0.25 + 0.25 * 1.0 + 0.1 * 0.0)

    def test_criterion_without_measurements_does_not_dilute_the_strength(self):
        rows = [{"measure": "cluster_count", "value": 2.0, "flagged": True}]

        criteria, strength = drift_strength(rows, (0.4, 0.25, 0.25, 0.1))

        self.assertAlmostEqual(strength, 1.0)
        self.assertEqual([c["effective_weight"] for c in criteria], [1.0, 0.0, 0.0, 0.0])
        self.assertTrue(np.isnan(criteria[1]["flagged_share"]))

    def test_significance_level_removes_flags_of_small_clusters(self):
        rng = np.random.default_rng(0)
        X_before, X_after = rng.normal(0, 1, size=(8, 2)), rng.normal(0.4, 1, size=(8, 2))
        labels = np.zeros(8, dtype=int)

        plain = _measure(X_before, X_after, labels, labels)
        tested = _measure(X_before, X_after, labels, labels, alpha=0.01)

        self.assertGreater(sum(row["flagged"] for row in plain.evidence), sum(row["flagged"] for row in tested.evidence))
        centroid = next(row for row in tested.evidence if row["measure"] == "centroid_shift")
        self.assertTrue(0 < centroid["p_value"] <= 1)
        self.assertTrue(all(np.isnan(row["p_value"]) for row in plain.evidence))


@unittest.skipUnless(HAS_PYCLUSTERING, "pyclustering not installed")
class TestClusterDriftDetectorContract(unittest.TestCase):
    def setUp(self):
        self.data = _windows({0: CENTERS_A, 1: CENTERS_B}, {0: CENTERS_A + [(0, 8)], 1: CENTERS_B})

    def test_identity_and_layers(self):
        self.assertEqual(ClusterDriftDetector.name, "cluster_drift_detector")
        self.assertEqual(ClusterDriftDetector.display_name, "Cluster Drift Detector")
        self.assertEqual(ClusterDriftDetector.layers(), (Layer.DATA, Layer.EXPLANATION))

    def test_parameters_work_as_in_scikit_learn(self):
        detector = ClusterDriftDetector(k_max=6, n_permutations=0)

        self.assertEqual(detector.get_params()["k_max"], 6)
        self.assertEqual(ClusterDriftDetector.default_params()["weights"], (0.4, 0.25, 0.25, 0.1))
        self.assertEqual(clone(detector).get_params(), detector.get_params())
        self.assertEqual(detector.set_params(alpha=0.01).alpha, 0.01)
        self.assertFalse(hasattr(detector, "result_"))

    def test_detect_returns_the_decision_with_its_evidence(self):
        detector = ClusterDriftDetector(n_permutations=10)

        result = detector.detect(*self.data)

        self.assertIsInstance(result, DetectionResult)
        self.assertIs(result, detector.result_)
        self.assertEqual(result.method, "cluster_drift_detector")
        self.assertIsInstance(result.drift, bool)
        self.assertEqual(
            list(result.evidence.columns), [*EVIDENCE_COLUMNS, "cluster", "before", "after", "threshold", "p_value"]
        )
        self.assertEqual(
            set(result.evidence["measure"]), {"cluster_count", "centroid_shift", "mean", "median", "std", "spread"}
        )
        self.assertEqual(
            set(result.details),
            {"criteria", "clusters", "centroids", "cluster_labels_before", "cluster_labels_after", "null_strengths"},
        )
        self.assertEqual(len(result.details["null_strengths"]), 10)
        self.assertIsNone(result.threshold)
        self.assertEqual(detector.feature_names_in_, ["x0", "x1"])
        self.assertEqual(detector.classes_, [0, 1])

    def test_strength_follows_from_the_criteria_table(self):
        result = ClusterDriftDetector(n_permutations=0).detect(*self.data)

        criteria = result.details["criteria"]
        self.assertEqual(list(criteria["criterion"]), ["cluster_count", "statistics", "centroid_shift", "spread"])
        self.assertAlmostEqual(result.strength, float((criteria["flagged_share"] * criteria["effective_weight"]).sum()))
        evaluated = result.evidence[result.evidence["value"].notna()]
        self.assertEqual(int(criteria["n_evaluated"].sum()), len(evaluated))
        self.assertEqual(int(criteria["n_flagged"].sum()), int(result.evidence["flagged"].sum()))

    def test_without_permutations_the_strength_is_compared_with_the_threshold(self):
        low = ClusterDriftDetector(n_permutations=0, decision_thr=0.1).detect(*self.data)
        high = ClusterDriftDetector(n_permutations=0, decision_thr=0.9).detect(*self.data)

        self.assertEqual(low.strength, high.strength)
        self.assertEqual((low.drift, high.drift), (True, False))
        self.assertEqual((low.threshold, high.threshold), (0.1, 0.9))
        self.assertIsNone(low.p_value)
        self.assertIsNone(low.details["null_strengths"])

    def test_tables_describe_every_cluster(self):
        result = ClusterDriftDetector(n_permutations=0).detect(*self.data)

        clusters, centroids = result.details["clusters"], result.details["centroids"]
        self.assertEqual(list(clusters["cluster"]), list(range(6)))
        self.assertEqual(list(clusters["status"]), ["tracked"] * 5 + ["appeared"])
        self.assertEqual(int(clusters["n_before"].sum()), len(self.data[0]))
        self.assertEqual(int(clusters["n_after"].sum()), len(self.data[2]))
        for label, rows in clusters.groupby("class"):
            self.assertAlmostEqual(rows["share_after"].sum(), 1.0)
        self.assertEqual(list(centroids.columns), ["x0", "x1"])
        self.assertEqual(centroids.index.names, ["cluster", "window"])
        self.assertTrue(centroids.loc[(5, "before")].isna().all())
        self.assertTrue(centroids.loc[(5, "after")].notna().all())
        self.assertEqual(len(result.details["cluster_labels_before"]), len(self.data[0]))
        self.assertEqual(str(result.evidence["cluster"].dtype), "Int64")

    def test_explain_describes_without_a_decision(self):
        detector = ClusterDriftDetector(n_permutations=10)

        explanation = detector.explain(*self.data)

        self.assertIsInstance(explanation, Explanation)
        self.assertIs(explanation, detector.explanation_)
        self.assertFalse(hasattr(detector, "result_"))
        self.assertEqual(list(explanation.tables), ["clusters", "evidence", "centroids", "criteria"])
        self.assertEqual(explanation.plots, ["changes", "clusters", "centroids", "feature_shifts"])
        self.assertEqual(list(explanation.to_frame()["status"]), ["tracked"] * 5 + ["appeared"])

    def test_detect_fills_the_explanation_with_the_same_tables(self):
        detector = ClusterDriftDetector(n_permutations=0)
        explained = detector.explain(*self.data)

        result = detector.detect(*self.data)

        self.assertIsNot(detector.explanation_, explained)
        pd.testing.assert_frame_equal(detector.explanation_.tables["evidence"], result.evidence)
        pd.testing.assert_frame_equal(explained.tables["clusters"], result.details["clusters"])
        self.assertEqual(explained.details["strength"], result.strength)

    @unittest.skipUnless(HAS_MATPLOTLIB, "matplotlib and seaborn not installed")
    def test_explanation_draws_its_figures(self):
        import matplotlib.pyplot as plt
        from matplotlib.figure import Figure

        explanation = ClusterDriftDetector().explain(*self.data)

        for name in explanation.plots:
            with self.subTest(figure=name):
                self.assertIsInstance(explanation.plot(name), Figure)
        self.assertIsInstance(explanation.plot("feature_shifts", statistic="std"), Figure)
        plt.close("all")

    def test_one_detector_is_reused_for_several_window_pairs(self):
        detector = ClusterDriftDetector(n_permutations=0)
        same = _windows({0: CENTERS_A, 1: CENTERS_B}, {0: CENTERS_A, 1: CENTERS_B})

        first = detector.detect(*self.data)
        second = detector.detect(*same)
        again = detector.detect(*self.data)

        self.assertGreater(first.strength, second.strength)
        self.assertEqual(first.strength, again.strength)
        pd.testing.assert_frame_equal(first.evidence, again.evidence)

    def test_arrays_and_frames_give_the_same_result(self):
        X_before, y_before, X_after, y_after = self.data
        detector = ClusterDriftDetector(n_permutations=5)

        frames = detector.detect(X_before, pd.Series(y_before), X_after, pd.Series(y_after))
        arrays = detector.detect(X_before.to_numpy(), y_before.tolist(), X_after.to_numpy(), y_after.tolist())

        self.assertEqual((frames.strength, frames.p_value), (arrays.strength, arrays.p_value))
        np.testing.assert_array_equal(frames.details["cluster_labels_after"], arrays.details["cluster_labels_after"])

    def test_the_inputs_are_not_changed(self):
        X_before, y_before, X_after, y_after = self.data
        copies = X_before.copy(), y_before.copy(), X_after.copy(), y_after.copy()

        ClusterDriftDetector(n_permutations=3).detect(X_before, y_before, X_after, y_after)

        pd.testing.assert_frame_equal(X_before, copies[0])
        pd.testing.assert_frame_equal(X_after, copies[2])
        np.testing.assert_array_equal(y_before, copies[1])
        np.testing.assert_array_equal(y_after, copies[3])

    def test_the_result_can_be_pickled(self):
        detector = ClusterDriftDetector(n_permutations=3)
        result = detector.detect(*self.data)

        restored = pickle.loads(pickle.dumps((result, detector.explanation_)))

        self.assertEqual(restored[0].strength, result.strength)
        self.assertEqual(restored[1].plots, detector.explanation_.plots)

    def test_windows_with_different_features_raise(self):
        X_before, y_before, X_after, y_after = self.data

        with self.assertRaises(DimensionalityError):
            ClusterDriftDetector().detect(X_before, y_before, X_after[["x0"]], y_after)

    def test_a_wrong_parameter_is_reported_when_the_analysis_runs(self):
        wrong = (
            {"matching": "nope"},
            {"alpha": 1.5},
            {"n_permutations": -1},
            {"permutation_alpha": 0},
            {"novelty_quantile": 1},
            {"k_init": 0},
            {"k_max": 1},
            {"xmeans_repeat": 0},
            {"thr_centroid_disappear": 0.1},
            {"weights": (1, 1, 1)},
            {"weights": (0, 0, 0, 0)},
            {"weights": (1, -1, 1, 1)},
            {"decision_thr": 2},
        )
        for kwargs in wrong:
            with self.subTest(**kwargs):
                detector = ClusterDriftDetector(**kwargs)
                with self.assertRaises(ConfigurationError):
                    detector.detect(*self.data)
                with self.assertRaises(ValueError):
                    detector.explain(*self.data)


@unittest.skipUnless(HAS_PYCLUSTERING, "pyclustering not installed")
class TestClusterDriftDetectorScoring(unittest.TestCase):
    def test_spread_is_reported_for_every_cluster(self):
        centers = {0: CENTERS_A, 1: CENTERS_B}
        _, _, result = _detect(centers, centers)

        clusters = result.details["clusters"]
        self.assertTrue(clusters[["spread_before", "spread_after", "spread_change"]].notna().all().all())
        expected = (clusters["spread_after"] - clusters["spread_before"]) / clusters["spread_before"]
        np.testing.assert_allclose(clusters["spread_change"], expected)

    def test_appeared_cluster_counts_only_towards_cluster_count(self):
        _, _, result = _detect(
            {0: CENTERS_A, 1: CENTERS_B},
            {0: CENTERS_A + [(0, 8)], 1: CENTERS_B},  # class 0 gains a far-away blob
        )

        status = _status(result)
        appeared = {k for k, v in status.items() if v == "appeared"}
        self.assertTrue(appeared)
        self.assertIn("tracked", status.values())
        evidence = result.evidence
        counts = evidence[evidence["measure"] == "cluster_count"].set_index("class")
        self.assertTrue(counts.loc[0, "flagged"])
        self.assertFalse(counts.loc[1, "flagged"])
        of_appeared = evidence[evidence["cluster"].isin(appeared)]
        self.assertFalse(of_appeared.empty)
        self.assertTrue(of_appeared["value"].isna().all())
        self.assertFalse(of_appeared["flagged"].any())

    def test_complete_structural_change_is_full_strength_drift(self):
        # Every cluster of every class moves far away, so no cluster can be matched and
        # only the cluster-count criterion has anything to evaluate. Criteria with no
        # evaluations must not dilute the score.
        far_a = [(x, y + 20) for x, y in CENTERS_A]
        far_b = [(x, y + 20) for x, y in CENTERS_B]
        _, _, result = _detect({0: CENTERS_A, 1: CENTERS_B}, {0: far_a, 1: far_b})

        self.assertNotIn("tracked", _status(result).values())
        self.assertAlmostEqual(result.strength, 1.0, places=6)
        self.assertTrue(result.drift)
        self.assertEqual(list(result.details["criteria"]["effective_weight"]), [1.0, 0.0, 0.0, 0.0])

    def test_reference_clusters_are_numbered_before_new_ones(self):
        # Class 0 gains a blob, so a new cluster appears in the first class; its ID must not
        # interrupt the numbering of the reference clusters of the following classes.
        for matching in ("reference", "independent"):
            with self.subTest(matching=matching):
                _, _, result = _detect(
                    {0: CENTERS_A, 1: CENTERS_B},
                    {0: CENTERS_A + [(0, 8)], 1: CENTERS_B},
                    matching=matching,
                    n_permutations=0,
                )

                old_ids = sorted(set(result.details["cluster_labels_before"]))
                new_only = sorted(set(result.details["cluster_labels_after"]) - set(old_ids))
                self.assertEqual(old_ids, list(range(len(old_ids))))
                self.assertTrue(new_only)
                self.assertEqual(new_only, list(range(len(old_ids), len(old_ids) + len(new_only))))
                self.assertEqual(sorted(_status(result)), old_ids + new_only)

    def test_no_drift_on_identical_blocks(self):
        X, y = _make_blobs({0: CENTERS_A, 1: CENTERS_B}, n_per_blob=60, seed=0)

        result = ClusterDriftDetector().detect(X, y, X.copy(), y.copy())

        self.assertFalse(result.drift)
        self.assertAlmostEqual(result.strength, 0.0, places=6)
        self.assertEqual(result.p_value, 1.0)


@unittest.skipUnless(HAS_PYCLUSTERING, "pyclustering not installed")
class TestRunXMeansSmallInput(unittest.TestCase):
    def test_empty_input(self):
        from stride.xai.clustering.xmeans import run_xmeans

        centers, clusters = run_xmeans(np.empty((0, 3)), k_init=2, k_max=10)

        self.assertEqual(centers.shape, (0, 3))
        self.assertEqual(clusters, [])

    def test_fewer_samples_than_k_init(self):
        from stride.xai.clustering.xmeans import run_xmeans

        X = np.array([[1.0, 2.0, 3.0]])
        centers, clusters = run_xmeans(X, k_init=2, k_max=10)

        np.testing.assert_array_equal(centers, X)
        self.assertEqual(clusters, [[0]])


@unittest.skipUnless(HAS_PYCLUSTERING, "pyclustering not installed")
class TestClusterDriftDetectorClasses(unittest.TestCase):
    def test_labels_when_set_order_differs_from_sorted_order(self):
        # In CPython set({1, 8}) iterates as [8, 1], unlike sorted order [1, 8].
        centers = {1: CENTERS_A, 8: CENTERS_B}
        for matching in ("reference", "independent"):
            with self.subTest(matching=matching):
                _assert_labels_follow_class_clustering(self, *_detect(centers, centers, matching=matching, n_permutations=0))

    def test_string_labels_independent_of_hash_seed(self):
        # The iteration order of a set of strings depends on PYTHONHASHSEED, so the
        # check runs in fresh interpreters with several seeds.
        script = textwrap.dedent(
            f"""
            import sys, unittest
            sys.path.insert(0, {str(Path(__file__).resolve().parent)!r})
            from test_cluster_drift_detector import (
                CENTERS_A, CENTERS_B, _assert_labels_follow_class_clustering, _detect,
            )
            for centers in (
                {{"cat": CENTERS_A, "dog": CENTERS_B}},  # classes of different size
                {{"cat": CENTERS_A, "dog": CENTERS_B[:2]}},  # classes of equal size
            ):
                _assert_labels_follow_class_clustering(unittest.TestCase(), *_detect(centers, centers))
            """
        )
        env = os.environ.copy()
        env["PYTHONPATH"] = os.pathsep.join(filter(None, [str(SRC_DIR), env.get("PYTHONPATH")]))
        for seed in range(6):
            with self.subTest(PYTHONHASHSEED=seed):
                env["PYTHONHASHSEED"] = str(seed)
                result = subprocess.run([sys.executable, "-c", script], env=env, capture_output=True, text=True)
                self.assertEqual(result.returncode, 0, result.stderr[-2000:])

    def test_class_only_in_new_block(self):
        detector, data, result = _detect({0: CENTERS_A}, {0: CENTERS_A, 1: CENTERS_B})

        _assert_labels_follow_class_clustering(self, detector, data, result)
        clusters = result.details["clusters"]
        new_class = clusters[clusters["class"] == 1]
        self.assertFalse(new_class.empty)
        self.assertEqual(set(new_class["status"]), {"appeared"})
        self.assertEqual(set(new_class["share_before"]), {0.0})
        counts = result.evidence[result.evidence["measure"] == "cluster_count"].set_index("class")
        self.assertTrue(counts.loc[1, "flagged"])
        self.assertEqual(detector.classes_, [0, 1])

    def test_class_only_in_old_block(self):
        detector, data, result = _detect({0: CENTERS_A, 1: CENTERS_B}, {0: CENTERS_A})

        _assert_labels_follow_class_clustering(self, detector, data, result)
        clusters = result.details["clusters"]
        old_class = clusters[clusters["class"] == 1]
        self.assertFalse(old_class.empty)
        self.assertEqual(set(old_class["status"]), {"disappeared"})
        counts = result.evidence[result.evidence["measure"] == "cluster_count"].set_index("class")
        self.assertTrue(counts.loc[1, "flagged"])

    def test_class_with_single_sample(self):
        X_old, y_old = _make_blobs({0: CENTERS_A}, n_per_blob=60, seed=0)
        X_new, y_new = _make_blobs({0: CENTERS_A}, n_per_blob=60, seed=1)
        y_old[0] = 1
        y_new[0] = 1

        result = ClusterDriftDetector().detect(X_old, y_old, X_new, y_new)

        self.assertIn(1, set(result.details["clusters"]["class"]))
        single = result.evidence[(result.evidence["class"] == 1) & (result.evidence["measure"] == "std")]
        self.assertTrue(single["value"].isna().all())


if __name__ == "__main__":
    unittest.main()
