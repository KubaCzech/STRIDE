"""Characterisation tests of the recurring-concept analysis (`stride.recurrence`).

They record what the code does today, on a stream whose concepts are far apart, so that the
refactoring of the public API cannot change the behaviour unnoticed.
"""

import contextlib
import io
import unittest

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.figure import Figure
from river import forest

from stride import recurrence
from stride.base import Layer
from stride.exceptions import ConfigurationError, DataValidationError, DimensionalityError
from stride.recurrence import (
    MEASURES,
    WINDOW_MEASURES,
    FullWindowStorage,
    RecurringConceptAnalyzer,
    cluster_windows,
    get_drift_from_clusters,
)
from stride.recurrence.methods import (
    clustered_labels_accuracy,
    create_prototypes_for_stream,
    median_mask,
    median_mask_2d,
    prepare_dataset_from_generator,
    threshold_test,
)
from stride.recurrence.visualization import (
    describe_window,
    plot_cluster_timeline,
    plot_distance_matrix,
    plot_distance_to_all_windows,
    plot_prototype_comparison,
    plot_threshold_analysis_results,
)
from stride.results import Explanation

try:
    import hdbscan  # noqa: F401

    HAS_HDBSCAN = True
except ImportError:
    HAS_HDBSCAN = False

try:
    import plotly  # noqa: F401

    HAS_PLOTLY = True
except ImportError:
    HAS_PLOTLY = False

WINDOW = 100
CONCEPTS = list("AAAABBBBAAAA")
DISTANCES = ["centroid_displacement", "minimal_distance"]
SIMILARITIES = ["mutual_information", "rand_index", "completeness", "fowlkes_mallows"]


def _recurring_stream(seed: int = 0) -> tuple[pd.DataFrame, pd.Series]:
    """Two classes in two concepts, A then B then A again; the concepts lie far apart."""
    rng = np.random.default_rng(seed)
    centres = {"A": np.array([[0.0, 0.0], [3.0, 3.0]]), "B": np.array([[6.0, -3.0], [9.0, 0.0]])}
    X, y = [], []
    for concept in CONCEPTS:
        labels = rng.integers(0, 2, WINDOW)
        X.append(centres[concept][labels] + rng.normal(0, 0.5, (WINDOW, 2)))
        y.append(labels)
    return pd.DataFrame(np.vstack(X), columns=["f0", "f1"]), pd.Series(np.concatenate(y))


def _block_matrix() -> pd.DataFrame:
    """A distance matrix of twelve windows in the concepts of `CONCEPTS`: 0.1 within, 0.9 between."""
    same = np.array([[a == b for b in CONCEPTS] for a in CONCEPTS])
    matrix = np.where(same, 0.1, 0.9)
    np.fill_diagonal(matrix, 0.0)
    return pd.DataFrame(matrix)


def _mean_within_and_between(matrix: pd.DataFrame) -> tuple[float, float]:
    n = len(CONCEPTS)
    within = [matrix.iloc[i, j] for i in range(n) for j in range(n) if i != j and CONCEPTS[i] == CONCEPTS[j]]
    between = [matrix.iloc[i, j] for i in range(n) for j in range(n) if CONCEPTS[i] != CONCEPTS[j]]
    return float(np.mean(within)), float(np.mean(between))


class TestMedianFilters(unittest.TestCase):
    def test_median_mask_removes_a_single_spike(self):
        np.testing.assert_array_equal(median_mask([1, 1, 9, 1, 1], k=3), [1, 1, 1, 1, 1])

    def test_median_mask_keeps_length_and_dtype(self):
        result = median_mask(np.array([1.0, 2.0, 3.0, 4.0]), k=3)

        np.testing.assert_allclose(result, [1.0, 2.0, 3.0, 4.0])
        self.assertEqual(result.dtype, np.float64)

    def test_median_mask_2d_removes_a_single_spike(self):
        matrix = np.zeros((5, 5))
        matrix[2, 2] = 9.0

        np.testing.assert_array_equal(median_mask_2d(matrix), np.zeros((5, 5)))

    def test_median_mask_2d_with_unit_kernel_is_the_identity(self):
        matrix = np.arange(12.0).reshape(3, 4)

        np.testing.assert_array_equal(median_mask_2d(matrix, ky=1, kx=1), matrix)

    def test_median_mask_2d_rejects_even_kernels(self):
        with self.assertRaises(ValueError):
            median_mask_2d(np.zeros((4, 4)), ky=2, kx=3)


class TestClusterLabels(unittest.TestCase):
    def test_drift_is_reported_where_the_cluster_changes(self):
        self.assertEqual(get_drift_from_clusters([0, 0, 1, 1, 0]), [2, 4])

    def test_outliers_do_not_start_a_drift(self):
        self.assertEqual(get_drift_from_clusters([0, -1, 0, -1, 1, 1]), [4])

    def test_accuracy_ignores_how_the_clusters_are_numbered(self):
        truth = np.array([0, 0, 0, 1, 1, 1])

        self.assertEqual(clustered_labels_accuracy(np.array([1, 1, 1, 0, 0, 0]), truth), 1.0)

    def test_accuracy_counts_outliers_as_errors_unless_excluded(self):
        truth = np.array([0, 0, 0, 1, 1, 1])
        labels = np.array([0, 0, -1, 1, 1, 1])

        self.assertAlmostEqual(clustered_labels_accuracy(labels, truth), 5 / 6)
        self.assertEqual(clustered_labels_accuracy(labels, truth, outliers_included=False), 1.0)

    @unittest.skipUnless(HAS_HDBSCAN, "hdbscan not installed")
    def test_cluster_windows_recovers_the_concepts_of_a_block_matrix(self):
        labels = cluster_windows(_block_matrix())

        self.assertEqual(len(set(labels)), 2)
        self.assertNotIn(-1, labels)
        self.assertEqual(clustered_labels_accuracy(labels, np.array([c == "B" for c in CONCEPTS], dtype=int)), 1.0)
        self.assertEqual(get_drift_from_clusters(labels), [4, 8])

    @unittest.skipUnless(HAS_HDBSCAN, "hdbscan not installed")
    def test_cluster_windows_with_a_median_filter(self):
        labels = cluster_windows(_block_matrix(), median_mask_width=3)

        self.assertEqual(len(labels), len(CONCEPTS))
        self.assertEqual(get_drift_from_clusters(labels), [4, 8])


class TestThresholdTest(unittest.TestCase):
    def setUp(self):
        self.results = threshold_test(_block_matrix(), CONCEPTS)

    def test_one_result_per_threshold(self):
        self.assertEqual(len(self.results), 200)
        self.assertEqual(set(self.results[0]), {"threshold", "accuracy", "precision", "recall", "fpr", "fnr", "f1"})
        self.assertEqual(self.results[0]["threshold"], 0.0)
        self.assertAlmostEqual(self.results[-1]["threshold"], 0.995)

    def test_a_threshold_between_the_two_distances_separates_the_concepts(self):
        between = [r for r in self.results if 0.1 < r["threshold"] < 0.9]

        self.assertTrue(between)
        for result in between:
            self.assertEqual(result["accuracy"], 1.0)
            self.assertEqual(result["f1"], 1.0)
            self.assertEqual(result["fpr"], 0.0)

    def test_a_threshold_below_every_distance_finds_no_similar_pair(self):
        self.assertEqual(self.results[0]["recall"], 0.0)
        self.assertLess(self.results[0]["accuracy"], 1.0)

    def test_plot_of_the_results(self):
        fig = plot_threshold_analysis_results(self.results)

        self.assertIsInstance(fig, Figure)
        self.assertEqual(len(fig.axes[0].lines), 6)
        plt.close(fig)


class TestPrepareDataset(unittest.TestCase):
    def test_frames_are_cut_into_windows_of_dicts(self):
        X, y = _recurring_stream()

        dataset = prepare_dataset_from_generator(X, y, WINDOW)

        self.assertEqual(len(dataset), len(CONCEPTS))
        x_block, y_block = dataset[0]
        self.assertEqual(len(x_block), WINDOW)
        self.assertEqual(len(y_block), WINDOW)
        self.assertEqual(set(x_block[0]), {"f0", "f1"})
        self.assertEqual(x_block[0]["f0"], X.iloc[0, 0])
        self.assertEqual(list(y_block), y.iloc[:WINDOW].tolist())

    def test_an_incomplete_last_window_is_dropped(self):
        X, y = _recurring_stream()

        dataset = prepare_dataset_from_generator(X.iloc[:250], y.iloc[:250], WINDOW)

        self.assertEqual(len(dataset), 2)

    def test_arrays_get_generated_feature_names(self):
        X, y = _recurring_stream()

        dataset = prepare_dataset_from_generator(X.to_numpy(), y.to_numpy(), WINDOW)

        self.assertEqual(set(dataset[0][0][0]), {"f0", "f1"})


class TestRecurringConceptPipeline(unittest.TestCase):
    """The whole analysis: prototypes per window, distances between windows, clusters of windows."""

    @classmethod
    def setUpClass(cls):
        X, y = _recurring_stream()
        cls.dataset = prepare_dataset_from_generator(X, y, WINDOW)
        cls.storage = FullWindowStorage()
        create_prototypes_for_stream(forest.ARFClassifier(seed=42, n_models=3), cls.storage, cls.dataset, verbose=False)

    def tearDown(self):
        plt.close("all")

    def test_every_window_is_stored_with_prototypes_of_both_classes(self):
        self.assertEqual(self.storage.get_all_iterations(), list(range(len(CONCEPTS))))
        for iteration in self.storage.get_all_iterations():
            x, y, prototypes, explainer = self.storage.get_window_data(iteration)
            self.assertEqual(len(x), WINDOW)
            self.assertEqual(len(y), WINDOW)
            self.assertEqual(set(prototypes), {0, 1})
            self.assertGreater(len(prototypes[0]), 0)
            self.assertGreater(len(prototypes[1]), 0)
            self.assertIsNone(explainer)
            self.assertFalse(self.storage.drift_detected[iteration])

    def test_an_unknown_window_raises(self):
        with self.assertRaises(ValueError):
            self.storage.get_window_data(99)

    def test_the_storage_keeps_copies(self):
        storage = FullWindowStorage()
        x, y = [{"f0": 1.0}], [0]
        prototypes = {0: [{"f0": 1.0}]}

        storage.store_window(0, x, y, prototypes, None, True)
        x[0]["f0"] = 5.0
        prototypes[0].append({"f0": 2.0})

        stored_x, _, stored_prototypes, _ = storage.get_window_data(0)
        self.assertEqual(stored_x[0]["f0"], 1.0)
        self.assertEqual(len(stored_prototypes[0]), 1)
        self.assertTrue(storage.drift_detected[0])

    def test_distance_matrices_separate_the_concepts(self):
        for measure in DISTANCES:
            with self.subTest(measure=measure):
                matrix = self.storage.compute_distance_matrix(measure=measure)

                self.assertEqual(matrix.shape, (len(CONCEPTS), len(CONCEPTS)))
                self.assertEqual(list(matrix.index), self.storage.get_all_iterations())
                np.testing.assert_allclose(matrix, matrix.T)
                np.testing.assert_array_equal(np.diag(matrix), 0.0)
                within, between = _mean_within_and_between(matrix)
                self.assertLess(within * 5, between)

    def test_similarity_measures_are_higher_within_a_concept(self):
        # These measures are similarities, yet `compute_distance_matrix` puts 0 on the diagonal for them too.
        for measure in SIMILARITIES:
            with self.subTest(measure=measure):
                matrix = self.storage.compute_distance_matrix(measure=measure)

                np.testing.assert_array_equal(np.diag(matrix), 0.0)
                within, between = _mean_within_and_between(matrix)
                self.assertGreater(within, between)

    def test_reassignment_impact_is_zero_within_a_concept_and_positive_between(self):
        self.assertEqual(self.storage.compare_two_windows(0, 1, measure="prototype_reassignment_impact"), 0.0)
        self.assertGreater(self.storage.compare_two_windows(0, 5, measure="prototype_reassignment_impact"), 0.0)

    def test_two_windows_compare_like_the_matrix(self):
        matrix = self.storage.compute_distance_matrix()

        self.assertAlmostEqual(self.storage.compare_two_windows(0, 5), matrix.loc[0, 5])
        self.assertAlmostEqual(self.storage.compare_two_windows(5, 0), matrix.loc[0, 5])

    def test_classwise_strategy_separates_the_concepts(self):
        for measure in DISTANCES:
            with self.subTest(measure=measure):
                within = self.storage.compare_two_windows(0, 1, measure=measure, strategy="class")
                between = self.storage.compare_two_windows(0, 5, measure=measure, strategy="class")

                self.assertLess(within * 5, between)

    def test_one_window_against_all(self):
        distances = self.storage.compare_window_to_all(0)

        self.assertIsInstance(distances, pd.Series)
        self.assertEqual(distances.name, "distance_from_0")
        self.assertEqual(list(distances.index), self.storage.get_all_iterations())
        self.assertEqual(distances[0], 0.0)
        concept_b = [i for i, concept in enumerate(CONCEPTS) if concept == "B"]
        concept_a = [i for i, concept in enumerate(CONCEPTS) if concept == "A" and i != 0]
        self.assertLess(distances[concept_a].max(), distances[concept_b].min())

    def test_comparing_windows_leaves_the_stored_prototypes_unchanged(self):
        # `minimal_distance` used to replace the stored lists of prototypes with data frames,
        # after which the prototype plots failed.
        for measure in DISTANCES + SIMILARITIES + ["prototype_reassignment_impact"]:
            for strategy in ("total", "class"):
                self.storage.compare_two_windows(0, 5, measure=measure, strategy=strategy)

        for iteration in (0, 5):
            for prototypes in self.storage.prototypes[iteration].values():
                self.assertIsInstance(prototypes, list)
                self.assertIsInstance(prototypes[0], dict)

    def test_an_unknown_measure_raises(self):
        with self.assertRaises(ConfigurationError):
            self.storage.compare_two_windows(0, 5, measure="no_such_measure")
        self.assertEqual(len(WINDOW_MEASURES), 7)

    @unittest.skipUnless(HAS_HDBSCAN, "hdbscan not installed")
    def test_clusters_of_windows_recover_the_recurring_concept(self):
        labels = cluster_windows(self.storage.compute_distance_matrix())

        self.assertEqual(labels[0], labels[-1])
        self.assertNotEqual(labels[0], labels[5])
        self.assertEqual(get_drift_from_clusters(labels), [4, 8])

    def test_the_run_is_reproducible(self):
        storage = FullWindowStorage()
        create_prototypes_for_stream(forest.ARFClassifier(seed=42, n_models=3), storage, self.dataset, verbose=False)

        pd.testing.assert_frame_equal(storage.compute_distance_matrix(), self.storage.compute_distance_matrix())

    def test_progress_is_logged_only_when_verbose(self):
        output = io.StringIO()
        with contextlib.redirect_stdout(output), self.assertNoLogs("stride.recurrence", level="INFO"):
            self.storage.compute_distance_matrix()

        with (
            contextlib.redirect_stdout(output),
            self.assertLogs("stride.recurrence.full_window_storage", level="INFO") as logs,
        ):
            self.storage.compute_distance_matrix(verbose=True)

        self.assertIn("12x12", logs.output[0])
        # Nothing is printed: the library reports through `logging`.
        self.assertEqual(output.getvalue(), "")

    def test_the_selection_of_prototypes_logs_its_progress(self):
        storage = FullWindowStorage()
        with self.assertLogs("stride.recurrence.methods", level="INFO") as logs:
            create_prototypes_for_stream(forest.ARFClassifier(seed=42, n_models=3), storage, self.dataset[:2], verbose=True)

        self.assertIn("Window 0/2", logs.output[0])
        self.assertIn("Stored 2 windows", logs.output[-1])

    def test_prototype_comparison_plot(self):
        fig = plot_prototype_comparison(self.storage, [0, 5, 9])

        self.assertIsInstance(fig, Figure)
        self.assertEqual(len(fig.axes), 6)
        self.assertEqual([fig.axes[i].get_title() for i in range(3)], ["Window 0", "Window 5", "Window 9"])

    def test_distance_to_all_windows_plot(self):
        fig = plot_distance_to_all_windows(self.storage, 0, drift_windows=[4, 8], k_median=3)

        self.assertIsInstance(fig, Figure)
        ax = fig.axes[0]
        self.assertEqual(len(ax.lines[0].get_ydata()), len(CONCEPTS))
        self.assertEqual(len(ax.lines), 4)
        self.assertEqual(ax.get_title(), "Distance from Window 0 to All Other Windows")

    def test_distance_matrix_heatmap(self):
        fig = plot_distance_matrix(self.storage.compute_distance_matrix(), drift_windows=[4, 8], title="Distances")

        self.assertIsInstance(fig, Figure)
        self.assertEqual(fig.axes[0].get_title(), "Distances")
        self.assertEqual(len(fig.axes[0].lines), 4)

    def test_window_description_is_returned_as_text(self):
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            report = describe_window(self.storage, 0)

        self.assertEqual(output.getvalue(), "")
        self.assertIn("Window 0 - Detailed Analysis", report)
        self.assertIn("Total samples: 100", report)
        self.assertIn("Class 0", report)
        self.assertIn("Class 1", report)
        self.assertIn("Feature Statistics Across Prototypes", report)

    @unittest.skipUnless(HAS_PLOTLY, "plotly not installed")
    def test_cluster_timeline_plot(self):
        import plotly.graph_objects as go

        fig = plot_cluster_timeline(np.array([0, 0, 0, 0, 1, 1, 1, 1, 0, 0, 0, 0]), drift_windows=[4, 8], title="Timeline")

        self.assertIsInstance(fig, go.Figure)
        self.assertEqual(fig.layout.title.text, "Timeline")
        self.assertGreater(len(fig.data), 0)


@unittest.skipUnless(HAS_HDBSCAN, "hdbscan not installed")
class TestRecurringConceptAnalyzer(unittest.TestCase):
    """The analyzer runs the whole analysis in one call and returns it as tables."""

    @classmethod
    def setUpClass(cls):
        cls.X, cls.y = _recurring_stream()
        cls.model = forest.ARFClassifier(seed=42, n_models=3)
        cls.analyzer = RecurringConceptAnalyzer(window_size=WINDOW, model=cls.model)
        cls.explanation = cls.analyzer.explain(cls.X, cls.y)

    def tearDown(self):
        plt.close("all")

    def test_the_analyzer_belongs_to_the_explanation_layer(self):
        self.assertEqual(RecurringConceptAnalyzer.layers(), (Layer.EXPLANATION,))
        self.assertEqual(RecurringConceptAnalyzer.name, "recurring_concept_analyzer")
        self.assertEqual(RecurringConceptAnalyzer.display_name, "Recurring Concepts")
        self.assertEqual(RecurringConceptAnalyzer.default_params()["measure"], "centroid_displacement")
        self.assertEqual(MEASURES, ("centroid_displacement", "minimal_distance", "prototype_reassignment_impact"))

    def test_the_explanation_is_kept_and_names_its_parts(self):
        self.assertIsInstance(self.explanation, Explanation)
        self.assertIs(self.analyzer.explanation_, self.explanation)
        self.assertEqual(set(self.explanation.tables), {"windows", "concepts", "distances"})
        self.assertEqual(set(self.explanation.plots), {"timeline", "distance_matrix", "prototypes"})
        self.assertEqual(self.analyzer.n_windows_, 12)
        self.assertEqual(self.analyzer.feature_names_in_, ["f0", "f1"])
        self.assertEqual(self.analyzer.classes_, [0, 1])

    def test_the_windows_table_marks_the_change_and_the_return_of_a_concept(self):
        windows = self.explanation.to_frame("windows")

        self.assertEqual(list(windows.columns), ["window", "start", "end", "concept", "n_prototypes", "drift", "recurring"])
        self.assertEqual(windows["start"].tolist(), [i * WINDOW for i in range(12)])
        self.assertEqual(windows["end"].tolist(), [(i + 1) * WINDOW for i in range(12)])
        concepts = windows["concept"].tolist()
        self.assertEqual(len(set(concepts[:4] + concepts[8:])), 1)
        self.assertEqual(len(set(concepts[4:8])), 1)
        self.assertNotEqual(concepts[0], concepts[4])
        self.assertEqual(windows.index[windows["drift"]].tolist(), [4, 8])
        self.assertEqual(windows.index[windows["recurring"]].tolist(), [8])
        self.assertTrue((windows["n_prototypes"] >= 2).all())

    def test_the_concepts_table_counts_the_occurrences(self):
        concepts = self.explanation.to_frame("concepts").set_index("concept")
        first, second = self.explanation.details["labels"][0], self.explanation.details["labels"][4]

        self.assertEqual(len(concepts), 2)
        self.assertEqual(
            concepts.loc[first, ["n_windows", "occurrences", "first_window", "last_window"]].tolist(), [8, 2, 0, 11]
        )
        self.assertEqual(
            concepts.loc[second, ["n_windows", "occurrences", "first_window", "last_window"]].tolist(), [4, 1, 4, 7]
        )
        self.assertTrue(concepts.loc[first, "recurring"])
        self.assertFalse(concepts.loc[second, "recurring"])

    def test_the_details_give_the_drifts_and_the_steps_of_the_analysis(self):
        details = self.explanation.details

        self.assertEqual(details["drift_windows"], [4, 8])
        self.assertEqual(details["drift_positions"], [4 * WINDOW, 8 * WINDOW])
        self.assertIsInstance(details["storage"], FullWindowStorage)
        self.assertEqual(details["storage"].get_all_iterations(), list(range(12)))
        self.assertEqual((details["window_size"], details["n_dropped"]), (WINDOW, 0))
        self.assertEqual(details["feature_names"], ["f0", "f1"])

    def test_the_analyzer_equals_the_steps_run_by_hand(self):
        storage = FullWindowStorage()
        dataset = prepare_dataset_from_generator(self.X, self.y, WINDOW)
        create_prototypes_for_stream(forest.ARFClassifier(seed=42, n_models=3), storage, dataset, verbose=False)
        matrix = storage.compute_distance_matrix()

        pd.testing.assert_frame_equal(self.explanation.to_frame("distances"), matrix)
        self.assertEqual(self.explanation.details["labels"].tolist(), cluster_windows(matrix).tolist())

    def test_the_given_model_is_a_template(self):
        trained = self.explanation.details["model"]

        self.assertIsNot(trained, self.model)
        self.assertIsInstance(trained, forest.ARFClassifier)
        self.assertEqual(trained.n_models, 3)
        self.assertEqual(len(self.model), 0)
        self.assertGreater(len(trained), 0)

    def test_the_run_is_reproducible(self):
        again = RecurringConceptAnalyzer(window_size=WINDOW, model=self.model).explain(self.X, self.y)

        pd.testing.assert_frame_equal(again.to_frame("distances"), self.explanation.to_frame("distances"))
        pd.testing.assert_frame_equal(again.to_frame("windows"), self.explanation.to_frame("windows"))

    def test_arrays_and_incomplete_windows(self):
        analyzer = RecurringConceptAnalyzer(window_size=WINDOW, model=self.model)
        explanation = analyzer.explain(self.X.to_numpy()[:-30], self.y.to_numpy()[:-30])

        self.assertEqual(analyzer.feature_names_in_, ["x0", "x1"])
        self.assertEqual(len(explanation.to_frame("windows")), 11)
        self.assertEqual(explanation.details["n_dropped"], 70)
        np.testing.assert_allclose(
            explanation.to_frame("distances").to_numpy(), self.explanation.to_frame("distances").to_numpy()[:11, :11]
        )

    def test_other_measures_and_strategies(self):
        for params in ({"measure": "minimal_distance"}, {"strategy": "class"}, {"median_filter_width": 3}):
            with self.subTest(**params):
                explanation = RecurringConceptAnalyzer(window_size=WINDOW, model=self.model, **params).explain(self.X, self.y)

                self.assertEqual(explanation.details["drift_windows"], [4, 8])

    def test_wrong_parameters_raise_when_the_analysis_runs(self):
        cases = (
            {"measure": "rand_index"},
            {"strategy": "nope"},
            {"alpha": 0.0},
            {"fallback_alpha": 1.0},
            {"min_cluster_size": 1},
            {"median_filter_width": 2},
            {"window_size": 0},
            {"model": object()},
        )
        for params in cases:
            with self.subTest(**params):
                analyzer = RecurringConceptAnalyzer(**{"window_size": WINDOW, **params})
                with self.assertRaises(ConfigurationError):
                    analyzer.explain(self.X, self.y)

    def test_a_stream_with_too_few_windows_raises(self):
        with self.assertRaises(DimensionalityError):
            RecurringConceptAnalyzer(window_size=WINDOW).explain(self.X.iloc[: 2 * WINDOW], self.y.iloc[: 2 * WINDOW])

    def test_figures(self):
        distances = self.explanation.plot("distance_matrix")
        prototypes = self.explanation.plot("prototypes")
        chosen = self.explanation.plot("prototypes", windows=[0, 5])

        for fig in (distances, prototypes, chosen):
            self.assertIsInstance(fig, Figure)
        self.assertEqual(distances.axes[0].get_title(), "Window Distance Matrix")

    @unittest.skipUnless(HAS_PLOTLY, "plotly not installed")
    def test_timeline_figure(self):
        import plotly.graph_objects as go

        self.assertIsInstance(self.explanation.plot("timeline"), go.Figure)

    def test_reclustering_keeps_the_prototypes_and_repeats_the_rest(self):
        again = RecurringConceptAnalyzer(window_size=WINDOW).recluster(self.explanation)

        self.assertIsNot(again, self.explanation)
        self.assertIs(again.details["storage"], self.explanation.details["storage"])
        self.assertIs(again.details["model"], self.explanation.details["model"])
        pd.testing.assert_frame_equal(again.to_frame("distances"), self.explanation.to_frame("distances"))
        pd.testing.assert_frame_equal(again.to_frame("windows"), self.explanation.to_frame("windows"))
        pd.testing.assert_frame_equal(again.to_frame("concepts"), self.explanation.to_frame("concepts"))
        self.assertEqual(set(again.details), set(self.explanation.details))
        self.assertEqual(again.details["drift_positions"], self.explanation.details["drift_positions"])

    def test_reclustering_uses_the_parameters_of_the_analyzer(self):
        analyzer = RecurringConceptAnalyzer(window_size=WINDOW, measure="minimal_distance", strategy="class")

        again = analyzer.recluster(self.explanation)

        self.assertIs(analyzer.explanation_, again)
        self.assertEqual((again.details["measure"], again.details["strategy"]), ("minimal_distance", "class"))
        storage = self.explanation.details["storage"]
        expected = storage.compute_distance_matrix(measure="minimal_distance", strategy="class")
        pd.testing.assert_frame_equal(again.to_frame("distances"), expected)
        self.assertFalse(again.to_frame("distances").equals(self.explanation.to_frame("distances")))
        self.assertEqual(again.details["drift_windows"], [4, 8])
        # The explanation it started from is left as it was.
        self.assertEqual(self.explanation.details["measure"], "centroid_displacement")

    def test_reclustering_checks_its_input(self):
        from stride.results import Explanation

        with self.assertRaises(DataValidationError):
            RecurringConceptAnalyzer().recluster(Explanation(method="other", tables={}, details={"labels": []}))
        with self.assertRaises(ConfigurationError):
            RecurringConceptAnalyzer(measure="unknown").recluster(self.explanation)


class TestPackageExports(unittest.TestCase):
    def test_plot_functions_are_importable_from_the_package(self):
        for name in [
            "plot_cluster_timeline",
            "plot_distance_to_all_windows",
            "plot_prototype_comparison",
            "plot_threshold_analysis_results",
            "describe_window",
            "plot_distance_matrix",
        ]:
            self.assertTrue(callable(getattr(recurrence, name)), name)


if __name__ == "__main__":
    unittest.main()
