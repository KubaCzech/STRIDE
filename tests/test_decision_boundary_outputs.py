"""Characterisation tests of the decision boundary analysis (`stride.xai.boundary`).

The class depends on the first feature before the drift and on the second one afterwards, so the
two classifiers disagree on about half of the samples.
"""

import os
import tempfile
import unittest

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.figure import Figure
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier

from stride.xai.boundary import (
    DecisionBoundaryDriftAnalyzer,
    compute_disagreement_analysis,
    plot_categorical_drift_map,
    visualize_decision_boundary,
)
from stride.xai.boundary.analysis import DummyProjector

try:
    import tensorflow  # noqa: F401

    from stride.xai.boundary.ssnp import SSNP

    HAS_TF = True
except ImportError:
    HAS_TF = False

GRID = 30
TABLE_COLUMNS = ["Rule Label", "Rule", "Drift Conf.", "Samples", "Coverage", "Visual Area", "Leaf_ID"]


def _windows(n_features: int, seed: int = 0) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    X_before = rng.normal(size=(200, n_features))
    X_after = rng.normal(size=(200, n_features))
    return X_before, (X_before[:, 0] > 0).astype(int), X_after, (X_after[:, 1] > 0).astype(int)


def _analyze(n_features: int) -> dict:
    analyzer = DecisionBoundaryDriftAnalyzer(*_windows(n_features), random_state=42)
    return analyzer.analyze(
        model_class=LogisticRegression,
        grid_size=GRID,
        ssnp_epochs=3,
        feature_names=[f"f{i}" for i in range(n_features)],
    )


class _BoundaryResultChecks:
    """Checks shared by the analysis of two-dimensional data and of projected data."""

    result: dict

    def tearDown(self):
        plt.close("all")

    def test_the_result_has_the_documented_keys(self):
        self.assertEqual(set(self.result), {"pre", "post", "ssnp_model", "grid_size", "disagreement", "is_2d"})
        self.assertEqual(self.result["grid_size"], GRID)
        for window in ("pre", "post"):
            self.assertEqual(
                set(self.result[window]),
                {"clf", "X_train", "y_train", "X_2d", "grid_probs", "grid_labels", "grid_bounds"},
            )

    def test_each_window_has_a_grid_of_labels_and_confidences(self):
        for window in ("pre", "post"):
            res = self.result[window]
            self.assertEqual(res["grid_probs"].shape, (GRID, GRID))
            self.assertEqual(res["grid_labels"].shape, (GRID, GRID))
            self.assertEqual(res["X_2d"].shape, (200, 2))
            self.assertTrue(((res["grid_probs"] >= 0.5) & (res["grid_probs"] <= 1.0)).all())
            self.assertTrue(set(np.unique(res["grid_labels"])) <= {0, 1})
            self.assertEqual(len(res["grid_bounds"]), 4)

    def test_each_window_has_its_own_grid_around_its_samples(self):
        # The two panels of the boundary plot therefore cover different areas.
        for window in ("pre", "post"):
            res = self.result[window]
            xmin, xmax, ymin, ymax = res["grid_bounds"]
            self.assertLessEqual(xmin, res["X_2d"][:, 0].min())
            self.assertGreaterEqual(xmax, res["X_2d"][:, 0].max())
            self.assertLessEqual(ymin, res["X_2d"][:, 1].min())
            self.assertGreaterEqual(ymax, res["X_2d"][:, 1].max())

    def test_the_classifiers_disagree_on_about_half_of_the_samples(self):
        disagreement = self.result["disagreement"]

        self.assertGreater(disagreement["drift_rate"], 0.3)
        self.assertLess(disagreement["drift_rate"], 0.7)
        self.assertIsInstance(disagreement["viz_tree"], DecisionTreeClassifier)

    def test_the_disagreement_table_lists_one_rule_per_drift_leaf(self):
        disagreement = self.result["disagreement"]
        table = disagreement["disagreement_table"]

        self.assertEqual(list(table.columns), TABLE_COLUMNS)
        self.assertGreater(len(table), 0)
        self.assertEqual(table["Leaf_ID"].tolist(), disagreement["drift_leaf_ids"])
        self.assertEqual(table["Rule Label"].tolist(), [f"Rule {i + 1}" for i in range(len(table))])
        self.assertTrue(table["Rule"].str.contains("f0|f1").all())
        self.assertTrue(table["Drift Conf."].str.endswith("%").all())

    def test_boundary_plot(self):
        fig = visualize_decision_boundary(self.result, title="Boundary")

        self.assertIsInstance(fig, Figure)
        self.assertEqual(fig.get_suptitle(), "Boundary")
        self.assertEqual([ax.get_title() for ax in fig.axes], ["Pre Drift", "Post Drift"])
        self.assertEqual(fig.axes[0].get_xlabel(), self.x_label)

    def test_drift_map(self):
        disagreement = self.result["disagreement"]

        fig = plot_categorical_drift_map(
            self.result["ssnp_model"],
            disagreement["viz_tree"],
            disagreement["drift_leaf_ids"],
            self.result["post"]["grid_bounds"],
            grid_size=GRID,
            is_2d=self.result["is_2d"],
        )

        self.assertIsInstance(fig, Figure)
        self.assertEqual(fig.axes[0].get_title(), "Categorical Drift Map (Disagreement)")
        self.assertEqual(fig.axes[0].get_xlabel(), self.x_label)


class TestTwoDimensionalData(_BoundaryResultChecks, unittest.TestCase):
    x_label = "x1"

    @classmethod
    def setUpClass(cls):
        cls.result = _analyze(2)

    def test_two_features_are_not_projected(self):
        self.assertTrue(self.result["is_2d"])
        self.assertIsInstance(self.result["ssnp_model"], DummyProjector)

    def test_the_analysis_is_reproducible(self):
        again = _analyze(2)

        np.testing.assert_array_equal(again["post"]["grid_labels"], self.result["post"]["grid_labels"])
        self.assertEqual(again["disagreement"]["drift_rate"], self.result["disagreement"]["drift_rate"])
        pd.testing.assert_frame_equal(
            again["disagreement"]["disagreement_table"], self.result["disagreement"]["disagreement_table"]
        )


@unittest.skipUnless(HAS_TF, "tensorflow not installed")
class TestProjectedData(_BoundaryResultChecks, unittest.TestCase):
    x_label = "SSNP Component 1"

    @classmethod
    def setUpClass(cls):
        cls.result = _analyze(4)

    def test_more_features_are_projected_with_ssnp(self):
        self.assertFalse(self.result["is_2d"])
        self.assertIsInstance(self.result["ssnp_model"], SSNP)


class TestDisagreementAnalysis(unittest.TestCase):
    def setUp(self):
        self.X_before, self.y_before, self.X_after, self.y_after = _windows(2)
        self.clf_pre = LogisticRegression().fit(self.X_before, self.y_before)
        self.clf_post = LogisticRegression().fit(self.X_after, self.y_after)

    def test_identical_classifiers_give_no_rules(self):
        result = compute_disagreement_analysis(self.clf_pre, self.clf_pre, self.X_after, self.X_after)

        self.assertEqual(result, {"drift_rate": 0.0, "disagreement_table": None, "drift_leaf_ids": [], "viz_tree": None})

    def test_without_a_grid_the_tree_is_trained_on_the_samples(self):
        result = compute_disagreement_analysis(self.clf_pre, self.clf_post, self.X_after, self.X_after)

        self.assertGreater(result["drift_rate"], 0.3)
        self.assertEqual(list(result["disagreement_table"].columns), TABLE_COLUMNS)
        self.assertTrue(result["disagreement_table"]["Rule"].str.contains("Feature 0|Feature 1").all())

    def test_feature_names_come_from_the_frame(self):
        frame = pd.DataFrame(self.X_after, columns=["width", "height"])

        result = compute_disagreement_analysis(self.clf_pre, self.clf_post, frame, self.X_after)

        self.assertTrue(result["disagreement_table"]["Rule"].str.contains("width|height").all())


@unittest.skipUnless(HAS_TF, "tensorflow not installed")
class TestSSNP(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        rng = np.random.default_rng(0)
        cls.X = rng.random((150, 4)).astype("float32")
        cls.y = (cls.X[:, 0] > 0.5).astype(int)
        cls.model = SSNP(epochs=2, patience=2)
        cls.history = cls.model.fit(cls.X, cls.y)

    def test_fit_returns_the_training_history(self):
        # Not the estimator itself, unlike scikit-learn.
        self.assertEqual(type(self.history).__name__, "History")
        self.assertTrue(self.model.is_fitted)

    def test_projection_and_its_inverse(self):
        projected = self.model.transform(self.X)

        self.assertEqual(projected.shape, (150, 2))
        self.assertEqual(self.model.inverse_transform(projected).shape, (150, 4))
        self.assertEqual(self.model.predict(self.X).shape, (150,))
        self.assertTrue(set(np.unique(self.model.predict(self.X))) <= {0, 1})

    def test_an_unfitted_model_raises(self):
        with self.assertRaises(Exception) as ctx:
            SSNP().transform(self.X)

        self.assertIn("Model not trained", str(ctx.exception))

    def test_a_saved_model_gives_the_same_projection(self):
        with tempfile.TemporaryDirectory() as folder:
            path = os.path.join(folder, "ssnp.keras")
            self.model.save_model(path)

            loaded = SSNP()
            loaded.load_model(path)

        self.assertTrue(loaded.is_fitted)
        np.testing.assert_allclose(loaded.transform(self.X), self.model.transform(self.X), atol=1e-5)

    def test_three_classes(self):
        labels = np.digitize(self.X[:, 0], [0.33, 0.66])
        model = SSNP(epochs=2)
        model.fit(self.X, labels)

        self.assertEqual(model.transform(self.X).shape, (150, 2))
        self.assertTrue(set(np.unique(model.predict(self.X))) <= {0, 1, 2})


if __name__ == "__main__":
    unittest.main()
