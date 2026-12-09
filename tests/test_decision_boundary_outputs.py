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
from sklearn.base import clone
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier

from stride.base import Layer
from stride.exceptions import ConfigurationError, DimensionalityError
from stride.results import Explanation
from stride.xai.boundary import (
    RULE_COLUMNS,
    DecisionBoundaryExplainer,
    DecisionMap,
    DisagreementAnalysis,
    IdentityProjector,
    compute_disagreement_analysis,
    disagreement_rules,
    plot_categorical_drift_map,
    plot_decision_boundary,
)

try:
    import tensorflow  # noqa: F401

    from stride.xai.boundary.ssnp import SSNP

    HAS_TF = True
except ImportError:
    HAS_TF = False

GRID = 30


def _windows(n_features: int, seed: int = 0) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    X_before = rng.normal(size=(200, n_features))
    X_after = rng.normal(size=(200, n_features))
    return X_before, (X_before[:, 0] > 0).astype(int), X_after, (X_after[:, 1] > 0).astype(int)


def _frames(n_features: int) -> tuple[pd.DataFrame, np.ndarray, pd.DataFrame, np.ndarray]:
    X_before, y_before, X_after, y_after = _windows(n_features)
    names = [f"f{i}" for i in range(n_features)]
    return pd.DataFrame(X_before, columns=names), y_before, pd.DataFrame(X_after, columns=names), y_after


def _explain(n_features: int) -> Explanation:
    explainer = DecisionBoundaryExplainer(model=LogisticRegression(), grid_size=GRID, ssnp_epochs=3)
    return explainer.explain(*_frames(n_features))


class TestContract(unittest.TestCase):
    def test_the_explainer_belongs_to_the_explanation_layer(self):
        self.assertEqual(DecisionBoundaryExplainer.layers(), (Layer.EXPLANATION,))
        self.assertEqual(DecisionBoundaryExplainer.name, "decision_boundary_explainer")
        self.assertEqual(DecisionBoundaryExplainer.display_name, "Decision Boundary")

    def test_default_parameters(self):
        self.assertEqual(
            DecisionBoundaryExplainer.default_params(),
            {"model": None, "grid_size": 300, "ssnp_epochs": 10, "ssnp_patience": 5, "random_state": 42},
        )

    def test_the_explainer_can_be_cloned_and_reused(self):
        explainer = DecisionBoundaryExplainer(model=LogisticRegression(), grid_size=GRID)
        copy = clone(explainer)

        first = explainer.explain(*_frames(2))
        second = explainer.explain(*_windows(2, seed=1))

        self.assertEqual(copy.get_params()["grid_size"], GRID)
        self.assertIs(explainer.explanation_, second)
        self.assertEqual(first.details["feature_names"], ["f0", "f1"])
        self.assertEqual(second.details["feature_names"], ["x0", "x1"])
        self.assertEqual(explainer.feature_names_in_, ["x0", "x1"])

    def test_the_given_model_is_copied_and_not_fitted(self):
        model = LogisticRegression()
        explanation = DecisionBoundaryExplainer(model=model, grid_size=GRID).explain(*_windows(2))

        self.assertFalse(hasattr(model, "coef_"))
        self.assertIsInstance(explanation.details["map_before"].model, LogisticRegression)
        self.assertIsNot(explanation.details["map_before"].model, explanation.details["map_after"].model)

    def test_wrong_parameters_are_reported_when_explaining(self):
        for params in ({"grid_size": 1}, {"grid_size": 2.5}, {"ssnp_epochs": 0}, {"model": LogisticRegression}):
            with self.subTest(params=params), self.assertRaises(ConfigurationError):
                DecisionBoundaryExplainer(**params).explain(*_windows(2))

    def test_windows_with_different_features_are_rejected(self):
        X_before, y_before, X_after, y_after = _windows(2)

        with self.assertRaises(DimensionalityError):
            DecisionBoundaryExplainer(grid_size=GRID).explain(X_before, y_before, X_after[:, :1], y_after)


class _BoundaryResultChecks:
    """Checks shared by the analysis of two-dimensional data and of projected data."""

    explanation: Explanation

    def tearDown(self):
        plt.close("all")

    def test_the_explanation_has_the_documented_content(self):
        self.assertEqual(self.explanation.method, "decision_boundary_explainer")
        self.assertEqual(list(self.explanation.tables), ["rules"])
        self.assertEqual(self.explanation.plots, ["boundaries", "drift_map"])
        self.assertEqual(
            set(self.explanation.details),
            {
                "disagreement_rate",
                "map_before",
                "map_after",
                "rule_map",
                "tree",
                "scaler",
                "projector",
                "projected",
                "axis_labels",
                "feature_names",
                "classes",
            },
        )
        self.assertEqual(self.explanation.details["classes"], [0, 1])

    def test_each_window_has_a_grid_of_labels_and_confidences(self):
        for name in ("map_before", "map_after"):
            window = self.explanation.details[name]
            self.assertIsInstance(window, DecisionMap)
            self.assertEqual(window.confidence.shape, (GRID, GRID))
            self.assertEqual(window.labels.shape, (GRID, GRID))
            self.assertEqual(window.X_2d.shape, (200, 2))
            self.assertEqual(window.y.shape, (200,))
            self.assertTrue(((window.confidence >= 0.5) & (window.confidence <= 1.0)).all())
            self.assertTrue(set(np.unique(window.labels)) <= {0, 1})
            self.assertEqual(len(window.bounds), 4)

    def test_each_window_has_its_own_grid_around_its_samples(self):
        # The two panels of the boundary plot therefore cover different areas.
        for name in ("map_before", "map_after"):
            window = self.explanation.details[name]
            x_min, x_max, y_min, y_max = window.bounds
            self.assertLessEqual(x_min, window.X_2d[:, 0].min())
            self.assertGreaterEqual(x_max, window.X_2d[:, 0].max())
            self.assertLessEqual(y_min, window.X_2d[:, 1].min())
            self.assertGreaterEqual(y_max, window.X_2d[:, 1].max())

    def test_the_classifiers_disagree_on_about_half_of_the_samples(self):
        self.assertGreater(self.explanation.details["disagreement_rate"], 0.3)
        self.assertLess(self.explanation.details["disagreement_rate"], 0.7)
        self.assertIsInstance(self.explanation.details["tree"], DecisionTreeClassifier)

    def test_the_rules_table_lists_one_rule_per_region(self):
        rules = self.explanation.to_frame("rules")

        self.assertEqual(tuple(rules.columns), RULE_COLUMNS)
        self.assertGreater(len(rules), 0)
        self.assertEqual(rules["rule"].tolist(), [f"Rule {i + 1}" for i in range(len(rules))])
        self.assertTrue(rules["region"].str.contains("f0|f1").all())
        self.assertTrue(((rules["confidence"] > 0.5) & (rules["confidence"] <= 1.0)).all())
        self.assertTrue(rules["coverage"].between(0, 1).all())
        self.assertTrue(rules["area"].between(0, 1).all())
        self.assertEqual(rules["samples"].sum(), round(rules["coverage"].sum() * 200))
        self.assertTrue(rules["coverage"].is_monotonic_decreasing)

    def test_the_rule_map_numbers_the_regions_of_the_rules(self):
        rules = self.explanation.to_frame("rules")
        rule_map = self.explanation.details["rule_map"]

        self.assertEqual(rule_map.shape, (GRID, GRID))
        self.assertEqual(set(np.unique(rule_map)) - {0}, set(range(1, len(rules) + 1)))
        for number, area in enumerate(rules["area"], start=1):
            self.assertAlmostEqual((rule_map == number).mean(), area)

    def test_boundary_plot(self):
        fig = self.explanation.plot("boundaries", title="Boundary")

        self.assertIsInstance(fig, Figure)
        self.assertEqual(fig.get_suptitle(), "Boundary")
        self.assertEqual([ax.get_title() for ax in fig.axes], ["Before drift", "After drift"])
        self.assertEqual((fig.axes[0].get_xlabel(), fig.axes[0].get_ylabel()), self.axis_labels)
        self.assertEqual(plot_decision_boundary(self.explanation).get_suptitle(), "Decision Boundary Analysis")

    def test_drift_map_draws_on_given_axes(self):
        fig, ax = plt.subplots()

        self.assertIs(plot_categorical_drift_map(self.explanation, ax=ax), fig)
        self.assertEqual(ax.get_title(), "Categorical Drift Map (Disagreement)")

    def test_drift_map(self):
        fig = plot_categorical_drift_map(self.explanation)

        self.assertIsInstance(fig, Figure)
        self.assertEqual(fig.axes[0].get_title(), "Categorical Drift Map (Disagreement)")
        self.assertEqual((fig.axes[0].get_xlabel(), fig.axes[0].get_ylabel()), self.axis_labels)
        legend = [label.get_text() for label in fig.axes[1].get_yticklabels()]
        self.assertEqual(legend, ["Stable", *self.explanation.to_frame("rules")["rule"]])


class TestTwoDimensionalData(_BoundaryResultChecks, unittest.TestCase):
    axis_labels = ("f0", "f1")

    @classmethod
    def setUpClass(cls):
        cls.explanation = _explain(2)

    def test_two_features_are_not_projected(self):
        self.assertFalse(self.explanation.details["projected"])
        self.assertIsInstance(self.explanation.details["projector"], IdentityProjector)
        np.testing.assert_allclose(
            self.explanation.details["map_after"].X_2d,
            self.explanation.details["scaler"].transform(_windows(2)[2]),
        )

    def test_the_analysis_is_reproducible(self):
        again = _explain(2)

        np.testing.assert_array_equal(again.details["map_after"].labels, self.explanation.details["map_after"].labels)
        self.assertEqual(again.details["disagreement_rate"], self.explanation.details["disagreement_rate"])
        pd.testing.assert_frame_equal(again.to_frame("rules"), self.explanation.to_frame("rules"))

    def test_the_default_model_is_an_mlp(self):
        from stride.models import MLPModel

        explanation = DecisionBoundaryExplainer(grid_size=GRID).explain(*_windows(2))

        self.assertIsInstance(explanation.details["map_before"].model, MLPModel)


class TestWithoutDisagreement(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        rng = np.random.default_rng(1)
        X = rng.normal(size=(200, 2))
        y = (X[:, 0] > 0).astype(int)
        cls.explanation = DecisionBoundaryExplainer(model=LogisticRegression(), grid_size=GRID).explain(X, y, X, y)

    def tearDown(self):
        plt.close("all")

    def test_identical_windows_give_no_rules(self):
        self.assertEqual(self.explanation.details["disagreement_rate"], 0.0)
        self.assertIsNone(self.explanation.details["tree"])
        self.assertEqual(tuple(self.explanation.to_frame("rules").columns), RULE_COLUMNS)
        self.assertTrue(self.explanation.to_frame("rules").empty)
        self.assertFalse(self.explanation.details["rule_map"].any())

    def test_the_drift_map_holds_a_note(self):
        fig = self.explanation.plot("drift_map")

        self.assertEqual([text.get_text() for text in fig.axes[0].texts], ["No Drift / Disagreement Detected"])


@unittest.skipUnless(HAS_TF, "tensorflow not installed")
class TestProjectedData(_BoundaryResultChecks, unittest.TestCase):
    axis_labels = ("SSNP component 1", "SSNP component 2")

    @classmethod
    def setUpClass(cls):
        cls.explanation = _explain(4)

    def test_more_features_are_projected_with_ssnp(self):
        self.assertTrue(self.explanation.details["projected"])
        self.assertIsInstance(self.explanation.details["projector"], SSNP)


class TestDisagreementAnalysis(unittest.TestCase):
    def setUp(self):
        self.X_before, self.y_before, self.X_after, self.y_after = _windows(2)
        self.model_before = LogisticRegression().fit(self.X_before, self.y_before)
        self.model_after = LogisticRegression().fit(self.X_after, self.y_after)

    def test_identical_classifiers_give_no_rules(self):
        result = compute_disagreement_analysis(self.model_before, self.model_before, self.X_after, self.X_after)

        self.assertIsInstance(result, DisagreementAnalysis)
        self.assertEqual(result.rate, 0.0)
        self.assertIsNone(result.tree)
        self.assertTrue(result.rules.empty)
        self.assertEqual(result.leaves, [])

    def test_without_a_grid_the_tree_is_trained_on_the_samples(self):
        result = compute_disagreement_analysis(self.model_before, self.model_after, self.X_after, self.X_after)

        self.assertGreater(result.rate, 0.3)
        self.assertEqual(tuple(result.rules.columns), RULE_COLUMNS)
        self.assertTrue(result.rules["region"].str.contains("x0|x1").all())
        self.assertEqual(result.leaves, result.rules["leaf"].tolist())
        # Trained on the samples, the area of a rule is its coverage.
        np.testing.assert_allclose(result.rules["area"], result.rules["coverage"])

    def test_feature_names_come_from_the_frame(self):
        frame = pd.DataFrame(self.X_after, columns=["width", "height"])

        result = compute_disagreement_analysis(self.model_before, self.model_after, frame, self.X_after)

        self.assertTrue(result.rules["region"].str.contains("width|height").all())

    def test_the_thresholds_of_the_rules_are_in_the_original_units(self):
        from sklearn.preprocessing import MinMaxScaler

        X = self.X_after * 100.0
        scaler = MinMaxScaler().fit(X)
        X_scaled = scaler.transform(X)
        before = LogisticRegression().fit(X_scaled, self.y_before)
        after = LogisticRegression().fit(X_scaled, self.y_after)

        with_scaler = compute_disagreement_analysis(before, after, X, X_scaled, scaler=scaler)
        estimated = compute_disagreement_analysis(before, after, X, X_scaled)

        numbers = with_scaler.rules["region"].str.extractall(r"(-?\d+\.\d+)")[0].astype(float)
        self.assertGreater(numbers.abs().max(), 10)
        self.assertEqual(with_scaler.rules["region"].tolist(), estimated.rules["region"].tolist())

    def test_rules_ordered_by_coverage_then_area(self):
        result = compute_disagreement_analysis(self.model_before, self.model_after, self.X_after, self.X_after)
        rules = disagreement_rules(result.tree, ["a", "b"])

        self.assertTrue((rules["samples"] == 0).all())
        self.assertTrue(rules["area"].is_monotonic_decreasing)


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
