"""Characterisation tests of the feature importance analysis (`stride.xai.importance`).

The data have three features with known roles: `shifted` moves by three standard deviations between
the windows, `stable` decides the class before the drift and `relabelled` decides it afterwards.
"""

import unittest

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.figure import Figure
from sklearn.base import clone

from stride.base import Layer
from stride.exceptions import ConfigurationError
from stride.models import MLPModel, RandomForestModel
from stride.results import Explanation
from stride.xai.importance import (
    AbstainStrategy,
    FeatureImportanceExplainer,
    FeatureImportanceMethod,
    ImportanceScores,
    calculate_feature_importance,
    plot_drift_importance,
    plot_predictive_importance_shift,
)

try:
    import shap  # noqa: F401

    HAS_SHAP = True
except ImportError:
    HAS_SHAP = False

try:
    import lime  # noqa: F401

    HAS_LIME = True
except ImportError:
    HAS_LIME = False

FEATURES = ["shifted", "stable", "relabelled"]
N = 150


def _model() -> RandomForestModel:
    return RandomForestModel(n_estimators=20, random_state=0)


def _windows() -> tuple[pd.DataFrame, np.ndarray, pd.DataFrame, np.ndarray]:
    rng = np.random.default_rng(0)
    X_before = pd.DataFrame(rng.normal(size=(N, 3)), columns=FEATURES)
    X_after = pd.DataFrame(rng.normal(size=(N, 3)), columns=FEATURES)
    X_after["shifted"] += 3.0
    y_before = (X_before["stable"] > 0).astype(int).to_numpy()
    y_after = (X_after["relabelled"] > 0).astype(int).to_numpy()
    return X_before, y_before, X_after, y_after


class TestCalculateFeatureImportance(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.X, cls.y, _, _ = _windows()
        cls.model = _model().fit(cls.X, cls.y)

    def _assert_scores(self, scores: ImportanceScores, method: str, n_scores: int) -> None:
        self.assertIsInstance(scores, ImportanceScores)
        self.assertEqual(scores.method, method)
        self.assertEqual(scores.mean.shape, (3,))
        self.assertEqual(scores.std.shape, (3,))
        self.assertEqual(scores.scores.shape, (3, n_scores))
        self.assertEqual(FEATURES[int(np.argmax(scores.mean))], "stable")

    def test_permutation_importance(self):
        scores = calculate_feature_importance(self.model, self.X, self.y, n_repeats=5)

        self._assert_scores(scores, "PFI", n_scores=5)
        self.assertEqual(scores.feature_names, FEATURES)
        self.assertGreater(scores.mean[1], 0.3)
        self.assertLess(abs(scores.mean[0]), 0.05)

    def test_scores_as_a_table(self):
        scores = calculate_feature_importance(self.model, self.X, self.y, n_repeats=5)
        table = scores.to_frame()

        self.assertEqual(list(table.columns), ["feature", "importance", "std"])
        self.assertEqual(table["feature"].tolist(), FEATURES)
        np.testing.assert_array_equal(table["importance"], scores.mean)
        self.assertEqual(scores.select([2, 0]).feature_names, ["relabelled", "shifted"])
        self.assertEqual(scores.select([2, 0]).scores.shape, (2, 5))

    def test_permutation_importance_is_reproducible(self):
        first = calculate_feature_importance(self.model, self.X, self.y, n_repeats=5, random_state=1)
        second = calculate_feature_importance(self.model, self.X, self.y, n_repeats=5, random_state=1)

        np.testing.assert_array_equal(first.scores, second.scores)

    def test_arrays_are_accepted(self):
        scores = calculate_feature_importance(self.model, self.X.to_numpy(), self.y, n_repeats=5)

        self._assert_scores(scores, "PFI", n_scores=5)
        self.assertEqual(scores.feature_names, ["x0", "x1", "x2"])

    @unittest.skipUnless(HAS_SHAP, "shap not installed")
    def test_shap_importance(self):
        scores = calculate_feature_importance(self.model, self.X, self.y, method="shap")

        self._assert_scores(scores, "SHAP", n_scores=N)
        self.assertTrue((scores.scores >= 0).all())

    @unittest.skipUnless(HAS_SHAP, "shap not installed")
    def test_shap_importance_is_reproducible(self):
        X = pd.concat([self.X] * 4, ignore_index=True)
        y = np.tile(self.y, 4)
        first = calculate_feature_importance(self.model, X, y, method="shap", random_state=3)
        second = calculate_feature_importance(self.model, X, y, method="shap", random_state=3)

        np.testing.assert_allclose(first.scores, second.scores)

    @unittest.skipUnless(HAS_LIME, "lime not installed")
    def test_lime_importance(self):
        scores = calculate_feature_importance(self.model, self.X, self.y, method="lime")

        self._assert_scores(scores, "LIME", n_scores=100)
        self.assertTrue((scores.scores >= 0).all())

    @unittest.skipUnless(HAS_LIME, "lime not installed")
    def test_lime_does_not_touch_the_global_random_state(self):
        np.random.seed(7)
        expected = np.random.RandomState(7).rand()

        calculate_feature_importance(self.model, self.X, self.y, method="lime")

        self.assertEqual(np.random.rand(), expected)

    def test_an_unknown_method_raises(self):
        with self.assertRaises(ValueError):
            calculate_feature_importance(self.model, self.X, self.y, method="gini")

    def test_names_of_methods_and_strategies(self):
        self.assertEqual(FeatureImportanceMethod.all_available(), ["permutation", "shap", "lime"])
        self.assertEqual(AbstainStrategy.all_available(), ["confidence_threshold", "conformal"])


class TestContract(unittest.TestCase):
    def test_the_explainer_belongs_to_the_explanation_layer(self):
        self.assertEqual(FeatureImportanceExplainer.layers(), (Layer.EXPLANATION,))
        self.assertEqual(FeatureImportanceExplainer.name, "feature_importance_explainer")
        self.assertEqual(FeatureImportanceExplainer.display_name, "Feature Importance")

    def test_default_parameters(self):
        self.assertEqual(
            FeatureImportanceExplainer.default_params(),
            {
                "method": "permutation",
                "model": None,
                "analyses": ("drift", "predictive"),
                "include_target": True,
                "abstain_strategy": None,
                "tau": 0.15,
                "alpha": 0.05,
                "min_samples": 20,
                "n_bootstraps": 25,
                "n_repeats": 30,
                "random_state": 42,
            },
        )

    def test_the_explainer_can_be_cloned_and_the_model_stays_unfitted(self):
        model = _model()
        explainer = FeatureImportanceExplainer(model=model, n_repeats=3)

        explanation = clone(explainer).explain(*_windows())

        self.assertFalse(hasattr(model, "model_") and model.model_ is not None)
        self.assertIsInstance(explanation.details["discriminator"], RandomForestModel)
        self.assertIsNot(explanation.details["model_before"], explanation.details["model_after"])

    def test_wrong_parameters_are_reported_when_explaining(self):
        cases = (
            {"method": "gini"},
            {"abstain_strategy": "invalid_strategy"},
            {"analyses": ()},
            {"analyses": ("drift", "shift")},
            {"tau": 0.6},
            {"alpha": 0.0},
            {"n_bootstraps": 0},
            {"n_repeats": 0},
            {"min_samples": -1},
            {"model": RandomForestModel},
        )
        for params in cases:
            with self.subTest(params=params), self.assertRaises(ConfigurationError):
                FeatureImportanceExplainer(**params).explain(*_windows())

    def test_one_analysis_can_be_run_alone(self):
        drift = FeatureImportanceExplainer(model=_model(), analyses="drift", n_repeats=3).explain(*_windows())
        predictive = FeatureImportanceExplainer(model=_model(), analyses=["predictive"], n_repeats=3).explain(*_windows())

        self.assertEqual((list(drift.tables), drift.plots), (["drift_importance"], ["drift_importance"]))
        self.assertEqual((list(predictive.tables), predictive.plots), (["predictive_importance"], ["predictive_importance"]))
        self.assertNotIn("scores_before", drift.details)
        self.assertNotIn("drift_scores", predictive.details)
        with self.assertRaises(ConfigurationError):
            plot_predictive_importance_shift(drift)
        with self.assertRaises(ConfigurationError):
            plot_drift_importance(predictive)
        plt.close("all")

    def test_the_default_model_is_an_mlp(self):
        X_before, y_before, X_after, y_after = _windows()
        explanation = FeatureImportanceExplainer(analyses="drift", n_repeats=2).explain(
            X_before[:60], y_before[:60], X_after[:60], y_after[:60]
        )

        self.assertIsInstance(explanation.details["discriminator"], MLPModel)


class TestDriftImportance(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.explainer = FeatureImportanceExplainer(model=_model(), analyses="drift")
        cls.with_target = cls.explainer.explain(*_windows())
        cls.features_only = FeatureImportanceExplainer(model=_model(), analyses="drift", include_target=False).explain(
            *_windows()
        )

    def tearDown(self):
        plt.close("all")

    def test_feature_names_come_from_the_frame(self):
        self.assertEqual(self.explainer.feature_names_in_, FEATURES)
        self.assertIs(self.explainer.explanation_, self.with_target)

    def test_the_explanation_has_the_documented_content(self):
        self.assertIsInstance(self.with_target, Explanation)
        self.assertEqual(self.with_target.method, "feature_importance_explainer")
        self.assertEqual(
            set(self.with_target.details),
            {
                "method",
                "discriminator",
                "discriminator_accuracy",
                "drift_locus",
                "drift_coverage",
                "rejection_rate",
                "selective_accuracy",
                "drift_locus_fallback",
                "include_target",
                "target_importance",
                "drift_scores",
            },
        )
        self.assertEqual(list(self.with_target.to_frame().columns), ["feature", "importance", "std"])

    def test_the_windows_are_told_apart_by_the_shifted_feature(self):
        for explanation in (self.with_target, self.features_only):
            table = explanation.to_frame("drift_importance")
            self.assertGreater(explanation.details["discriminator_accuracy"], 0.9)
            self.assertEqual(table["feature"].tolist(), FEATURES)
            self.assertEqual(table.loc[table["importance"].idxmax(), "feature"], "shifted")
            self.assertGreater(table["importance"][0], 5 * table["importance"][1:].max())
            np.testing.assert_array_equal(table["importance"], explanation.details["drift_scores"].mean)

    def test_the_importance_of_the_label_is_reported_apart(self):
        self.assertIsInstance(self.with_target.details["target_importance"], float)
        self.assertIsNone(self.features_only.details["target_importance"])
        self.assertTrue(self.with_target.details["include_target"])
        self.assertFalse(self.features_only.details["include_target"])

    def test_without_abstention_every_sample_is_in_the_drift_locus(self):
        details = self.with_target.details

        self.assertEqual(details["drift_coverage"], 1.0)
        self.assertEqual(details["rejection_rate"], 0.0)
        self.assertEqual(details["selective_accuracy"], details["discriminator_accuracy"])
        self.assertFalse(details["drift_locus_fallback"])
        self.assertEqual(len(details["drift_locus"]), 2 * N)
        self.assertTrue(details["drift_locus"].all())

    def test_bar_and_box_plots(self):
        for plot_type in ("bar", "box"):
            with self.subTest(plot_type=plot_type):
                fig = self.with_target.plot("drift_importance", plot_type=plot_type)

                self.assertIsInstance(fig, Figure)
                self.assertEqual(fig.get_suptitle(), "Feature Importance for Concept Drift (X+Y) Analysis - PFI")
                self.assertEqual([t.get_text() for t in fig.axes[0].get_xticklabels()], FEATURES)

    def test_the_figure_draws_on_given_axes(self):
        fig, ax = plt.subplots()

        self.assertIs(plot_drift_importance(self.features_only, ax=ax), fig)
        self.assertEqual(ax.get_title(), "Feature Importance for Detecting Time-Period (Data Drift (X-only))")
        self.assertEqual(fig.get_suptitle(), "")

    def test_the_title_names_data_drift_without_the_target(self):
        fig = plot_drift_importance(self.features_only)

        self.assertEqual(fig.get_suptitle(), "Feature Importance for Data Drift (X-only) Analysis - PFI")
        self.assertEqual(len(fig.axes[0].patches), 3)

    def test_an_unknown_plot_type_raises(self):
        with self.assertRaises(ConfigurationError):
            plot_drift_importance(self.with_target, plot_type="violin")

    def test_box_plot_falls_back_to_a_note_when_the_scores_do_not_match_the_features(self):
        scores = self.with_target.details["drift_scores"]
        odd = ImportanceScores(scores.method, scores.feature_names, scores.mean, scores.std, np.zeros((7, 5)))
        explanation = Explanation("feature_importance_explainer", details=dict(self.with_target.details, drift_scores=odd))

        fig = plot_drift_importance(explanation, plot_type="box")

        self.assertEqual([t.get_text() for t in fig.axes[0].texts], ["Boxplot not available (SHAP/LIME 1D result)"])


class TestPredictiveImportanceShift(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.explanation = FeatureImportanceExplainer(model=_model(), analyses="predictive").explain(*_windows())

    def tearDown(self):
        plt.close("all")

    def test_the_explanation_has_the_documented_content(self):
        details = self.explanation.details

        self.assertEqual(
            set(details),
            {"method", "model_before", "model_after", "accuracy_before", "accuracy_after", "scores_before", "scores_after"},
        )
        self.assertIsInstance(details["model_before"], RandomForestModel)
        self.assertGreater(details["accuracy_before"], 0.9)
        self.assertGreater(details["accuracy_after"], 0.9)
        self.assertEqual(
            list(self.explanation.to_frame().columns),
            ["feature", "importance_before", "std_before", "importance_after", "std_after", "change"],
        )

    def test_the_deciding_feature_changes_with_the_drift(self):
        table = self.explanation.to_frame("predictive_importance").set_index("feature")

        self.assertEqual(table["importance_before"].idxmax(), "stable")
        self.assertEqual(table["importance_after"].idxmax(), "relabelled")
        self.assertLess(table.loc["stable", "importance_after"], 0.05)
        self.assertLess(table.loc["relabelled", "importance_before"], 0.05)
        self.assertEqual(table["change"].idxmax(), "relabelled")
        self.assertEqual(table["change"].idxmin(), "stable")
        np.testing.assert_allclose(table["change"], table["importance_after"] - table["importance_before"])

    def test_bar_and_box_plots(self):
        for plot_type in ("bar", "box"):
            with self.subTest(plot_type=plot_type):
                fig = self.explanation.plot("predictive_importance", plot_type=plot_type)

                self.assertIsInstance(fig, Figure)
                self.assertEqual(fig.get_suptitle(), "Predictive Feature Importance (Model Before vs After Drift) - PFI")

    def test_the_figure_draws_on_given_axes(self):
        fig, ax = plt.subplots()

        self.assertIs(plot_predictive_importance_shift(self.explanation, ax=ax), fig)
        self.assertEqual(ax.get_title(), "Feature Importance for Predicting Target Class")
        self.assertEqual(fig.get_suptitle(), "")

    def test_the_bar_plot_has_one_pair_of_bars_per_feature(self):
        fig = plot_predictive_importance_shift(self.explanation)

        self.assertEqual(len(fig.axes[0].patches), 6)
        self.assertEqual(len(fig.axes[0].get_legend().get_texts()), 2)


if __name__ == "__main__":
    unittest.main()
