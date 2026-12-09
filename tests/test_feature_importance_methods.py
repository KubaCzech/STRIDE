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

from stride.models import RandomForestModel
from stride.xai.importance import FeatureImportanceDriftAnalyzer
from stride.xai.importance.base import AbstainStrategy, FeatureImportanceMethod
from stride.xai.importance.methods import calculate_feature_importance
from stride.xai.importance.visualization import visualize_drift_importance, visualize_predictive_importance_shift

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
MODEL_PARAMS = {"n_estimators": 20, "random_state": 0}
N = 150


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
        cls.model = RandomForestModel(**MODEL_PARAMS).fit(cls.X, cls.y)

    def _assert_result(self, result: dict, method: str, n_samples: int) -> None:
        self.assertEqual(set(result), {"importances_mean", "importances_std", "importances", "method"})
        self.assertEqual(result["method"], method)
        self.assertEqual(result["importances_mean"].shape, (3,))
        self.assertEqual(result["importances_std"].shape, (3,))
        self.assertEqual(result["importances"].shape, (3, n_samples))
        self.assertEqual(FEATURES[int(np.argmax(result["importances_mean"]))], "stable")

    def test_permutation_importance(self):
        result = calculate_feature_importance(self.model, self.X, self.y, n_repeats=5)

        self._assert_result(result, "PFI", n_samples=5)
        self.assertGreater(result["importances_mean"][1], 0.3)
        self.assertLess(abs(result["importances_mean"][0]), 0.05)

    def test_permutation_importance_is_reproducible(self):
        first = calculate_feature_importance(self.model, self.X, self.y, n_repeats=5, random_state=1)
        second = calculate_feature_importance(self.model, self.X, self.y, n_repeats=5, random_state=1)

        np.testing.assert_array_equal(first["importances"], second["importances"])

    def test_arrays_are_accepted(self):
        result = calculate_feature_importance(self.model, self.X.to_numpy(), self.y, n_repeats=5)

        self._assert_result(result, "PFI", n_samples=5)

    @unittest.skipUnless(HAS_SHAP, "shap not installed")
    def test_shap_importance(self):
        result = calculate_feature_importance(self.model, self.X, self.y, method="shap")

        self._assert_result(result, "SHAP", n_samples=N)
        self.assertTrue((result["importances"] >= 0).all())

    @unittest.skipUnless(HAS_LIME, "lime not installed")
    def test_lime_importance(self):
        result = calculate_feature_importance(self.model, self.X, self.y, method="lime")

        self._assert_result(result, "LIME", n_samples=100)
        self.assertTrue((result["importances"] >= 0).all())

    def test_an_unknown_method_raises(self):
        with self.assertRaises(ValueError):
            calculate_feature_importance(self.model, self.X, self.y, method="gini")

    def test_names_of_methods_and_strategies(self):
        self.assertEqual(FeatureImportanceMethod.all_available(), ["permutation", "shap", "lime"])
        self.assertEqual(AbstainStrategy.all_available(), ["confidence_threshold", "conformal"])


class TestDriftImportance(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.analyzer = FeatureImportanceDriftAnalyzer(*_windows())
        cls.with_target = cls.analyzer.compute_drift_importance(model_class=RandomForestModel, model_params=MODEL_PARAMS)
        cls.features_only = cls.analyzer.compute_drift_importance(
            include_target=False, model_class=RandomForestModel, model_params=MODEL_PARAMS
        )

    def tearDown(self):
        plt.close("all")

    def test_feature_names_come_from_the_frame(self):
        self.assertEqual(self.analyzer.feature_names, FEATURES)

    def test_the_result_has_the_documented_keys(self):
        self.assertEqual(
            set(self.with_target),
            {
                "model",
                "accuracy",
                "importance_result",
                "importance_mean",
                "importance_std",
                "feature_names",
                "drift_coverage",
                "selective_accuracy",
                "rejection_rate",
                "drifting_mask",
                "drift_locus_fallback",
            },
        )

    def test_the_windows_are_told_apart_by_the_shifted_feature(self):
        for result in (self.with_target, self.features_only):
            self.assertGreater(result["accuracy"], 0.9)
            self.assertEqual(result["feature_names"], FEATURES)
            self.assertEqual(result["importance_mean"].shape, (3,))
            self.assertEqual(FEATURES[int(np.argmax(result["importance_mean"]))], "shifted")
            self.assertGreater(result["importance_mean"][0], 5 * result["importance_mean"][1:].max())

    def test_without_abstention_every_sample_is_in_the_drift_locus(self):
        self.assertEqual(self.with_target["drift_coverage"], 1.0)
        self.assertEqual(self.with_target["rejection_rate"], 0.0)
        self.assertFalse(self.with_target["drift_locus_fallback"])
        self.assertEqual(len(self.with_target["drifting_mask"]), 2 * N)
        self.assertTrue(self.with_target["drifting_mask"].all())

    def test_bar_and_box_plots(self):
        for plot_type in ("bar", "box"):
            with self.subTest(plot_type=plot_type):
                fig = visualize_drift_importance(self.with_target, FEATURES, plot_type=plot_type)

                self.assertIsInstance(fig, Figure)
                self.assertEqual(fig.get_suptitle(), "Feature Importance for Concept Drift (X+Y) Analysis - PFI")
                self.assertEqual([t.get_text() for t in fig.axes[0].get_xticklabels()], FEATURES)

    def test_the_title_names_data_drift_without_the_target(self):
        fig = visualize_drift_importance(self.features_only, FEATURES, include_target=False)

        self.assertEqual(fig.get_suptitle(), "Feature Importance for Data Drift (X-only) Analysis - PFI")
        self.assertEqual(len(fig.axes[0].patches), 3)

    def test_box_plot_falls_back_to_a_note_when_the_scores_do_not_match_the_features(self):
        result = dict(self.with_target)
        result["importance_result"] = dict(result["importance_result"], importances=np.zeros((7, 5)))

        fig = visualize_drift_importance(result, FEATURES, plot_type="box")

        self.assertEqual([t.get_text() for t in fig.axes[0].texts], ["Boxplot not available (SHAP/LIME 1D result)"])


class TestPredictiveImportanceShift(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.analyzer = FeatureImportanceDriftAnalyzer(*_windows())
        cls.result = cls.analyzer.compute_predictive_importance_shift(model_class=RandomForestModel, model_params=MODEL_PARAMS)

    def tearDown(self):
        plt.close("all")

    def test_the_result_has_the_documented_keys(self):
        self.assertEqual(
            set(self.result), {"model_before", "model_after", "accuracy_before", "accuracy_after", "fi_before", "fi_after"}
        )
        self.assertIsInstance(self.result["model_before"], RandomForestModel)
        self.assertIsNot(self.result["model_before"], self.result["model_after"])
        self.assertGreater(self.result["accuracy_before"], 0.9)
        self.assertGreater(self.result["accuracy_after"], 0.9)

    def test_the_deciding_feature_changes_with_the_drift(self):
        before = self.result["fi_before"]["importances_mean"]
        after = self.result["fi_after"]["importances_mean"]

        self.assertEqual(FEATURES[int(np.argmax(before))], "stable")
        self.assertEqual(FEATURES[int(np.argmax(after))], "relabelled")
        self.assertLess(after[1], 0.05)
        self.assertLess(before[2], 0.05)

    def test_bar_and_box_plots(self):
        for plot_type in ("bar", "box"):
            with self.subTest(plot_type=plot_type):
                fig = visualize_predictive_importance_shift(self.result, FEATURES, plot_type=plot_type)

                self.assertIsInstance(fig, Figure)
                self.assertEqual(fig.get_suptitle(), "Predictive Feature Importance (NN Before vs After Drift) - PFI")

    def test_the_bar_plot_has_one_pair_of_bars_per_feature(self):
        fig = visualize_predictive_importance_shift(self.result, FEATURES)

        self.assertEqual(len(fig.axes[0].patches), 6)
        self.assertEqual(len(fig.axes[0].get_legend().get_texts()), 2)


if __name__ == "__main__":
    unittest.main()
