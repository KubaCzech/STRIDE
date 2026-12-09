"""Tests of the drift locus: abstention of the discriminator by confidence and by conformal prediction."""

import unittest
import warnings

import numpy as np

from stride.exceptions import ConfigurationError
from stride.models import MLPModel, RandomForestModel
from stride.xai.importance import AbstainStrategy, FeatureImportanceExplainer, confidence_locus, conformal_locus

FEATURES = ["f_drift", "f_cluster", "f_noise1", "f_noise2"]


def _localized_drift() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Two windows that agree on 83 % of the samples; the rest sits in a cluster that moves along `f_drift`."""
    np.random.seed(42)
    n_invariant, n_drifting = 200, 40
    X0_inv = np.random.normal(loc=0.0, scale=1.0, size=(n_invariant, 4))
    X1_inv = np.random.normal(loc=0.0, scale=1.0, size=(n_invariant, 4))
    X0_drift = np.random.normal(loc=[5.0, 5.0, 0.0, 0.0], scale=0.5, size=(n_drifting, 4))
    X1_drift = np.random.normal(loc=[10.0, 5.0, 0.0, 0.0], scale=0.5, size=(n_drifting, 4))
    X_before = np.vstack([X0_inv, X0_drift])
    X_after = np.vstack([X1_inv, X1_drift])
    y_before = np.random.randint(0, 2, size=len(X_before))
    y_after = np.random.randint(0, 2, size=len(X_after))
    return X_before, y_before, X_after, y_after


class TestFeatureImportanceAbstention(unittest.TestCase):
    def setUp(self):
        self.windows = _localized_drift()

    def _explain(self, model, **params):
        explainer = FeatureImportanceExplainer(model=model, analyses="drift", include_target=False, **params)
        return explainer.explain(*self.windows)

    def test_without_a_strategy_every_sample_is_in_the_locus(self):
        details = self._explain(MLPModel(max_iter=50, random_state=42)).details

        self.assertEqual(details["drift_coverage"], 1.0)
        self.assertEqual(details["rejection_rate"], 0.0)
        self.assertEqual(details["selective_accuracy"], details["discriminator_accuracy"])
        self.assertFalse(details["drift_locus_fallback"])
        self.assertTrue(np.all(details["drift_locus"]))

    def test_confidence_threshold_localization(self):
        model = RandomForestModel(max_depth=4, n_estimators=20, random_state=42)
        baseline = self._explain(model).details
        localized = self._explain(
            model, abstain_strategy=AbstainStrategy.CONFIDENCE_THRESHOLD, tau=0.15, min_samples=10
        ).details

        # The invariant region holds 83 % of the samples, so the locus is small.
        self.assertLess(localized["drift_coverage"], 0.45)
        self.assertGreater(localized["drift_coverage"], 0.05)
        self.assertAlmostEqual(localized["rejection_rate"], 1.0 - localized["drift_coverage"])
        self.assertEqual(int(localized["drift_locus"].sum()), round(localized["drift_coverage"] * 480))

        # On the locus the discriminator is better than on all samples.
        self.assertGreater(localized["selective_accuracy"], 0.80)
        self.assertGreaterEqual(localized["selective_accuracy"], baseline["discriminator_accuracy"])
        self.assertEqual(int(np.argmax(localized["drift_scores"].mean)), 0)

    def test_the_locus_is_the_moving_cluster(self):
        model = RandomForestModel(max_depth=4, n_estimators=20, random_state=42)
        locus = self._explain(model, abstain_strategy="confidence_threshold", min_samples=10).details["drift_locus"]

        # Samples 200-239 and 440-479 are the cluster that moves.
        in_cluster = np.zeros(480, dtype=bool)
        in_cluster[200:240] = True
        in_cluster[440:480] = True
        self.assertGreater(locus[in_cluster].mean(), 0.9)
        self.assertLess(locus[~in_cluster].mean(), 0.3)

    def test_conformal_localization(self):
        localized = self._explain(
            RandomForestModel(n_estimators=10, random_state=42),
            abstain_strategy=AbstainStrategy.CONFORMAL,
            alpha=0.05,
            n_bootstraps=15,
            min_samples=10,
        ).details

        self.assertLess(localized["drift_coverage"], 0.50)
        self.assertGreater(localized["drift_coverage"], 0.02)
        self.assertGreater(localized["selective_accuracy"], 0.75)
        self.assertEqual(int(np.argmax(localized["drift_scores"].mean)), 0)

    def test_small_sample_fallback(self):
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            explanation = self._explain(
                MLPModel(max_iter=30, random_state=42),
                abstain_strategy=AbstainStrategy.CONFIDENCE_THRESHOLD,
                tau=0.49,
                min_samples=1000,
            )

        messages = [str(w.message) for w in caught if issubclass(w.category, UserWarning)]
        self.assertTrue(any("min_samples=1000" in message for message in messages))
        self.assertTrue(explanation.details["drift_locus_fallback"])
        self.assertLess(explanation.details["drift_coverage"], 1.0)
        self.assertEqual(len(explanation.to_frame("drift_importance")), 4)

    def test_global_drift_coverage(self):
        np.random.seed(42)
        X_before = np.random.normal(0, 1, size=(80, 2))
        X_after = np.random.normal(5, 1, size=(80, 2))

        explainer = FeatureImportanceExplainer(
            model=RandomForestModel(n_estimators=10, random_state=42),
            analyses="drift",
            include_target=False,
            abstain_strategy=AbstainStrategy.CONFIDENCE_THRESHOLD,
            tau=0.10,
        )
        details = explainer.explain(X_before, np.zeros(80), X_after, np.ones(80)).details

        self.assertGreater(details["drift_coverage"], 0.85)
        self.assertFalse(details["drift_locus_fallback"])

    def test_an_unknown_strategy_raises(self):
        with self.assertRaises(ValueError) as ctx:
            self._explain(None, abstain_strategy="invalid_strategy")

        self.assertIn("confidence_threshold", str(ctx.exception))


class _FixedProbabilities:
    """Classifier that returns the given probabilities of the detection window."""

    def __init__(self, p_after, classes=(0, 1)):
        self.p_after = np.asarray(p_after, dtype=float)
        self.classes_ = np.array(classes)

    def predict_proba(self, X):
        columns = {0: 1 - self.p_after, 1: self.p_after}
        return np.column_stack([columns[label] for label in self.classes_])


class _OnlyDecisionFunction:
    def decision_function(self, X):
        return np.asarray(X)[:, 0]


class _OnlyPredict:
    def predict(self, X):
        return (np.asarray(X)[:, 0] > 0).astype(int)


class TestConfidenceLocus(unittest.TestCase):
    def test_samples_outside_the_margin_form_the_locus(self):
        model = _FixedProbabilities([0.5, 0.6, 0.66, 0.9, 0.1, 0.34])

        locus = confidence_locus(model, np.zeros((6, 1)), tau=0.15)

        self.assertEqual(locus.tolist(), [False, False, True, True, True, True])

    def test_the_column_of_the_detection_window_is_found_by_its_label(self):
        model = _FixedProbabilities([0.9, 0.5], classes=(1, 0))

        self.assertEqual(confidence_locus(model, np.zeros((2, 1)), tau=0.3).tolist(), [True, False])

    def test_a_decision_function_is_turned_into_a_probability(self):
        locus = confidence_locus(_OnlyDecisionFunction(), np.array([[0.0], [3.0], [-3.0]]), tau=0.3)

        self.assertEqual(locus.tolist(), [False, True, True])

    def test_hard_predictions_are_always_confident(self):
        locus = confidence_locus(_OnlyPredict(), np.array([[1.0], [-1.0]]), tau=0.4)

        self.assertEqual(locus.tolist(), [True, True])

    def test_tau_outside_its_range_raises(self):
        for tau in (-0.1, 0.51):
            with self.subTest(tau=tau), self.assertRaises(ConfigurationError):
                confidence_locus(_FixedProbabilities([0.5]), np.zeros((1, 1)), tau=tau)


class TestConformalLocus(unittest.TestCase):
    def setUp(self):
        X_before, _, X_after, _ = _localized_drift()
        self.X = np.vstack([X_before, X_after])
        self.time_labels = np.array([0] * len(X_before) + [1] * len(X_after))
        self.model = RandomForestModel(n_estimators=10, random_state=42)

    def test_the_locus_is_reproducible_and_the_model_stays_unfitted(self):
        first = conformal_locus(self.model, self.X, self.time_labels, n_bootstraps=5, random_state=1)
        second = conformal_locus(self.model, self.X, self.time_labels, n_bootstraps=5, random_state=1)

        np.testing.assert_array_equal(first, second)
        self.assertEqual(first.dtype, bool)
        self.assertIsNone(getattr(self.model, "model_", None))

    def test_a_larger_alpha_gives_a_larger_locus(self):
        strict = conformal_locus(self.model, self.X, self.time_labels, alpha=0.01, n_bootstraps=5)
        loose = conformal_locus(self.model, self.X, self.time_labels, alpha=0.3, n_bootstraps=5)

        self.assertLessEqual(strict.sum(), loose.sum())
        self.assertTrue(loose[strict].all())

    def test_without_a_usable_bootstrap_every_sample_is_kept(self):
        # Four samples never leave five out of a bootstrap sample.
        locus = conformal_locus(self.model, self.X[:4], np.array([0, 0, 1, 1]), n_bootstraps=3)

        self.assertTrue(locus.all())

    def test_alpha_outside_its_range_raises(self):
        for alpha in (0.0, 1.0):
            with self.subTest(alpha=alpha), self.assertRaises(ConfigurationError):
                conformal_locus(self.model, self.X, self.time_labels, alpha=alpha)


if __name__ == "__main__":
    unittest.main()
