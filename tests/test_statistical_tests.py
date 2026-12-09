"""Tests for the statistical tests drift detector."""

import unittest
import warnings

import numpy as np
import pandas as pd
from sklearn.base import clone

from stride.base import Layer
from stride.exceptions import ConfigurationError, DriftDetectionError
from stride.results import DetectionResult
from stride.xai.stats import StatisticalTestsDetector, StatisticalTestType, binned_divergences

MEASURES = ["kolmogorov_smirnov", "anderson_darling", "wasserstein", "jensen_shannon", "kullback_leibler"]
HYPOTHESIS_TESTS = ["kolmogorov_smirnov", "anderson_darling"]


def _block(seed: int, shift: float = 0.0, n: int = 600) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    return pd.DataFrame({"a": rng.normal(shift, 1, n), "b": rng.normal(0, 1, n)})


def _pair(result: DetectionResult, measure: str, label, feature: str) -> pd.Series:
    evidence = result.evidence
    rows = evidence[(evidence["measure"] == measure) & (evidence["class"] == label) & (evidence["feature"] == feature)]
    assert len(rows) == 1, f"{len(rows)} rows for {measure}, class {label}, feature {feature}"
    return rows.iloc[0]


class TestStatisticalTestsDetector(unittest.TestCase):
    def setUp(self):
        self.y = np.repeat([0, 1], 300)

    def test_follows_the_data_layer_contract(self):
        detector = StatisticalTestsDetector(alpha=0.01)

        self.assertEqual(detector.name, "statistical_tests_detector")
        self.assertEqual(detector.layers(), (Layer.DATA,))
        self.assertEqual(StatisticalTestsDetector.default_params()["alpha"], 0.05)
        self.assertEqual(clone(detector).get_params(), detector.get_params())

        result = detector.detect(_block(0), self.y, _block(1), self.y)

        self.assertIsInstance(result, DetectionResult)
        self.assertIs(detector.result_, result)
        self.assertEqual(detector.feature_names_in_, ["a", "b"])

    def test_shifted_feature_is_flagged_and_unchanged_one_is_not(self):
        result = StatisticalTestsDetector().detect(_block(0), self.y, _block(1, shift=1.0), self.y)

        for label in (0, 1):
            for measure in MEASURES:
                with self.subTest(label=label, measure=measure):
                    self.assertTrue(_pair(result, measure, label, "a")["flagged"])
            for measure in ("wasserstein", "jensen_shannon", "kullback_leibler"):
                with self.subTest(label=label, measure=measure):
                    self.assertFalse(_pair(result, measure, label, "b")["flagged"])
        self.assertTrue(result.drift)
        self.assertEqual(result.strength, 1.0)

    def test_windows_of_one_distribution_do_not_drift(self):
        result = StatisticalTestsDetector().detect(_block(0), self.y, _block(1), self.y)

        self.assertFalse(result.drift)
        self.assertEqual(result.details["skipped_classes"], [])

    def test_evidence_has_one_row_per_measure_class_and_feature(self):
        result = StatisticalTestsDetector().detect(_block(0), self.y, _block(1, shift=1.0), self.y)

        evidence = result.evidence
        self.assertEqual(list(evidence.columns), ["class", "feature", "measure", "value", "flagged", "p_value", "threshold"])
        self.assertEqual(len(evidence), len(MEASURES) * 2 * 2)
        tests = evidence[evidence["measure"].isin(HYPOTHESIS_TESTS)]
        distances = evidence[~evidence["measure"].isin(HYPOTHESIS_TESTS)]
        self.assertTrue(tests["p_value"].between(0, 1).all())
        self.assertTrue((tests["threshold"] == 0.05).all())
        self.assertTrue((tests["flagged"] == (tests["p_value"] < 0.05)).all())
        self.assertTrue(distances["p_value"].isna().all())
        self.assertTrue((distances["flagged"] == (distances["value"] > distances["threshold"])).all())
        self.assertEqual(
            distances.groupby("measure")["threshold"].first().to_dict(),
            {"wasserstein": 0.1, "jensen_shannon": 0.05, "kullback_leibler": 0.1},
        )

    def test_the_decision_counts_measures_that_signal_drift(self):
        # Feature "a" changes in class 0 only: one of four pairs.
        after = _block(1)
        after.loc[self.y == 0, "a"] += 2.0
        distances = ["wasserstein", "jensen_shannon"]

        strict = StatisticalTestsDetector(distances, drift_thr=0.25).detect(_block(0), self.y, after, self.y)
        default = StatisticalTestsDetector(distances).detect(_block(0), self.y, after, self.y)

        self.assertEqual(list(strict.details["measures"]["flagged_share"]), [0.25, 0.25])
        self.assertFalse(strict.drift)
        self.assertEqual(strict.strength, 0.0)
        self.assertTrue(default.drift)
        self.assertEqual(list(default.details["measures"]["drift"]), [True, True])

    def test_class_missing_in_one_window_is_skipped(self):
        y_after = np.zeros(600, dtype=int)

        result = StatisticalTestsDetector().detect(_block(0), self.y, _block(1), y_after)

        missing = result.evidence[result.evidence["class"] == 1]
        self.assertEqual(len(missing), len(MEASURES) * 2)
        self.assertTrue(missing["value"].isna().all())
        self.assertFalse(missing["flagged"].any())
        self.assertTrue(result.evidence.loc[result.evidence["class"] == 0, "value"].notna().all())
        self.assertEqual(result.details["skipped_classes"], [1])
        self.assertEqual(set(result.details["measures"]["n_evaluated"]), {2})
        self.assertIn("of 10 measurements flagged", result.summary())

    def test_windows_without_a_common_class_cannot_be_compared(self):
        with self.assertRaises(DriftDetectionError):
            StatisticalTestsDetector().detect(_block(0), np.zeros(600), _block(1), np.ones(600))

    def test_feature_constant_in_both_windows_has_no_drift(self):
        before, after = _block(0).assign(b=1.0), _block(1).assign(b=1.0)

        result = StatisticalTestsDetector().detect(before, self.y, after, self.y)

        for measure in MEASURES:
            with self.subTest(measure=measure):
                self.assertFalse(_pair(result, measure, 0, "b")["flagged"])
        self.assertEqual(_pair(result, "anderson_darling", 0, "b")["p_value"], 1.0)
        self.assertEqual(_pair(result, "jensen_shannon", 0, "b")["value"], 0.0)

    def test_a_test_that_is_not_defined_for_a_tiny_class_has_no_value(self):
        # Class 1 has one sample before and two after (then one after): too few for Anderson-Darling.
        for n_after in (2, 1):
            with self.subTest(n_after=n_after), warnings.catch_warnings():
                warnings.simplefilter("error")
                y_before = np.array([0] * 599 + [1])
                y_after = np.array([0] * (600 - n_after) + [1] * n_after)

                result = StatisticalTestsDetector().detect(_block(0), y_before, _block(1), y_after)

                tiny = _pair(result, "anderson_darling", 1, "a")
                self.assertTrue(np.isnan(tiny["value"]))
                self.assertFalse(tiny["flagged"])
                self.assertFalse(np.isnan(_pair(result, "kolmogorov_smirnov", 1, "a")["value"]))
                measures = result.details["measures"].set_index("measure")["n_evaluated"]
                self.assertEqual(measures["anderson_darling"], 2)
                self.assertEqual(measures["kolmogorov_smirnov"], 4)

    def test_detection_raises_no_warning(self):
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            StatisticalTestsDetector().detect(_block(0), self.y, _block(1, shift=3.0), self.y)

    def test_tests_are_given_as_members_or_text(self):
        for tests, expected in (
            (StatisticalTestType.KolmogorovSmirnov, ["kolmogorov_smirnov"]),
            ("wasserstein", ["wasserstein"]),
            ([StatisticalTestType.JensenShannon, "anderson_darling"], ["jensen_shannon", "anderson_darling"]),
            (StatisticalTestType.All, MEASURES),
        ):
            with self.subTest(tests=tests):
                result = StatisticalTestsDetector(tests).detect(_block(0), self.y, _block(1), self.y)
                self.assertEqual(list(result.details["measures"]["measure"]), expected)

    def test_rank_correlation_is_not_a_two_sample_test(self):
        # Removed: it correlated the samples of two independent windows paired by their position.
        self.assertNotIn("spearman", [member.value for member in StatisticalTestType])
        with self.assertRaises(ConfigurationError):
            StatisticalTestsDetector("spearman").detect(_block(0), self.y, _block(1), self.y)

    def test_wrong_parameters_raise_when_the_analysis_runs(self):
        for params in (
            {"tests": []},
            {"alpha": 0.0},
            {"alpha": 1.0},
            {"drift_thr": 2.0},
            {"decision_thr": -0.5},
            {"js_thr": -1.0},
            {"bins": 1},
            {"bins": 2.5},
        ):
            with self.subTest(params=params):
                detector = StatisticalTestsDetector(**params)
                with self.assertRaises(ConfigurationError):
                    detector.detect(_block(0), self.y, _block(1), self.y)


class TestBinnedDivergences(unittest.TestCase):
    def _mean_divergences(self, n: int, shift: float, repetitions: int = 200) -> np.ndarray:
        rng = np.random.default_rng(n)
        values = [binned_divergences(rng.normal(size=n), rng.normal(shift, 1, n)) for _ in range(repetitions)]
        return np.mean(values, axis=0)

    def test_samples_of_one_distribution_have_no_divergence_at_any_size(self):
        # A plain 30-bin histogram estimate gives a Jensen-Shannon divergence of 0.27 at n = 30 and 0.08 at n = 100.
        for n in (30, 100, 300, 1000):
            with self.subTest(n=n):
                js, kl = self._mean_divergences(n, shift=0.0)
                self.assertLess(js, 0.01)
                self.assertLess(kl, 0.03)

    def test_samples_of_one_distribution_are_rarely_flagged_at_the_default_thresholds(self):
        rng = np.random.default_rng(0)
        for n in (30, 100, 300):
            with self.subTest(n=n):
                values = np.array([binned_divergences(rng.normal(size=n), rng.normal(size=n)) for _ in range(300)])
                self.assertLess(np.mean(values[:, 0] > 0.05), 0.05)
                self.assertLess(np.mean(values[:, 1] > 0.1), 0.15)

    def test_a_shift_of_one_standard_deviation_is_seen_at_any_size(self):
        for n in (100, 300, 1000):
            with self.subTest(n=n):
                js, kl = self._mean_divergences(n, shift=1.0)
                self.assertGreater(js, 0.05)
                self.assertGreater(kl, 0.1)
                # The value it converges to does not depend on the sample size.
                self.assertAlmostEqual(js, 0.10, delta=0.03)

    def test_does_not_depend_on_the_unit_of_the_feature(self):
        rng = np.random.default_rng(0)
        before, after = rng.normal(size=200), rng.normal(0.5, 1, 200)

        plain = binned_divergences(before, after)
        rescaled = binned_divergences(1000 * before - 7, 1000 * after - 7)

        np.testing.assert_allclose(plain, rescaled)

    def test_identical_and_disjoint_samples(self):
        sample = np.random.default_rng(0).normal(size=400)

        self.assertEqual(binned_divergences(sample, sample), (0.0, 0.0))
        js, kl = binned_divergences(sample, sample + 100)
        self.assertGreater(js, 0.6)
        self.assertLessEqual(js, np.log(2))
        self.assertGreater(kl, 1.0)

    def test_constant_samples(self):
        self.assertEqual(binned_divergences(np.ones(50), np.ones(80)), (0.0, 0.0))


if __name__ == "__main__":
    unittest.main()
