"""Tests for the descriptive statistics drift detector."""

import unittest

import numpy as np
import pandas as pd
from sklearn.base import clone

from stride.base import Layer
from stride.exceptions import ConfigurationError, DimensionalityError, DriftDetectionError
from stride.results import DetectionResult
from stride.xai.stats import DescriptiveStatisticsDetector, StatisticsType, class_statistics, relative_change

FEATURES = ["a", "b", "c", "d", "e"]


def _block(seed: int, scale: dict | None = None, n: int = 400) -> pd.DataFrame:
    """Features with mean 10 and standard deviation 1; `scale` multiplies chosen features."""
    rng = np.random.default_rng(seed)
    X = pd.DataFrame(rng.normal(10, 1, (n, len(FEATURES))), columns=FEATURES)
    for feature, factor in (scale or {}).items():
        X[feature] *= factor
    return X


class TestDescriptiveStatisticsDetector(unittest.TestCase):
    def setUp(self):
        self.y = np.tile([0, 1], 200)

    def _evidence(self, result: DetectionResult, measure: str, feature: str | None = None) -> pd.DataFrame:
        rows = result.evidence[result.evidence["measure"] == measure]
        return rows if feature is None else rows[rows["feature"] == feature]

    def test_follows_the_data_layer_contract(self):
        detector = DescriptiveStatisticsDetector(thr=0.3)

        self.assertEqual(detector.name, "descriptive_statistics_detector")
        self.assertEqual(detector.layers(), (Layer.DATA,))
        self.assertEqual(DescriptiveStatisticsDetector.default_params()["thr"], 0.2)
        self.assertEqual(clone(detector).get_params(), detector.get_params())

        result = detector.detect(_block(0), self.y, _block(1), self.y)

        self.assertIsInstance(result, DetectionResult)
        self.assertIs(detector.result_, result)
        self.assertEqual(detector.feature_names_in_, FEATURES)
        self.assertEqual(list(detector.classes_), [0, 1])

    def test_windows_of_one_distribution_do_not_drift(self):
        result = DescriptiveStatisticsDetector(["mean", "median", "std"]).detect(_block(0), self.y, _block(1), self.y)

        self.assertFalse(result.drift)
        self.assertEqual(result.strength, 0.0)
        self.assertTrue(result.flagged().empty)

    def test_a_decrease_is_flagged_like_an_increase(self):
        detector = DescriptiveStatisticsDetector(StatisticsType.Mean)

        increase = detector.detect(_block(0), self.y, _block(1, {"a": 1.5}), self.y)
        decrease = detector.detect(_block(0), self.y, _block(1, {"a": 0.5}), self.y)

        for result, sign in ((increase, 1), (decrease, -1)):
            rows = self._evidence(result, "mean", "a")
            self.assertTrue(rows["flagged"].all())
            self.assertTrue((np.sign(rows["value"]) == sign).all())
            self.assertFalse(self._evidence(result, "mean", "b")["flagged"].any())

    def test_evidence_holds_the_statistic_in_both_windows_and_its_relative_change(self):
        before, after = _block(0), _block(1, {"a": 1.5})

        result = DescriptiveStatisticsDetector("mean").detect(before, self.y, after, self.y)

        self.assertEqual(list(result.evidence.columns), ["class", "feature", "measure", "value", "flagged", "before", "after"])
        self.assertEqual(len(result.evidence), 2 * len(FEATURES))
        row = result.evidence[(result.evidence["class"] == 1) & (result.evidence["feature"] == "a")].iloc[0]
        mean_before, mean_after = before.loc[self.y == 1, "a"].mean(), after.loc[self.y == 1, "a"].mean()
        self.assertAlmostEqual(row["before"], mean_before)
        self.assertAlmostEqual(row["after"], mean_after)
        self.assertAlmostEqual(row["value"], (mean_after - mean_before) / mean_before)

    def test_a_single_shifted_pair_does_not_make_a_statistic_signal_drift(self):
        # One of ten (class, feature) pairs: feature "a" changes in class 0 only.
        after = _block(1)
        after.loc[self.y == 0, "a"] *= 1.5

        by_share = DescriptiveStatisticsDetector("mean").detect(_block(0), self.y, after, self.y)
        by_any = DescriptiveStatisticsDetector("mean", drift_thr=0.0).detect(_block(0), self.y, after, self.y)

        self.assertEqual(int(by_share.evidence["flagged"].sum()), 1)
        self.assertFalse(by_share.drift)
        self.assertAlmostEqual(by_share.details["measures"]["flagged_share"].iloc[0], 0.1)
        self.assertTrue(by_any.drift)

    def test_the_decision_needs_enough_statistics_to_signal_drift(self):
        # A wider spread around the same centre: of the three statistics only the standard deviation changes.
        rng = np.random.default_rng(1)
        after = pd.DataFrame(rng.normal(10, 2, (400, len(FEATURES))), columns=FEATURES)
        statistics = ["mean", "median", "std"]

        result = DescriptiveStatisticsDetector(statistics).detect(_block(0), self.y, after, self.y)
        lenient = DescriptiveStatisticsDetector(statistics, decision_thr=0.3).detect(_block(0), self.y, after, self.y)

        measures = result.details["measures"].set_index("measure")
        self.assertEqual(measures["drift"].to_dict(), {"mean": False, "median": False, "std": True})
        self.assertAlmostEqual(result.strength, 1 / 3)
        self.assertEqual(result.threshold, 0.4)
        self.assertFalse(result.drift)
        self.assertTrue(lenient.drift)

    def test_statistics_are_given_as_members_or_text(self):
        for statistics, expected in (
            (StatisticsType.Mean, ["mean"]),
            ("std", ["std"]),
            ([StatisticsType.Min, "max", "min"], ["min", "max"]),
            (StatisticsType.All, ["mean", "std", "min", "max", "median", "imbalance_ratio"]),
            ("all", ["mean", "std", "min", "max", "median", "imbalance_ratio"]),
        ):
            with self.subTest(statistics=statistics):
                result = DescriptiveStatisticsDetector(statistics).detect(_block(0), self.y, _block(1), self.y)
                self.assertEqual(list(result.details["measures"]["measure"]), expected)

    def test_wrong_parameters_raise_when_the_analysis_runs(self):
        for params in (
            {"statistics": "variance"},
            {"statistics": []},
            {"thr": -0.1},
            {"drift_thr": 1.5},
            {"decision_thr": -1},
        ):
            with self.subTest(params=params):
                detector = DescriptiveStatisticsDetector(**params)
                with self.assertRaises(ConfigurationError):
                    detector.detect(_block(0), self.y, _block(1), self.y)

    def test_imbalance_ratio_compares_the_class_shares(self):
        y_after = np.array([0] * 300 + [1] * 100)

        result = DescriptiveStatisticsDetector("imbalance_ratio").detect(_block(0), self.y, _block(1), y_after)

        rows = result.evidence.set_index("class")
        self.assertTrue(rows["feature"].isna().all())
        self.assertAlmostEqual(rows.at[0, "before"], 0.5)
        self.assertAlmostEqual(rows.at[0, "after"], 0.75)
        self.assertAlmostEqual(rows.at[0, "value"], 0.5)
        self.assertAlmostEqual(rows.at[1, "value"], -0.5)
        self.assertTrue(result.drift)

    def test_a_class_missing_from_one_window_is_compared_by_its_share_only(self):
        y_after = np.zeros(400, dtype=int)

        result = DescriptiveStatisticsDetector(["mean", "imbalance_ratio"]).detect(_block(0), self.y, _block(1), y_after)

        means = self._evidence(result, "mean").set_index("class")
        self.assertTrue(means.loc[0, "value"].notna().all())
        self.assertTrue(means.loc[1, "value"].isna().all())
        self.assertTrue(means.loc[1, "before"].notna().all())
        self.assertTrue(means.loc[1, "after"].isna().all())
        self.assertFalse(means.loc[1, "flagged"].any())
        self.assertEqual(result.details["measures"].set_index("measure").at["mean", "n_evaluated"], len(FEATURES))
        vanished = self._evidence(result, "imbalance_ratio").set_index("class").loc[1]
        self.assertEqual(vanished["value"], -1.0)
        self.assertTrue(vanished["flagged"])

    def test_a_class_that_appears_has_an_infinite_change_of_its_share(self):
        y_before = np.zeros(400, dtype=int)

        result = DescriptiveStatisticsDetector("imbalance_ratio").detect(_block(0), y_before, _block(1), self.y)

        appeared = result.evidence.set_index("class").loc[1]
        self.assertEqual(appeared["value"], np.inf)
        self.assertTrue(appeared["flagged"])

    def test_windows_without_a_common_class_cannot_be_compared(self):
        with self.assertRaises(DriftDetectionError):
            DescriptiveStatisticsDetector("mean").detect(_block(0), np.zeros(400), _block(1), np.ones(400))

    def test_a_statistic_that_cannot_be_computed_does_not_take_part(self):
        # Class 1 has one sample in the detection window, so its standard deviation is missing there.
        y_after = np.array([0] * 399 + [1])

        result = DescriptiveStatisticsDetector("std").detect(_block(0), self.y, _block(1), y_after)

        rows = self._evidence(result, "std")
        self.assertTrue(rows.loc[rows["class"] == 1, "value"].isna().all())
        self.assertFalse(rows.loc[rows["class"] == 1, "flagged"].any())
        self.assertEqual(result.details["measures"]["n_evaluated"].iloc[0], len(FEATURES))

    def test_arrays_get_generated_feature_names(self):
        result = DescriptiveStatisticsDetector("mean").detect(_block(0).to_numpy(), self.y, _block(1).to_numpy(), self.y)

        self.assertEqual(list(result.evidence["feature"].unique()), ["x0", "x1", "x2", "x3", "x4"])

    def test_windows_with_different_features_raise(self):
        with self.assertRaises(DimensionalityError):
            DescriptiveStatisticsDetector().detect(_block(0), self.y, _block(1)[["a", "b"]], self.y)


class TestRelativeChange(unittest.TestCase):
    def test_is_signed_and_relative_to_the_size_before(self):
        self.assertAlmostEqual(relative_change(4.0, 5.0), 0.25)
        self.assertAlmostEqual(relative_change(4.0, 3.0), -0.25)
        self.assertAlmostEqual(relative_change(-4.0, -5.0), -0.25)

    def test_from_zero(self):
        self.assertEqual(relative_change(0.0, 0.0), 0.0)
        self.assertEqual(relative_change(0.0, 2.0), np.inf)
        self.assertEqual(relative_change(0.0, -2.0), -np.inf)

    def test_missing_values_give_a_missing_change(self):
        self.assertTrue(np.isnan(relative_change(np.nan, 1.0)))
        self.assertTrue(np.isnan(relative_change(1.0, np.nan)))


class TestClassStatistics(unittest.TestCase):
    def test_has_one_row_per_class_feature_and_statistic(self):
        y = np.tile([0, 1], 200)
        before, after = _block(0), _block(1)

        table = class_statistics(before, y, after, y)

        self.assertEqual(list(table.columns), ["class", "feature", "statistic", "before", "after"])
        self.assertEqual(len(table), 2 * len(FEATURES) * 3)
        row = table[(table["class"] == 1) & (table["feature"] == "c") & (table["statistic"] == "median")].iloc[0]
        self.assertAlmostEqual(row["before"], before.loc[y == 1, "c"].median())
        self.assertAlmostEqual(row["after"], after.loc[y == 1, "c"].median())

    def test_a_class_missing_from_a_window_has_no_value_there(self):
        y = np.tile([0, 1], 200)

        table = class_statistics(_block(0), y, _block(1), np.zeros(400, dtype=int), statistics=["mean"])

        missing = table[table["class"] == 1]
        self.assertTrue(missing["before"].notna().all())
        self.assertTrue(missing["after"].isna().all())

    def test_an_unknown_statistic_raises(self):
        y = np.tile([0, 1], 200)

        with self.assertRaises(ConfigurationError):
            class_statistics(_block(0), y, _block(1), y, statistics=["mean", "imbalance_ratio"])


if __name__ == "__main__":
    unittest.main()
