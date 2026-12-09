"""Tests of the contracts in `stride.base`, `stride.results` and `stride.validation`.

Each shape of input and each layer is exercised by a small analyzer defined here, written the way
the analyzers of the package are written.
"""

import unittest

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.figure import Figure
from sklearn.base import clone

from stride.base import (
    DataLayerMixin,
    DriftAnalyzer,
    ExplanationLayerMixin,
    Layer,
    ModelLayerMixin,
    StreamAnalyzer,
    WindowPairAnalyzer,
    WindowSequenceAnalyzer,
)
from stride.exceptions import ConfigurationError, DataValidationError, DimensionalityError, StrideError
from stride.results import EVIDENCE_COLUMNS, DetectionResult, DriftDescription, Explanation, evidence_frame
from stride.validation import (
    check_features,
    check_in_range,
    check_labels,
    check_option,
    check_window_pair,
    check_window_sequence,
    sorted_classes,
)


def _plot_shift(explanation: Explanation, color: str = "C0") -> Figure:
    fig, ax = plt.subplots()
    table = explanation.tables["shift"]
    ax.bar(np.arange(len(table)), table["shift"], color=color)
    ax.set_xticks(np.arange(len(table)), table["feature"])
    return fig


class MeanShiftDetector(DataLayerMixin, ExplanationLayerMixin, WindowPairAnalyzer):
    """Flags the features whose class mean moves by more than `threshold`; belongs to two layers."""

    def __init__(self, threshold: float = 0.5, min_share: float = 0.0) -> None:
        self.threshold = threshold
        self.min_share = min_share

    def _evidence(self, X_before, y_before, X_after, y_after) -> pd.DataFrame:
        check_in_range(self.threshold, "threshold", low=0)
        windows = self._validate_windows(X_before, y_before, X_after, y_after)
        rows = []
        for label in windows.common_classes:
            before, after = windows.of_class(label)
            for feature, value in (after.mean() - before.mean()).abs().items():
                rows.append(
                    {
                        "class": label,
                        "feature": feature,
                        "measure": "mean shift",
                        "value": value,
                        "flagged": value > self.threshold,
                    }
                )
        return evidence_frame(rows)

    def detect(self, X_before, y_before, X_after, y_after) -> DetectionResult:
        evidence = self._evidence(X_before, y_before, X_after, y_after)
        share = float(evidence["flagged"].mean())
        self.result_ = DetectionResult(
            self.name, drift=share > self.min_share, strength=share, threshold=self.min_share, evidence=evidence
        )
        return self.result_

    def explain(self, X_before, y_before, X_after, y_after) -> Explanation:
        evidence = self._evidence(X_before, y_before, X_after, y_after)
        shift = evidence.groupby("feature", sort=False)["value"].max().rename("shift").reset_index()
        self.explanation_ = Explanation(
            self.name, tables={"shift": shift, "evidence": evidence}, plotters={"shift": _plot_shift}
        )
        return self.explanation_


class RunLengthDetector(ModelLayerMixin, StreamAnalyzer):
    """Reports drift after `run_length` consecutive errors, and a warning from half of that."""

    display_name = "Run of errors"

    def __init__(self, run_length: int = 4) -> None:
        self.run_length = run_length
        self.reset()

    def reset(self) -> None:
        self.n_seen_ = 0
        self._run = 0
        self._last = None

    def update(self, x) -> None:
        self._run = self._run + 1 if x else 0
        if self.drift_detected:
            self._last = DriftDescription(detected_at=self.n_seen_, drift_start_index=self.n_seen_ - self._run + 1)
        self.n_seen_ += 1

    @property
    def drift_detected(self) -> bool:
        return self._run == self.run_length

    @property
    def warning_detected(self) -> bool:
        return self._run >= self.run_length / 2

    def describe(self) -> DriftDescription | None:
        return self._last


class WindowMeans(ExplanationLayerMixin, WindowSequenceAnalyzer):
    """Tabulates the feature means of every window of a stream."""

    def __init__(self, window_size: int = 50) -> None:
        self.window_size = window_size

    def explain(self, X, y) -> Explanation:
        sequence = self._split_windows(X, y, self.window_size)
        means = pd.DataFrame([features.mean() for features, _ in sequence.windows])
        self.explanation_ = Explanation(self.name, tables={"means": means.rename_axis("window").reset_index()})
        return self.explanation_


def _windows(shift: float = 2.0, n: int = 100) -> tuple[pd.DataFrame, np.ndarray, pd.DataFrame, np.ndarray]:
    rng = np.random.default_rng(0)
    X_before = pd.DataFrame(rng.normal(size=(n, 3)), columns=["a", "b", "c"])
    X_after = pd.DataFrame(rng.normal(size=(n, 3)), columns=["a", "b", "c"])
    X_after["a"] += shift
    y = np.tile(["no", "yes"], n // 2)
    return X_before, y, X_after, y.copy()


class TestIdentityAndParameters(unittest.TestCase):
    def test_names_are_derived_from_the_class_name(self):
        self.assertEqual(
            (MeanShiftDetector.name, MeanShiftDetector.display_name), ("mean_shift_detector", "Mean Shift Detector")
        )

    def test_a_class_can_set_its_names(self):
        self.assertEqual((RunLengthDetector.name, RunLengthDetector.display_name), ("run_length_detector", "Run of errors"))

    def test_acronyms_stay_together(self):
        class DualADWINProbe(DriftAnalyzer):
            pass

        self.assertEqual((DualADWINProbe.name, DualADWINProbe.display_name), ("dual_adwin_probe", "Dual ADWIN Probe"))

    def test_layers_come_from_the_mixins_in_a_fixed_order(self):
        self.assertEqual(MeanShiftDetector.layers(), (Layer.DATA, Layer.EXPLANATION))
        self.assertEqual(RunLengthDetector.layers(), (Layer.MODEL,))
        self.assertEqual(WindowMeans.layers(), (Layer.EXPLANATION,))
        self.assertEqual(WindowPairAnalyzer.layers(), ())
        self.assertEqual(Layer.DATA, "data")

    def test_parameters_work_as_in_scikit_learn(self):
        detector = MeanShiftDetector(threshold=1.5)

        self.assertEqual(detector.get_params(), {"threshold": 1.5, "min_share": 0.0})
        self.assertEqual(repr(detector), "MeanShiftDetector(threshold=1.5)")
        self.assertIs(detector.set_params(min_share=0.2), detector)
        copy = clone(detector)
        self.assertIsNot(copy, detector)
        self.assertEqual(copy.get_params(), {"threshold": 1.5, "min_share": 0.2})

    def test_default_parameters_are_known_without_an_object(self):
        self.assertEqual(MeanShiftDetector.default_params(), {"threshold": 0.5, "min_share": 0.0})
        self.assertEqual(MeanShiftDetector().get_params(), MeanShiftDetector.default_params())

    def test_an_unknown_parameter_raises(self):
        with self.assertRaises(ValueError):
            MeanShiftDetector().set_params(alpha=0.1)

    def test_the_contracts_are_abstract(self):
        class NoDetect(DataLayerMixin, WindowPairAnalyzer):
            pass

        class NoUpdate(StreamAnalyzer):
            def reset(self) -> None:
                pass

        class NoDescribe(ModelLayerMixin, StreamAnalyzer):
            drift_detected = False
            warning_detected = False

            def update(self, x) -> None:
                pass

            def reset(self) -> None:
                pass

        class NoExplain(ExplanationLayerMixin, WindowSequenceAnalyzer):
            pass

        for incomplete in (NoDetect, NoUpdate, NoDescribe, NoExplain):
            with self.subTest(analyzer=incomplete.__name__), self.assertRaises(TypeError):
                incomplete()


class TestWindowPairAnalyzer(unittest.TestCase):
    def tearDown(self):
        plt.close("all")

    def test_one_detector_is_reused_for_several_window_pairs(self):
        detector = MeanShiftDetector(threshold=1.0)

        drifted = detector.detect(*_windows(shift=2.0))
        stable = detector.detect(*_windows(shift=0.0))

        self.assertTrue(drifted.drift)
        self.assertFalse(stable.drift)
        self.assertIs(detector.result_, stable)

    def test_the_result_carries_the_decision_and_its_evidence(self):
        result = MeanShiftDetector(threshold=1.0).detect(*_windows())

        self.assertEqual(result.method, "mean_shift_detector")
        self.assertAlmostEqual(result.strength, 2 / 6)
        self.assertEqual(list(result.evidence.columns), list(EVIDENCE_COLUMNS))
        self.assertEqual(len(result.evidence), 6)
        flagged = result.flagged()
        self.assertEqual(flagged["feature"].tolist(), ["a", "a"])
        self.assertEqual(flagged["class"].tolist(), ["no", "yes"])

    def test_the_features_and_classes_are_remembered(self):
        detector = MeanShiftDetector()
        detector.detect(*_windows())

        self.assertEqual(detector.feature_names_in_, ["a", "b", "c"])
        self.assertEqual(detector.n_features_in_, 3)
        self.assertEqual(detector.classes_, ["no", "yes"])

    def test_arrays_and_frames_give_the_same_result(self):
        X_before, y_before, X_after, y_after = _windows()
        detector = MeanShiftDetector(threshold=1.0)

        from_frames = detector.detect(X_before, y_before, X_after, y_after)
        from_arrays = detector.detect(X_before.to_numpy(), list(y_before), X_after.to_numpy(), pd.Series(y_after))

        np.testing.assert_allclose(from_arrays.evidence["value"], from_frames.evidence["value"])
        self.assertEqual(detector.feature_names_in_, ["x0", "x1", "x2"])

    def test_the_inputs_are_not_changed(self):
        X_before, y_before, X_after, y_after = _windows()
        X_after.index = X_after.index + 1000
        snapshot = X_after.copy()

        MeanShiftDetector().detect(X_before, y_before, X_after, y_after)

        pd.testing.assert_frame_equal(X_after, snapshot)

    def test_a_class_missing_from_one_window_is_listed_but_not_compared(self):
        X_before, y_before, X_after, y_after = _windows()
        y_after[:] = "yes"
        detector = MeanShiftDetector()

        result = detector.detect(X_before, y_before, X_after, y_after)

        self.assertEqual(detector.classes_, ["no", "yes"])
        self.assertEqual(set(result.evidence["class"]), {"yes"})

    def test_an_analyzer_of_two_layers_detects_and_explains(self):
        analyzer = MeanShiftDetector(threshold=1.0)

        explanation = analyzer.explain(*_windows())

        self.assertIs(analyzer.explanation_, explanation)
        self.assertEqual(list(explanation.tables), ["shift", "evidence"])
        self.assertEqual(explanation.to_frame()["feature"].tolist(), ["a", "b", "c"])
        self.assertEqual(explanation.to_frame("evidence").shape, (6, 5))
        self.assertEqual(explanation.plots, ["shift"])
        self.assertIsInstance(explanation.plot(), Figure)
        self.assertIsInstance(explanation.plot("shift", color="C3"), Figure)

    def test_a_wrong_parameter_is_reported_when_the_analysis_runs(self):
        detector = MeanShiftDetector(threshold=-1)

        with self.assertRaises(ConfigurationError):
            detector.detect(*_windows())


class TestStreamAnalyzer(unittest.TestCase):
    STREAM = [0, 1, 1, 0, 1, 1, 1, 1, 1, 0, 1, 1, 1, 1]

    def test_a_new_analyzer_is_ready_for_updates(self):
        detector = RunLengthDetector(run_length=2)

        detector.update(1)
        self.assertTrue(detector.warning_detected)
        self.assertFalse(detector.drift_detected)
        detector.update(1)
        self.assertTrue(detector.drift_detected)
        self.assertEqual(detector.describe(), DriftDescription(detected_at=1, drift_start_index=0))

    def test_process_returns_the_positions_of_the_detections(self):
        detector = RunLengthDetector(run_length=4)

        self.assertEqual(detector.process(self.STREAM), [7, 13])
        self.assertEqual(detector.n_seen_, len(self.STREAM))
        self.assertEqual(detector.describe().drift_start_index, 10)

    def test_process_starts_from_a_clean_state(self):
        detector = RunLengthDetector(run_length=4)

        self.assertEqual(detector.process(self.STREAM), detector.process(self.STREAM))

    def test_reset_forgets_the_stream(self):
        detector = RunLengthDetector(run_length=4)
        detector.process(self.STREAM)

        detector.reset()

        self.assertEqual(detector.n_seen_, 0)
        self.assertIsNone(detector.describe())

    def test_new_parameters_reset_the_analyzer(self):
        detector = RunLengthDetector(run_length=4)
        detector.process(self.STREAM)

        detector.set_params(run_length=2)

        self.assertEqual(detector.n_seen_, 0)
        self.assertEqual(detector.process(self.STREAM), [2, 5, 11])

    def test_a_clone_has_the_parameters_and_no_history(self):
        detector = RunLengthDetector(run_length=3)
        detector.process(self.STREAM)

        copy = clone(detector)

        self.assertEqual(copy.run_length, 3)
        self.assertEqual(copy.n_seen_, 0)


class TestWindowSequenceAnalyzer(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(0)
        self.X = rng.normal(size=(230, 2))
        self.X[100:] += 3.0
        self.y = np.arange(230) % 2

    def test_the_stream_is_cut_into_complete_windows(self):
        analyzer = WindowMeans(window_size=50)

        explanation = analyzer.explain(self.X, self.y)

        means = explanation.to_frame()
        self.assertEqual(analyzer.n_windows_, 4)
        self.assertEqual(means["window"].tolist(), [0, 1, 2, 3])
        self.assertEqual(analyzer.feature_names_in_, ["x0", "x1"])
        self.assertEqual(analyzer.classes_, [0, 1])
        self.assertLess(means["x0"].iloc[1], 1.0)
        self.assertGreater(means["x0"].iloc[2], 2.0)

    def test_a_stream_shorter_than_two_windows_raises(self):
        with self.assertRaises(DimensionalityError):
            WindowMeans(window_size=200).explain(self.X, self.y)

    def test_the_window_size_must_be_a_positive_integer(self):
        for window_size in (0, -5, 12.5):
            with self.subTest(window_size=window_size), self.assertRaises(ConfigurationError):
                WindowMeans(window_size=window_size).explain(self.X, self.y)

    def test_the_tail_that_does_not_fill_a_window_is_counted(self):
        sequence = check_window_sequence(self.X, self.y, 50)

        self.assertEqual((len(sequence), sequence.n_dropped, sequence.window_size), (4, 30, 50))
        features, labels = sequence.windows[-1]
        self.assertEqual((features.shape, labels.shape), ((50, 2), (50,)))
        self.assertEqual(features.index.tolist(), list(range(50)))


class TestValidation(unittest.TestCase):
    def setUp(self):
        self.X_before, self.y_before, self.X_after, self.y_after = _windows()

    def test_feature_names_become_text(self):
        frame = pd.DataFrame(np.zeros((3, 2)), columns=[0, 1])

        self.assertEqual(list(check_features(frame).columns), ["0", "1"])
        self.assertEqual(list(check_features(np.zeros((3, 2))).columns), ["x0", "x1"])
        self.assertEqual(list(check_features(np.zeros((3, 2)), feature_names=["u", "v"]).columns), ["u", "v"])

    def test_the_names_of_one_frame_are_used_for_an_array(self):
        windows = check_window_pair(self.X_before.to_numpy(), self.y_before, self.X_after, self.y_after)

        self.assertEqual(windows.feature_names, ["a", "b", "c"])
        self.assertEqual(list(windows.X_before.columns), ["a", "b", "c"])

    def test_columns_in_another_order_are_aligned(self):
        windows = check_window_pair(self.X_before, self.y_before, self.X_after[["c", "a", "b"]], self.y_after)

        self.assertEqual(list(windows.X_after.columns), ["a", "b", "c"])
        np.testing.assert_allclose(windows.X_after["a"], self.X_after["a"])

    def test_a_window_cut_from_a_stream_keeps_its_rows_and_labels_together(self):
        stream = pd.concat([self.X_before, self.X_after], ignore_index=True)

        windows = check_window_pair(stream.iloc[:100], self.y_before, stream.iloc[100:], self.y_after)

        self.assertEqual(windows.X_after.index.tolist(), list(range(100)))
        before_yes, after_yes = windows.of_class("yes")
        self.assertEqual((len(before_yes), len(after_yes)), (50, 50))

    def test_wrong_shapes_raise_a_dimensionality_error(self):
        cases = {
            "one-dimensional features": (np.zeros(5), self.y_before, self.X_after, self.y_after),
            "different numbers of features": (self.X_before, self.y_before, self.X_after[["a", "b"]], self.y_after),
            "labels of another length": (self.X_before, self.y_before[:10], self.X_after, self.y_after),
            "two-dimensional labels": (self.X_before, np.zeros((100, 2)), self.X_after, self.y_after),
            "an empty window": (self.X_before.iloc[:0], self.y_before[:0], self.X_after, self.y_after),
        }
        for case, arguments in cases.items():
            with self.subTest(case=case), self.assertRaises(DimensionalityError):
                check_window_pair(*arguments)
        with self.assertRaises(DimensionalityError):
            check_window_pair(self.X_before, self.y_before, self.X_after, self.y_after, min_features=4)
        with self.assertRaises(DimensionalityError):
            check_features(np.zeros((3, 2)), feature_names=["only one"])

    def test_wrong_content_raises_a_data_validation_error(self):
        text = self.X_after.assign(c="high")
        missing = self.X_after.copy()
        missing.iloc[0, 0] = np.nan
        renamed = self.X_after.rename(columns={"c": "d"})
        duplicated = pd.DataFrame(np.zeros((100, 3)), columns=["a", "a", "b"])
        cases = {
            "a text feature": (self.X_before, self.y_before, text, self.y_after),
            "a missing value": (self.X_before, self.y_before, missing, self.y_after),
            "other feature names": (self.X_before, self.y_before, renamed, self.y_after),
            "a repeated feature name": (duplicated, self.y_before, duplicated, self.y_after),
            "no labels": (self.X_before, None, self.X_after, self.y_after),
            "a missing label": (self.X_before, self.y_before, self.X_after, [None] + list(self.y_after[1:])),
        }
        for case, arguments in cases.items():
            with self.subTest(case=case), self.assertRaises(DataValidationError):
                check_window_pair(*arguments)

    def test_missing_values_can_be_allowed(self):
        missing = self.X_after.copy()
        missing.iloc[0, 0] = np.nan

        windows = check_window_pair(self.X_before, self.y_before, missing, self.y_after, allow_nan=True)

        self.assertTrue(np.isnan(windows.X_after.iloc[0, 0]))

    def test_validation_errors_are_value_errors_of_stride(self):
        for error in (DimensionalityError, DataValidationError, ConfigurationError):
            self.assertTrue(issubclass(error, ValueError))
            self.assertTrue(issubclass(error, StrideError))

    def test_labels(self):
        labels = check_labels(pd.Series(["b", "a"], index=[7, 9]), 2)

        self.assertEqual(labels.tolist(), ["b", "a"])
        self.assertEqual(check_labels(np.array([[1], [0]]), 2).tolist(), [1, 0])

    def test_classes_are_sorted_also_when_their_types_differ(self):
        self.assertEqual(sorted_classes(np.array([2, 0]), np.array([1, 2])), [0, 1, 2])
        self.assertEqual(sorted_classes(np.array(["b", "a"])), ["a", "b"])
        self.assertEqual(sorted_classes(np.array([1, "a", 0], dtype=object)), [0, 1, "a"])
        self.assertIs(type(sorted_classes(np.array([1, 0]))[0]), int)

    def test_options(self):
        self.assertEqual(check_option("ks", ("ks", "ad"), "test"), "ks")
        with self.assertRaises(ConfigurationError) as ctx:
            check_option("t", ("ks", "ad"), "test")
        self.assertEqual(str(ctx.exception), "test must be one of 'ks', 'ad'; got 't'.")

    def test_ranges(self):
        self.assertEqual(check_in_range(0.05, "alpha", low=0, high=1, low_inclusive=False), 0.05)
        self.assertEqual(check_in_range(3, "n", low=1, integer=True), 3)
        for value, options in [
            (0, {"low": 0, "low_inclusive": False}),
            (1.5, {"high": 1}),
            (1, {"high": 1, "high_inclusive": False}),
            (2.0, {"integer": True}),
            ("0.1", {}),
            (True, {}),
            (float("nan"), {}),
        ]:
            with self.subTest(value=value, **options), self.assertRaises(ConfigurationError):
                check_in_range(value, "value", **options)
        with self.assertRaises(ConfigurationError) as ctx:
            check_in_range(2, "alpha", low=0, high=1, low_inclusive=False)
        self.assertEqual(str(ctx.exception), "alpha must be > 0 and <= 1; got 2.")


class TestResults(unittest.TestCase):
    def tearDown(self):
        plt.close("all")

    def _evidence(self) -> pd.DataFrame:
        return evidence_frame(
            [
                {"class": 0, "feature": "a", "measure": "ks", "value": 0.4, "flagged": True, "p_value": 0.001},
                {"class": 0, "feature": "b", "measure": "ks", "value": 0.1, "flagged": False, "p_value": 0.6},
            ]
        )

    def test_evidence_has_the_required_columns_first(self):
        self.assertEqual(list(self._evidence().columns), [*EVIDENCE_COLUMNS, "p_value"])
        self.assertEqual(list(evidence_frame().columns), list(EVIDENCE_COLUMNS))
        self.assertEqual(self._evidence()["flagged"].dtype, bool)

    def test_an_incomplete_evidence_row_raises(self):
        with self.assertRaises(DataValidationError):
            evidence_frame([{"class": 0, "feature": "a", "value": 1.0}])
        with self.assertRaises(DataValidationError):
            DetectionResult("probe", drift=True, evidence=pd.DataFrame({"feature": ["a"]}))

    def test_detection_result(self):
        result = DetectionResult("probe", drift=np.True_, strength=0.5, threshold=0.2, p_value=0.01, evidence=self._evidence())

        self.assertIs(result.drift, True)
        self.assertEqual(result.flagged()["feature"].tolist(), ["a"])
        self.assertEqual(
            result.summary(), "probe: drift, strength 0.5 (threshold 0.2), p-value 0.01, 1 of 2 measurements flagged"
        )
        self.assertEqual(repr(result), f"DetectionResult({result.summary()})")
        frame = result.to_frame()
        frame["value"] = 0
        self.assertEqual(result.evidence["value"].tolist(), [0.4, 0.1])

    def test_a_result_without_evidence(self):
        result = DetectionResult("probe", drift=False)

        self.assertEqual(result.summary(), "probe: no drift")
        self.assertEqual(len(result.flagged()), 0)
        with self.assertRaises(AttributeError):
            result.drift = True

    def test_explanation(self):
        explanation = Explanation(
            "probe",
            tables={"shift": pd.DataFrame({"feature": ["a"], "shift": [1.0]}), "other": pd.DataFrame({"k": [1]})},
            details={"grid": np.zeros((2, 2))},
            plotters={"shift": _plot_shift},
        )

        self.assertEqual(explanation.to_frame().columns.tolist(), ["feature", "shift"])
        self.assertEqual(explanation.to_frame("other").columns.tolist(), ["k"])
        self.assertIsInstance(explanation.plot(), Figure)
        self.assertEqual(repr(explanation), "Explanation(probe: tables ['shift', 'other'], figures ['shift'])")
        for call in (lambda: explanation.to_frame("nope"), lambda: explanation.plot("nope")):
            with self.assertRaises(ConfigurationError):
                call()

    def test_an_empty_explanation_says_what_is_missing(self):
        empty = Explanation("probe")

        with self.assertRaises(ConfigurationError) as ctx:
            empty.plot()
        self.assertEqual(str(ctx.exception), "This explanation has no figure.")
        with self.assertRaises(ConfigurationError):
            empty.to_frame()


if __name__ == "__main__":
    unittest.main()
