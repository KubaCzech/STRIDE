"""Characterisation tests of the model layer (`stride.drift`): detection on a stream of errors.

The streams are generated here from a seeded NumPy generator, so the tests do not depend on how a
classifier of river behaves in a given version. Where a detector of river decides, the assertions
are ranges; where only the code of STRIDE decides, they are exact values.
"""

import copy
import dataclasses
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd
from river import drift as river_drift
from sklearn.base import clone
from sklearn.linear_model import SGDClassifier

from stride.base import Layer
from stride.drift import (
    DETECTOR_TYPES,
    DRIFT_SUMMARY_COLUMNS,
    LOOKBACK_METHODS,
    LOOKFORWARD_METHODS,
    DriftDescription,
    DualADWIN,
    ErrorRateDriftDescriptor,
    create_detector,
    estimate_drift_end,
    estimate_drift_start,
    generate_error_stream,
    plot_drift_detection,
    run_drift_detection,
    summarize_drifts,
)
from stride.exceptions import ConfigurationError, OptionalDependencyError

try:
    import plotly.graph_objects as go

    HAS_PLOTLY = True
except ImportError:
    HAS_PLOTLY = False

CHANGE_POINT = 600
DETECTORS = ["DDM", "EDDM", "HDDM_A", "HDDM_W", "ADWIN"]


def _bernoulli_stream(rates: list[float], length: int = CHANGE_POINT, seed: int = 0) -> list[int]:
    """Errors with a constant rate per segment, e.g. `[0.05, 0.5]` is a sudden degradation."""
    rng = np.random.default_rng(seed)
    return np.concatenate([rng.random(length) < rate for rate in rates]).astype(int).tolist()


class _ScriptedDetector:
    """Detector that warns and reports drift at given positions of the stream."""

    def __init__(self, warnings=(), drifts=()):
        self.warnings, self.drifts = set(warnings), set(drifts)
        self.position = -1

    def clone(self):
        return _ScriptedDetector(self.warnings, self.drifts)

    def update(self, x):
        self.position += 1

    @property
    def warning_detected(self):
        return self.position in self.warnings

    @property
    def drift_detected(self):
        return self.position in self.drifts


class TestOnsetEstimation(unittest.TestCase):
    """The lookback methods on errors that step from none to only errors at index 300."""

    STEP = [0] * 300 + [1] * 300
    FLAT = [0] * 600

    def _onsets(self, errors, detection_idx, **kwargs):
        return [
            estimate_drift_start(errors, detection_idx, method, window_size=50, **kwargs)
            for method in ("cusum", "gradient", "threshold")
        ]

    def test_onset_on_a_step(self):
        self.assertEqual(self._onsets(self.STEP, 400), [301, 280, 250])

    def test_onset_with_a_short_lookback(self):
        self.assertEqual(self._onsets(self.STEP, 400, lookback_window=60), [355, 340, 350])

    def test_a_detection_in_the_first_fifty_samples_starts_at_zero(self):
        self.assertEqual(self._onsets(self.STEP, 30), [0, 0, 0])

    def test_the_onset_stays_inside_the_lookback_window(self):
        # An early detection has too little history for an estimate; the window still bounds the answer.
        self.assertEqual(self._onsets(self.STEP, 40, lookback_window=10), [30, 30, 30])

    def test_without_a_change_the_onset_falls_back_to_the_start_of_the_window(self):
        self.assertEqual(self._onsets(self.FLAT, 400), [150, 100, 150])

    def test_without_a_method_the_onset_is_the_start_of_the_window(self):
        self.assertEqual(estimate_drift_start(self.STEP, 400, "none"), 100)
        self.assertEqual(estimate_drift_start(self.STEP, 400, "none", lookback_window=1000), 0)

    def test_an_unknown_method_raises(self):
        with self.assertRaises(ConfigurationError):
            estimate_drift_start(self.STEP, 400, "nope")
        self.assertEqual(LOOKBACK_METHODS, ("cusum", "threshold", "gradient", "none"))


class TestEndEstimation(unittest.TestCase):
    """The lookforward methods on errors that last from index 300 to 450."""

    ERRORS = [0] * 300 + [1] * 150 + [0] * 150

    def test_peak_and_recovery(self):
        self.assertEqual(estimate_drift_end(self.ERRORS, 300, "peak", window_size=50), 400)
        self.assertEqual(estimate_drift_end(self.ERRORS, 300, "recovery"), 451)
        self.assertEqual(estimate_drift_end(self.ERRORS, 300, "none"), 300)

    def test_no_look_ahead_at_the_end_of_the_errors(self):
        self.assertEqual(estimate_drift_end(self.ERRORS, 600, "peak", window_size=50), 600)
        self.assertEqual(estimate_drift_end(self.ERRORS, 600, "recovery"), 600)
        self.assertEqual(estimate_drift_end(self.ERRORS, 580, "peak", window_size=50), 580)
        self.assertEqual(estimate_drift_end(self.ERRORS, 590, "recovery"), 590)

    def test_an_unknown_method_raises(self):
        with self.assertRaises(ConfigurationError):
            estimate_drift_end(self.ERRORS, 300, "nope")
        self.assertEqual(LOOKFORWARD_METHODS, ("peak", "recovery", "none"))

    def test_the_descriptor_moves_the_end_and_recomputes_the_duration(self):
        description = DriftDescription(
            error_rate_at_warning=0.1,
            error_rate_at_detection=0.5,
            drift_duration=100,
            drift_start_index=300,
            drift_end_index=400,
            error_rate_at_peak=0.5,
            detected_at=400,
        )
        expected = {"peak": (400, 100, 1.0), "recovery": (451, 151, 0.48), "none": (400, 100, 0.5)}

        for method, (end, duration, peak_rate) in expected.items():
            with self.subTest(method=method):
                descriptor = ErrorRateDriftDescriptor(rate_calculation_sample_size=50, lookforward_method=method)
                descriptor.errors_ = list(self.ERRORS)
                descriptor.drifts_ = [copy.deepcopy(description)]

                result = descriptor.describe_all()[0]

                self.assertEqual(result.drift_end_index, end)
                self.assertEqual(result.drift_duration, duration)
                self.assertAlmostEqual(result.error_rate_at_peak, peak_rate)
                # The description kept by the descriptor is the one of the detection.
                self.assertEqual(dataclasses.asdict(descriptor.drifts_[0]), dataclasses.asdict(description))
                self.assertIsNot(result, descriptor.drifts_[0])


class TestContract(unittest.TestCase):
    def test_the_descriptor_belongs_to_the_model_layer(self):
        self.assertEqual(ErrorRateDriftDescriptor.layers(), (Layer.MODEL,))
        self.assertEqual(ErrorRateDriftDescriptor.name, "error_rate_drift_descriptor")
        self.assertEqual(ErrorRateDriftDescriptor.display_name, "Error Rate Drift Descriptor")

    def test_default_parameters(self):
        self.assertEqual(
            ErrorRateDriftDescriptor.default_params(),
            {
                "detector": None,
                "warning_grace_period": 3,
                "rate_calculation_sample_size": 100,
                "lookback_method": "cusum",
                "lookforward_method": "peak",
                "degradation_only": True,
                "burn_in": 0,
            },
        )

    def test_wrong_parameters_raise(self):
        cases = (
            {"lookback_method": "nope"},
            {"lookforward_method": "nope"},
            {"warning_grace_period": -1},
            {"rate_calculation_sample_size": 0},
            {"burn_in": -5},
        )
        for params in cases:
            with self.subTest(params=params), self.assertRaises(ConfigurationError):
                ErrorRateDriftDescriptor(**params)
        with self.assertRaises(ConfigurationError):
            ErrorRateDriftDescriptor().set_params(lookback_method="nope")

    def test_the_given_detector_is_copied_and_left_untouched(self):
        for detector in (river_drift.ADWIN(delta=0.05), DualADWIN(delta_drift=0.01)):
            with self.subTest(detector=type(detector).__name__):
                descriptor = ErrorRateDriftDescriptor(detector=detector)
                descriptor.process(_bernoulli_stream([0.05, 0.5]))

                self.assertIsNot(descriptor.detector_, detector)
                self.assertIsInstance(descriptor.detector_, type(detector))
                self.assertGreater(descriptor.detector_.width, 0)
                self.assertEqual(detector.width, 0)
        self.assertEqual(ErrorRateDriftDescriptor(detector=river_drift.ADWIN(delta=0.05)).detector_.delta, 0.05)

    def test_the_descriptor_can_be_cloned(self):
        descriptor = ErrorRateDriftDescriptor(detector=DualADWIN(), lookback_method="gradient", burn_in=10)
        copy_ = clone(descriptor)

        self.assertEqual(copy_.lookback_method, "gradient")
        self.assertEqual(copy_.burn_in, 10)
        self.assertEqual(copy_.n_seen_, 0)

    def test_process_resets_and_returns_the_positions_of_the_detections(self):
        stream = _bernoulli_stream([0.05, 0.5])
        descriptor = ErrorRateDriftDescriptor()

        first = descriptor.process(stream)
        second = descriptor.process(stream)

        self.assertEqual(first, second)
        self.assertEqual(first, [drift.detected_at for drift in descriptor.drifts_])
        self.assertEqual(descriptor.n_seen_, len(stream))

    def test_setting_a_parameter_resets_the_descriptor(self):
        descriptor = ErrorRateDriftDescriptor()
        descriptor.process(_bernoulli_stream([0.05, 0.5]))

        descriptor.set_params(rate_calculation_sample_size=50)

        self.assertEqual(descriptor.n_seen_, 0)
        self.assertEqual(descriptor.errors_, [])
        self.assertEqual(descriptor.drifts_, [])
        self.assertIsNone(descriptor.describe())


class TestDescriptorState(unittest.TestCase):
    def test_a_new_descriptor_has_seen_nothing(self):
        descriptor = ErrorRateDriftDescriptor()

        self.assertFalse(descriptor.drift_detected)
        self.assertFalse(descriptor.warning_detected)
        self.assertIsNone(descriptor.describe())
        self.assertEqual(descriptor.describe_all(), [])
        self.assertEqual(descriptor.n_seen_, 0)
        self.assertEqual(descriptor.errors_, [])

    def test_every_descriptor_gets_its_own_default_detector(self):
        first = ErrorRateDriftDescriptor()
        second = ErrorRateDriftDescriptor()

        self.assertIsInstance(first.detector_, river_drift.binary.DDM)
        self.assertIsNot(first.detector_, second.detector_)

    def test_update_records_the_stream(self):
        descriptor = ErrorRateDriftDescriptor(rate_calculation_sample_size=10)

        for error in [0, 1, 0, 0]:
            descriptor.update(error)

        self.assertEqual(descriptor.errors_, [0, 1, 0, 0])
        self.assertEqual(descriptor.n_seen_, 4)
        self.assertFalse(descriptor.drift_detected)

    def test_the_drift_flag_is_raised_for_one_step_and_the_description_is_kept(self):
        descriptor = ErrorRateDriftDescriptor(rate_calculation_sample_size=100)
        flagged = []
        for index, error in enumerate(_bernoulli_stream([0.05, 0.5])):
            descriptor.update(error)
            if descriptor.drift_detected:
                flagged.append(index)

        self.assertEqual(len(flagged), 1)
        self.assertFalse(descriptor.drift_detected)
        description = descriptor.describe()
        self.assertIsInstance(description, DriftDescription)
        self.assertEqual(description.detected_at, flagged[0])
        self.assertEqual(description.drift_end_index, flagged[0])
        self.assertEqual(description.drift_duration, flagged[0] - description.drift_start_index)
        self.assertEqual(description.error_rate_at_peak, description.error_rate_at_detection)

    def test_the_end_is_estimated_once_the_following_errors_are_known(self):
        descriptor = ErrorRateDriftDescriptor()
        descriptor.process(_bernoulli_stream([0.05, 0.5]))

        at_detection = descriptor.describe()
        resolved = descriptor.describe_all()[-1]

        self.assertEqual(resolved.detected_at, at_detection.detected_at)
        self.assertEqual(resolved.drift_start_index, at_detection.drift_start_index)
        self.assertGreater(resolved.drift_end_index, at_detection.drift_end_index)
        self.assertEqual(resolved.drift_duration, resolved.drift_end_index - resolved.drift_start_index)

    def test_a_warning_phase_lasts_for_the_grace_period_after_the_last_warning(self):
        cases = {
            "one warning": (_ScriptedDetector(warnings={5}), [5, 6, 7]),
            "a second warning restarts the period": (_ScriptedDetector(warnings={5, 7}), [5, 6, 7, 8, 9]),
            "a drift ends the phase": (_ScriptedDetector(warnings={5}, drifts={6}), [5]),
        }
        for name, (detector, expected) in cases.items():
            with self.subTest(name):
                descriptor = ErrorRateDriftDescriptor(detector=detector, warning_grace_period=3)
                in_warning = []
                for position in range(15):
                    descriptor.update(0)
                    if descriptor.warning_detected:
                        in_warning.append(position)

                self.assertEqual(in_warning, expected)

    def test_a_drift_and_a_warning_are_not_reported_together(self):
        descriptor = ErrorRateDriftDescriptor(detector=_ScriptedDetector(warnings={5, 6}, drifts={6}))
        detections = descriptor.process([0] * 10)

        self.assertEqual(detections, [6])
        self.assertEqual(descriptor.describe().detected_at, 6)

    def test_the_burn_in_is_recorded_but_not_given_to_the_detector(self):
        stream = _bernoulli_stream([0.05, 0.5])
        descriptor = ErrorRateDriftDescriptor(burn_in=CHANGE_POINT + 100)

        self.assertEqual(descriptor.process(stream), [])
        self.assertEqual(descriptor.errors_, stream)
        self.assertEqual(descriptor.n_seen_, len(stream))


class TestRunDriftDetection(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.degrading = _bernoulli_stream([0.05, 0.5])
        cls.improving = _bernoulli_stream([0.5, 0.05])
        cls.stable = _bernoulli_stream([0.05, 0.05])

    def test_every_detector_finds_the_degradation_soon_after_it_starts(self):
        for detector in DETECTORS:
            with self.subTest(detector=detector):
                drifts = run_drift_detection(self.degrading, detector, 3, 100)

                self.assertGreaterEqual(len(drifts), 1)
                first = drifts[0]
                self.assertGreater(first.detected_at, CHANGE_POINT)
                self.assertLess(first.detected_at, CHANGE_POINT + 100)
                self.assertLessEqual(first.drift_start_index, first.detected_at)
                self.assertGreaterEqual(first.drift_start_index, CHANGE_POINT - 100)
                self.assertGreaterEqual(first.drift_end_index, first.detected_at)
                self.assertEqual(first.drift_duration, first.drift_end_index - first.drift_start_index)

    def test_the_error_rate_rises_from_the_onset_to_the_peak(self):
        for detector in ["DDM", "HDDM_W", "ADWIN"]:
            with self.subTest(detector=detector):
                first = run_drift_detection(self.degrading, detector, 3, 100, lookback_method="cusum")[0]

                self.assertLess(first.error_rate_at_warning, 0.35)
                self.assertGreater(first.error_rate_at_peak, 0.4)
                self.assertGreater(first.error_rate_at_peak, first.error_rate_at_detection)

    def test_lookback_methods_order_the_onset(self):
        onsets = {
            method: run_drift_detection(self.degrading, "DDM", 3, 100, lookback_method=method)[0].drift_start_index
            for method in ["cusum", "threshold", "gradient", "none"]
        }

        # CUSUM places the onset closest to the change; "none" returns the start of the lookback window.
        self.assertGreater(onsets["cusum"], CHANGE_POINT)
        self.assertLess(onsets["cusum"], CHANGE_POINT + 20)
        self.assertLess(onsets["none"], onsets["gradient"])
        self.assertLess(onsets["gradient"], onsets["threshold"])
        self.assertLess(onsets["threshold"], onsets["cusum"])

    def test_lookforward_methods_order_the_end(self):
        ends = {
            method: run_drift_detection(self.degrading, "DDM", 3, 100, lookforward_method=method)[0]
            for method in ["peak", "recovery", "none"]
        }

        self.assertEqual(ends["none"].drift_end_index, ends["none"].detected_at)
        self.assertGreater(ends["recovery"].drift_end_index, ends["none"].drift_end_index)
        self.assertGreater(ends["peak"].drift_end_index, ends["recovery"].drift_end_index)

    def test_a_stable_stream_raises_no_alarm(self):
        for detector in ["DDM", "HDDM_A", "HDDM_W", "ADWIN"]:
            with self.subTest(detector=detector):
                self.assertEqual(run_drift_detection(self.stable, detector, 3, 100), [])

    def test_an_improvement_is_reported_only_when_asked_for(self):
        self.assertEqual(run_drift_detection(self.improving, "ADWIN", 3, 100), [])

        both_directions = run_drift_detection(self.improving, "ADWIN", 3, 100, degradation_only=False)

        self.assertEqual(len(both_directions), 1)
        self.assertGreater(both_directions[0].detected_at, CHANGE_POINT)

    def test_fhddm_takes_a_confidence_level(self):
        drifts = run_drift_detection(self.degrading, "FHDDM", 3, 100, confidence_level=0.000001)

        self.assertIsInstance(drifts, list)

    def test_adwin_takes_its_parameters(self):
        sensitive = run_drift_detection(self.degrading, "ADWIN", 3, 100, adwin_params={"delta": 0.5})
        default = run_drift_detection(self.degrading, "ADWIN", 3, 100)

        self.assertLessEqual(sensitive[0].detected_at, default[0].detected_at)

    def test_samples_of_the_burn_in_are_not_given_to_the_detector(self):
        self.assertEqual(run_drift_detection(self.degrading, "DDM", 3, 100, burn_in=CHANGE_POINT + 100), [])

    def test_unknown_options_raise(self):
        for kwargs in [{"lookback_method": "nope"}, {"lookforward_method": "nope"}, {"detector_type": "NOPE"}]:
            with self.subTest(**kwargs), self.assertRaises(ConfigurationError):
                run_drift_detection(self.stable, **kwargs)

    def test_the_shortcut_equals_a_descriptor_around_the_named_detector(self):
        descriptor = ErrorRateDriftDescriptor(detector=create_detector("ADWIN", adwin_params={"delta": 0.01}))
        descriptor.process(self.degrading)

        drifts = run_drift_detection(self.degrading, "ADWIN", lookback_method="cusum", adwin_params={"delta": 0.01})

        self.assertEqual([dataclasses.asdict(d) for d in drifts], [dataclasses.asdict(d) for d in descriptor.describe_all()])

    def test_every_named_detector_can_be_built(self):
        self.assertEqual(DETECTOR_TYPES, ("DDM", "EDDM", "FHDDM", "HDDM_A", "HDDM_W", "ADWIN"))
        for name in DETECTOR_TYPES:
            with self.subTest(detector=name):
                detector = create_detector(name)
                detector.update(1)
                self.assertTrue(hasattr(detector, "drift_detected"))
        self.assertEqual(create_detector("FHDDM", confidence_level=0.001).confidence_level, 0.001)


class TestErrorStream(unittest.TestCase):
    def test_test_then_train_on_a_stream_whose_labels_flip(self):
        rng = np.random.default_rng(0)
        X = rng.normal(size=(400, 2))
        y = (X[:, 0] > 0).astype(int)
        y[200:] = 1 - y[200:]

        errors, predictions = generate_error_stream(X, y, SGDClassifier(random_state=0))

        self.assertEqual(len(errors), 400)
        self.assertEqual(len(predictions), 399)
        self.assertEqual(errors[0], 1)
        self.assertEqual(set(errors), {0, 1})
        self.assertLess(np.mean(errors[50:200]), 0.25)
        self.assertGreater(np.mean(errors[200:230]), np.mean(errors[50:200]))

    def test_frames_are_accepted(self):
        rng = np.random.default_rng(0)
        X = pd.DataFrame(rng.normal(size=(60, 2)), columns=["a", "b"])
        y = pd.Series((X["a"] > 0).astype(int))

        from_frames = generate_error_stream(X, y, SGDClassifier(random_state=0))
        from_arrays = generate_error_stream(X.to_numpy(), y.to_numpy(), SGDClassifier(random_state=0))

        self.assertEqual(from_frames[0], from_arrays[0])


class TestDriftSummary(unittest.TestCase):
    def setUp(self):
        # An error rate that climbs from 0.05 to 0.6 and settles at 0.5; index 0 is sample 50 of the stream.
        self.error_rate = np.concatenate([np.full(250, 0.05), np.linspace(0.05, 0.6, 100), np.full(250, 0.5)])
        self.drift = DriftDescription(
            error_rate_at_warning=0.1,
            error_rate_at_detection=0.5,
            drift_duration=100,
            drift_start_index=300,
            drift_end_index=400,
            error_rate_at_peak=0.5,
            detected_at=400,
        )

    def test_the_end_moves_to_the_highest_error_rate(self):
        summary = summarize_drifts([self.drift], self.error_rate, 50)

        self.assertEqual(tuple(summary.columns), DRIFT_SUMMARY_COLUMNS)
        self.assertEqual(len(summary), 1)
        row = summary.iloc[0]
        self.assertEqual((row["start"], row["end"], row["duration"], row["detected_at"]), (350, 399, 49, 400))
        self.assertAlmostEqual(row["end_error_rate"], 0.6)
        self.assertAlmostEqual(row["error_rate_increase"], row["end_error_rate"] - row["start_error_rate"])

    def test_the_end_is_kept_when_the_maximum_is_not_wanted(self):
        row = summarize_drifts([self.drift], self.error_rate, 50, take_max_for_end=False).iloc[0]

        self.assertEqual((row["end"], row["duration"]), (450, 100))
        self.assertAlmostEqual(row["end_error_rate"], 0.5)

    def test_the_given_descriptions_are_not_changed(self):
        before = dataclasses.asdict(self.drift)

        first = summarize_drifts([self.drift], self.error_rate, 50)
        second = summarize_drifts([self.drift], self.error_rate, 50)

        self.assertEqual(dataclasses.asdict(self.drift), before)
        pd.testing.assert_frame_equal(first, second)

    def test_a_description_without_a_start_uses_its_duration(self):
        drift = dataclasses.replace(self.drift, drift_start_index=None, drift_end_index=None)

        row = summarize_drifts([drift], self.error_rate, 50, take_max_for_end=False).iloc[0]

        self.assertEqual((row["start"], row["end"]), (350, 450))

    def test_no_drift_gives_an_empty_table(self):
        summary = summarize_drifts([], self.error_rate, 50)

        self.assertEqual(tuple(summary.columns), DRIFT_SUMMARY_COLUMNS)
        self.assertTrue(summary.empty)

    @unittest.skipUnless(HAS_PLOTLY, "plotly not installed")
    def test_the_figure_is_returned_not_shown(self):
        with patch.object(go.Figure, "show") as show:
            fig = plot_drift_detection([self.drift], self.error_rate, 50)

        show.assert_not_called()
        self.assertIsInstance(fig, go.Figure)
        self.assertEqual([trace.name for trace in fig.data], ["Error Rate", "Drift"])
        self.assertEqual(list(fig.data[0].x[:2]), [50, 51])
        self.assertEqual(list(fig.data[1].x), [350, 399])
        self.assertEqual(fig.layout.title.text, "Drift Detection")

    @unittest.skipUnless(HAS_PLOTLY, "plotly not installed")
    def test_the_figure_can_show_a_part_of_the_stream(self):
        second = dataclasses.replace(self.drift, drift_start_index=20, drift_end_index=60, detected_at=60)

        whole = plot_drift_detection([self.drift, second], self.error_rate, 50)
        part = plot_drift_detection([self.drift, second], self.error_rate, 50, start_index=300, end_index=500)

        self.assertEqual([trace.name for trace in whole.data], ["Error Rate", "Drift 1", "Drift 2"])
        self.assertEqual([trace.name for trace in part.data], ["Error Rate", "Drift 1"])
        self.assertEqual((part.data[0].x[0], part.data[0].x[-1]), (300, 499))

    def test_plotly_is_needed_only_for_the_figure(self):
        with patch.dict("sys.modules", {"plotly": None, "plotly.graph_objects": None}):
            self.assertEqual(len(summarize_drifts([self.drift], self.error_rate, 50)), 1)
            with self.assertRaises(OptionalDependencyError):
                plot_drift_detection([self.drift], self.error_rate, 50)


if __name__ == "__main__":
    unittest.main()
