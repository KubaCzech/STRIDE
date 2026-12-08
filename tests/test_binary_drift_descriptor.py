"""Characterisation tests of the model layer (`stride.drift`): detection on a stream of errors.

The streams are generated here from a seeded NumPy generator, so the tests do not depend on how a
classifier of river behaves in a given version. Where a detector of river decides, the assertions
are ranges; where only the code of STRIDE decides, they are exact values.
"""

import copy
import unittest
from unittest.mock import patch

import numpy as np
from river import drift as river_drift
from sklearn.linear_model import SGDClassifier

from stride.drift import (
    BinaryErrorDriftDescriptor,
    generate_error_stream,
    run_drift_detection,
    visualization_and_correction,
)
from stride.drift._types import DriftDescription
from stride.exceptions import OptionalDependencyError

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


def _descriptor_with_history(history: list[int], **kwargs) -> BinaryErrorDriftDescriptor:
    descriptor = BinaryErrorDriftDescriptor(rate_calculation_sample_size=50, **kwargs)
    descriptor.complete_error_history = list(history)
    return descriptor


class TestOnsetEstimation(unittest.TestCase):
    """The lookback methods on a history that steps from no errors to only errors at index 300."""

    def setUp(self):
        self.step = _descriptor_with_history([0] * 300 + [1] * 300)
        self.flat = _descriptor_with_history([0] * 600)

    def test_onset_on_a_step(self):
        self.assertEqual(self.step.find_drift_start_cusum(400), 301)
        self.assertEqual(self.step.find_drift_start_gradient(400), 280)
        self.assertEqual(self.step.find_drift_start_threshold(400), 250)

    def test_onset_with_a_short_lookback(self):
        self.assertEqual(self.step.find_drift_start_cusum(400, lookback_window=60), 355)
        self.assertEqual(self.step.find_drift_start_gradient(400, lookback_window=60), 340)
        self.assertEqual(self.step.find_drift_start_threshold(400, lookback_window=60), 350)

    def test_a_detection_in_the_first_fifty_samples_starts_at_zero(self):
        self.assertEqual(self.step.find_drift_start_cusum(30), 0)
        self.assertEqual(self.step.find_drift_start_gradient(30), 0)
        self.assertEqual(self.step.find_drift_start_threshold(30), 0)

    def test_without_a_change_the_onset_falls_back_to_the_start_of_the_window(self):
        self.assertEqual(self.flat.find_drift_start_cusum(400), 150)
        self.assertEqual(self.flat.find_drift_start_gradient(400), 100)
        self.assertEqual(self.flat.find_drift_start_threshold(400), 150)


class TestEndEstimation(unittest.TestCase):
    """The lookforward methods on errors that last from index 300 to 450."""

    HISTORY = [0] * 300 + [1] * 150 + [0] * 150

    def test_peak_and_recovery(self):
        descriptor = _descriptor_with_history(self.HISTORY)

        self.assertEqual(descriptor.find_drift_end_peak(300), 400)
        self.assertEqual(descriptor.find_drift_end_recovery(300), 451)

    def test_no_look_ahead_at_the_end_of_the_history(self):
        descriptor = _descriptor_with_history(self.HISTORY)

        self.assertEqual(descriptor.find_drift_end_peak(600), 600)
        self.assertEqual(descriptor.find_drift_end_recovery(600), 600)
        self.assertEqual(descriptor.find_drift_end_peak(580), 580)
        self.assertEqual(descriptor.find_drift_end_recovery(590), 590)

    def test_post_processing_moves_the_end_and_recomputes_the_duration(self):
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
                descriptor = _descriptor_with_history(self.HISTORY, lookforward_method=method)

                result = descriptor.post_process_drift_ends([copy.deepcopy(description)])[0]

                self.assertEqual(result.drift_end_index, end)
                self.assertEqual(result.drift_duration, duration)
                self.assertAlmostEqual(result.error_rate_at_peak, peak_rate)


class TestDescriptorState(unittest.TestCase):
    def test_a_new_descriptor_has_seen_nothing(self):
        descriptor = BinaryErrorDriftDescriptor()

        self.assertFalse(descriptor.drift_detected)
        self.assertIsNone(descriptor.describe_drift())
        self.assertEqual(descriptor.current_index, 0)
        self.assertEqual(descriptor.complete_error_history, [])

    def test_every_descriptor_gets_its_own_default_detector(self):
        first = BinaryErrorDriftDescriptor()
        second = BinaryErrorDriftDescriptor()

        self.assertIsInstance(first.ddm, river_drift.binary.DDM)
        self.assertIsNot(first.ddm, second.ddm)

    def test_update_records_the_stream(self):
        descriptor = BinaryErrorDriftDescriptor(rate_calculation_sample_size=10)

        for error in [0, 1, 0, 0]:
            descriptor.update(error)

        self.assertEqual(descriptor.complete_error_history, [0, 1, 0, 0])
        self.assertEqual(descriptor.current_index, 4)
        self.assertFalse(descriptor.drift_detected)

    def test_the_drift_flag_is_raised_for_one_step_and_the_description_is_kept(self):
        descriptor = BinaryErrorDriftDescriptor(rate_calculation_sample_size=100)
        flagged = []
        for index, error in enumerate(_bernoulli_stream([0.05, 0.5])):
            descriptor.update(error)
            if descriptor.drift_detected:
                flagged.append(index)

        self.assertEqual(len(flagged), 1)
        self.assertFalse(descriptor.drift_detected)
        description = descriptor.describe_drift()
        self.assertIsInstance(description, DriftDescription)
        self.assertEqual(description.detected_at, flagged[0])
        self.assertEqual(description.drift_end_index, flagged[0])
        self.assertEqual(description.drift_duration, flagged[0] - description.drift_start_index)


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
        for kwargs in [{"lookback_method": "nope"}, {"lookforward_method": "nope"}]:
            with self.subTest(**kwargs), self.assertRaises(Exception):
                run_drift_detection(self.stable, "DDM", 3, 100, **kwargs)
        with self.assertRaises(Exception):
            run_drift_detection(self.stable, "NOPE", 3, 100)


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


class TestVisualizationAndCorrection(unittest.TestCase):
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
        corrected = visualization_and_correction([self.drift], self.error_rate, 50, visualize=False)

        self.assertEqual(len(corrected), 1)
        self.assertEqual(corrected[0]["start"], 350)
        self.assertEqual(corrected[0]["end"], 399)
        self.assertEqual(corrected[0]["duration"], 49)
        self.assertAlmostEqual(corrected[0]["end_error_rate"], 0.6)
        self.assertAlmostEqual(
            corrected[0]["error_rate_increase"], corrected[0]["end_error_rate"] - corrected[0]["start_error_rate"]
        )

    def test_the_end_is_kept_when_the_maximum_is_not_wanted(self):
        corrected = visualization_and_correction([self.drift], self.error_rate, 50, visualize=False, take_max_for_end=False)

        self.assertEqual(corrected[0]["end"], 450)
        self.assertEqual(corrected[0]["duration"], 100)
        self.assertAlmostEqual(corrected[0]["end_error_rate"], 0.5)

    def test_the_given_descriptions_are_updated_in_place(self):
        visualization_and_correction([self.drift], self.error_rate, 50, visualize=False)

        self.assertEqual(self.drift.drift_end_index, 399)
        self.assertEqual(self.drift.drift_duration, 49)

    @unittest.skipUnless(HAS_PLOTLY, "plotly not installed")
    def test_the_figure_is_shown_not_returned(self):
        with patch.object(go.Figure, "show") as show:
            corrected = visualization_and_correction([self.drift], self.error_rate, 50, visualize=True)

        show.assert_called_once()
        self.assertEqual(len(corrected), 1)

    def test_plotly_is_needed_only_for_the_figure(self):
        with patch("stride.drift.binary_descriptor.go", None):
            self.assertEqual(len(visualization_and_correction([self.drift], self.error_rate, 50, visualize=False)), 1)
            with self.assertRaises(OptionalDependencyError):
                visualization_and_correction([self.drift], self.error_rate, 50, visualize=True)


if __name__ == "__main__":
    unittest.main()
