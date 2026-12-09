"""Model layer: drift detectors on the errors of a model and the description of the drifts they find."""

from river.drift import ADWIN

from stride.results import DriftDescription

from ._changepoints import LOOKBACK_METHODS, LOOKFORWARD_METHODS, estimate_drift_end, estimate_drift_start
from .adwin import DualADWIN
from .descriptor import ErrorRateDriftDescriptor
from .detection import DETECTOR_TYPES, create_detector, generate_error_stream, run_drift_detection
from .visualization import DRIFT_SUMMARY_COLUMNS, plot_drift_detection, summarize_drifts

__all__ = [
    "ADWIN",
    "DETECTOR_TYPES",
    "DRIFT_SUMMARY_COLUMNS",
    "LOOKBACK_METHODS",
    "LOOKFORWARD_METHODS",
    "DriftDescription",
    "DualADWIN",
    "ErrorRateDriftDescriptor",
    "create_detector",
    "estimate_drift_end",
    "estimate_drift_start",
    "generate_error_stream",
    "plot_drift_detection",
    "run_drift_detection",
    "summarize_drifts",
]
