"""Drift detection on the errors of a model: the error stream, the detectors by name and one call for both."""

from collections.abc import Iterable, Mapping
from typing import Any

import numpy as np
from river import drift as river_drift

from stride.results import DriftDescription
from stride.validation import check_option

from .descriptor import ErrorRateDriftDescriptor

__all__ = ["DETECTOR_TYPES", "create_detector", "generate_error_stream", "run_drift_detection"]

DETECTOR_TYPES: tuple[str, ...] = ("DDM", "EDDM", "FHDDM", "HDDM_A", "HDDM_W", "ADWIN")
"""Names of the river detectors that `create_detector` builds."""


def _river_binary_detector(*names: str) -> type:
    """Return the first of the given classes that `river.drift.binary` has.

    river renamed `HDDM_A` and `HDDM_W` to `HDDMA` and `HDDMW`; both spellings are accepted.
    """
    for name in names:
        detector_class = getattr(river_drift.binary, name, None)
        if detector_class is not None:
            return detector_class
    raise AttributeError(f"river.drift.binary has none of {names}")


def create_detector(
    detector_type: str = "DDM", confidence_level: float | None = None, adwin_params: Mapping[str, Any] | None = None
) -> Any:
    """Build a drift detector of river by its name.

    Args:
        detector_type: One of `DETECTOR_TYPES`.
        confidence_level: Confidence level of `"FHDDM"`; by default the one of river.
        adwin_params: Parameters of `"ADWIN"`, for example `{"delta": 0.002}`.

    Returns:
        A new detector.

    Raises:
        ConfigurationError: If `detector_type` is not one of `DETECTOR_TYPES`.
    """
    check_option(detector_type, DETECTOR_TYPES, "detector_type")
    if detector_type == "DDM":
        return river_drift.binary.DDM()
    if detector_type == "EDDM":
        return river_drift.binary.EDDM()
    if detector_type == "FHDDM":
        return river_drift.binary.FHDDM(**({} if confidence_level is None else {"confidence_level": confidence_level}))
    if detector_type == "HDDM_A":
        return _river_binary_detector("HDDM_A", "HDDMA")()
    if detector_type == "HDDM_W":
        return _river_binary_detector("HDDM_W", "HDDMW")()
    return river_drift.ADWIN(**dict(adwin_params or {}))


def run_drift_detection(
    error_stream: Iterable[int | float],
    detector_type: str = "DDM",
    warning_grace_period: int = 3,
    rate_calculation_sample_size: int = 100,
    lookback_method: str = "gradient",
    lookforward_method: str = "peak",
    confidence_level: float | None = None,
    adwin_params: Mapping[str, Any] | None = None,
    degradation_only: bool = True,
    burn_in: int = 0,
) -> list[DriftDescription]:
    """Detect and describe the drifts in the errors of a model.

    A shortcut for an `ErrorRateDriftDescriptor` around a detector built by `create_detector`,
    fed with the whole stream.

    Args:
        error_stream: The errors in the order of arrival (0 correct, 1 wrong).
        detector_type: One of `DETECTOR_TYPES`.
        warning_grace_period: Elements without a warning after which a warning phase ends.
        rate_calculation_sample_size: Number of errors an error rate is calculated from.
        lookback_method: How the onset is estimated (see `estimate_drift_start`).
        lookforward_method: How the end is estimated (see `estimate_drift_end`).
        confidence_level: Confidence level of `"FHDDM"`.
        adwin_params: Parameters of `"ADWIN"`.
        degradation_only: Whether only a rising error counts as drift.
        burn_in: Number of first errors that are recorded but not given to the detector.

    Returns:
        One description per detected drift, with its end estimated.

    Raises:
        ConfigurationError: If the detector or a method is unknown, or a number is out of range.
    """
    descriptor = ErrorRateDriftDescriptor(
        detector=create_detector(detector_type, confidence_level, adwin_params),
        warning_grace_period=warning_grace_period,
        rate_calculation_sample_size=rate_calculation_sample_size,
        lookback_method=lookback_method,
        lookforward_method=lookforward_method,
        degradation_only=degradation_only,
        burn_in=burn_in,
    )
    descriptor.process(error_stream)
    return descriptor.describe_all()


def generate_error_stream(X: Any, y: Any, model: Any) -> tuple[list[int], list[Any]]:
    """Run a model over a stream once, testing on every sample before training on it.

    The model predicts each sample, the prediction is compared with the label, and only then does
    the model learn the sample. The first sample is used to initialize the model and counts as an
    error.

    Args:
        X: Features of the stream, of shape `(n_samples, n_features)`.
        y: Labels of the stream.
        model: Classifier with `partial_fit` and `predict`. It is trained in place.

    Returns:
        Tuple of the errors, one per sample (0 correct, 1 wrong), and the predictions, one per
        sample from the second on.
    """
    X_np, y_np = np.asarray(X), np.asarray(y)
    classes = np.unique(y_np)

    model.partial_fit(X_np[0].reshape(1, -1), [y_np[0]], classes=classes)
    errors = [1]
    predictions = []
    for i in range(1, len(X_np)):
        x_i = X_np[i].reshape(1, -1)
        prediction = model.predict(x_i)[0]
        predictions.append(prediction)
        errors.append(int(prediction != y_np[i]))
        model.partial_fit(x_i, [y_np[i]])
    return errors, predictions
