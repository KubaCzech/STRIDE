"""Description of the drifts that a detector finds in the errors of a model."""

import copy
import dataclasses
from typing import Any

import numpy as np
from river import drift as river_drift
from sklearn.base import BaseEstimator, clone

from stride.base import ModelLayerMixin, StreamAnalyzer
from stride.results import DriftDescription
from stride.validation import check_in_range, check_option

from ._changepoints import LOOKBACK_METHODS, LOOKFORWARD_METHODS, estimate_drift_end, estimate_drift_start

__all__ = ["ErrorRateDriftDescriptor"]


class ErrorRateDriftDescriptor(ModelLayerMixin, StreamAnalyzer):
    r"""Describe the drifts that a detector finds in the errors of a model.

    The descriptor feeds the errors of a model ($e_t \in \{0, 1\}$, 1 for a wrong prediction) to a
    drift detector and keeps them. A detector reports a drift some time after the error rate began
    to change, so at every detection the descriptor looks back in the errors for the onset, and
    later, once the following errors are known, forward for the peak or the recovery. Every drift
    becomes a `DriftDescription` with its start, detection and end, and the error rates there.

    Args:
        detector: Detector of river (`DDM`, `EDDM`, `ADWIN`, ...) or `DualADWIN`, with `update` and
            `drift_detected`. The descriptor works on a fresh copy, made again at every `reset`,
            and leaves the given object untouched. By default a `river.drift.binary.DDM`.
        warning_grace_period: Number of elements without a warning of the detector after which a
            warning phase ends.
        rate_calculation_sample_size: Number of errors an error rate is calculated from.
        lookback_method: How the onset is estimated: `"cusum"`, `"threshold"`, `"gradient"` or
            `"none"` (see `estimate_drift_start`).
        lookforward_method: How the end is estimated: `"peak"`, `"recovery"` or `"none"` (see
            `estimate_drift_end`).
        degradation_only: Whether a detection or a warning counts only when the error estimate of
            the detector rose. Detectors without an estimate (`estimation`) are not filtered.
        burn_in: Number of first elements that are recorded but not given to the detector, for
            example the errors of a model that is still learning.

    Attributes:
        detector_: The copy of the detector that sees the errors.
        errors_: Every error seen since the last reset.
        drifts_: The drifts detected since the last reset, as known at their detection.
        n_seen_: Number of elements seen since the last reset.

    Examples:
        >>> from river.drift import ADWIN
        >>> from stride.drift import ErrorRateDriftDescriptor
        >>> descriptor = ErrorRateDriftDescriptor(detector=ADWIN(), lookback_method="cusum")
        >>> detections = descriptor.process(error_stream)
        >>> for drift in descriptor.describe_all():
        ...     print(drift.drift_start_index, drift.detected_at, drift.drift_end_index)
    """

    def __init__(
        self,
        detector: Any = None,
        warning_grace_period: int = 3,
        rate_calculation_sample_size: int = 100,
        lookback_method: str = "cusum",
        lookforward_method: str = "peak",
        degradation_only: bool = True,
        burn_in: int = 0,
    ) -> None:
        self.detector = detector
        self.warning_grace_period = warning_grace_period
        self.rate_calculation_sample_size = rate_calculation_sample_size
        self.lookback_method = lookback_method
        self.lookforward_method = lookforward_method
        self.degradation_only = degradation_only
        self.burn_in = burn_in
        self.reset()

    def reset(self) -> None:
        """Forget everything seen so far and start anew with a fresh copy of the detector.

        Raises:
            ConfigurationError: If a parameter is out of range or not one of its options.
        """
        check_in_range(self.warning_grace_period, "warning_grace_period", low=0, integer=True)
        check_in_range(self.rate_calculation_sample_size, "rate_calculation_sample_size", low=1, integer=True)
        check_in_range(self.burn_in, "burn_in", low=0, integer=True)
        check_option(self.lookback_method, LOOKBACK_METHODS, "lookback_method")
        check_option(self.lookforward_method, LOOKFORWARD_METHODS, "lookforward_method")

        self.detector_ = self._new_detector()
        self.errors_: list[int | float] = []
        self.drifts_: list[DriftDescription] = []
        self.n_seen_ = 0
        self._recent: list[int | float] = []
        self._grace_left = self.warning_grace_period
        self._previous_was_warning = False
        self._in_warning = False
        self._drift_detected = False

    def _new_detector(self) -> Any:
        if self.detector is None:
            return river_drift.binary.DDM()
        if isinstance(self.detector, BaseEstimator):
            return clone(self.detector)
        if callable(getattr(self.detector, "clone", None)):
            return self.detector.clone()
        return copy.deepcopy(self.detector)

    @property
    def drift_detected(self) -> bool:
        """Whether drift was detected at the last processed element."""
        return self._drift_detected

    @property
    def warning_detected(self) -> bool:
        """Whether the last processed element lies in a warning phase.

        A warning phase starts with a warning of the detector and lasts until the detector has
        given no warning for `warning_grace_period` elements, or until a drift is detected.
        """
        return self._in_warning

    def update(self, x: int | float) -> None:
        """Process the next error of the model.

        Args:
            x: 0 for a correct prediction, 1 for a wrong one.
        """
        if self.n_seen_ < self.burn_in:
            self.errors_.append(x)
            self.n_seen_ += 1
            self._drift_detected = False
            return

        detector = self.detector_
        previous_estimate = getattr(detector, "estimation", None)
        warning_part = getattr(detector, "adwin_warn", None)
        previous_warning_estimate = getattr(warning_part, "estimation", None)

        detector.update(x)
        self.errors_.append(x)
        self._drift_detected = False

        warning = bool(getattr(detector, "warning_detected", False))
        if (
            self.degradation_only
            and warning
            and warning_part is not None
            and previous_warning_estimate is not None
            and warning_part.estimation < previous_warning_estimate
        ):
            warning = False

        if warning:
            self._grace_left = self.warning_grace_period
        elif self._previous_was_warning:
            self._grace_left -= 1
        self._in_warning = warning or (self._previous_was_warning and self._grace_left > 0)

        self._recent.append(x)

        drift = bool(getattr(detector, "drift_detected", getattr(detector, "change_detected", False)))
        if self.degradation_only and drift and previous_estimate is not None:
            estimate = getattr(detector, "estimation", None)
            if estimate is not None and estimate < previous_estimate:
                drift = False

        if not self._in_warning and not drift:
            self._recent = self._recent[-self.rate_calculation_sample_size :]

        if drift:
            self.drifts_.append(self._describe_detection(self.n_seen_))
            self._drift_detected = True
            self._grace_left = self.warning_grace_period
            self._recent = []
            self._in_warning = False

        self._previous_was_warning = self._in_warning
        self.n_seen_ += 1

    def _describe_detection(self, detection_idx: int) -> DriftDescription:
        """Estimate the onset of the drift detected at `detection_idx` and the error rates around it."""
        # A detector with an adaptive window says how far back its evidence reaches.
        if hasattr(self.detector_, "width"):
            lookback_window = int(self.detector_.width)
        else:
            lookback_window = len(self._recent)

        size = self.rate_calculation_sample_size
        start_idx = estimate_drift_start(self.errors_, detection_idx, self.lookback_method, lookback_window, size)
        rate_at_start = self._rate(start_idx - size // 2, start_idx + size // 2)
        rate_at_detection = self._rate(detection_idx - size, detection_idx)

        return DriftDescription(
            error_rate_at_detection=rate_at_detection,
            error_rate_at_warning=rate_at_start,
            drift_duration=detection_idx - start_idx,
            drift_start_index=start_idx,
            drift_end_index=detection_idx,
            error_rate_at_peak=rate_at_detection,
            detected_at=detection_idx,
        )

    def _rate(self, begin: int, end: int) -> float:
        """Mean of the errors at the positions `begin` to `end - 1`, cut to the errors seen; 0 when empty."""
        window = self.errors_[max(0, begin) : min(end, len(self.errors_))]
        return float(np.mean(window)) if len(window) > 0 else 0.0

    def describe(self) -> DriftDescription | None:
        """Describe the last detected drift as it was known at its detection.

        The onset is estimated; the end is the detection itself, because the errors that follow
        were not known yet. `describe_all` estimates the ends.

        Returns:
            The description, or None when no drift has been detected since the last reset.
        """
        return self.drifts_[-1] if self.drifts_ else None

    def describe_all(self) -> list[DriftDescription]:
        """Describe every drift detected since the last reset, with its end estimated.

        The end of a drift is searched for in the errors that followed its detection, with
        `lookforward_method`. Call it when the stream, or enough of it, has been processed: the end
        of a drift close to the last element cannot be estimated yet and stays at the detection.

        Returns:
            New descriptions in the order of detection; `drifts_` is left as it is. With the end
            estimated, `drift_end_index` is its position, `error_rate_at_peak` the error rate
            around it and `drift_duration` the distance from the onset to it.
        """
        if self.lookforward_method == "none":
            return [dataclasses.replace(drift) for drift in self.drifts_]

        size = self.rate_calculation_sample_size
        described = []
        for drift in self.drifts_:
            end_idx = estimate_drift_end(self.errors_, drift.detected_at or 0, self.lookforward_method, window_size=size)
            duration = drift.drift_duration if drift.drift_start_index is None else end_idx - drift.drift_start_index
            described.append(
                dataclasses.replace(
                    drift,
                    drift_end_index=end_idx,
                    error_rate_at_peak=self._rate(end_idx - size // 2, end_idx + size // 2),
                    drift_duration=duration,
                )
            )
        return described
