"""Where a drift of the error rate started and where it ended, estimated from the errors around its detection.

A detector raises its alarm some time after the error rate began to change. The functions here look
back from the detection for the onset and forward for the peak or the recovery. They are stateless:
they take the sequence of errors (0 for a correct prediction, 1 for a wrong one) and positions in it.
"""

from collections.abc import Sequence

import numpy as np

from stride.validation import check_option

__all__ = ["LOOKBACK_METHODS", "LOOKFORWARD_METHODS", "estimate_drift_end", "estimate_drift_start"]

LOOKBACK_METHODS: tuple[str, ...] = ("cusum", "threshold", "gradient", "none")
"""Names of the methods that estimate the onset of a drift."""

LOOKFORWARD_METHODS: tuple[str, ...] = ("peak", "recovery", "none")
"""Names of the methods that estimate the end of a drift."""

_MIN_HISTORY = 50
"""A detection earlier than this has too little history; its onset is the start of the stream."""


def _start_cusum(errors: Sequence[float], detection_idx: int, lookback_window: int) -> int:
    """Onset as the point where a one-sided CUSUM of the errors above their baseline crosses its limit."""
    if detection_idx < _MIN_HISTORY:
        return 0

    start_idx = max(0, detection_idx - lookback_window)
    segment = errors[start_idx:detection_idx]
    if len(segment) < 20:
        return start_idx

    baseline_size = min(50, len(segment) // 4)
    baseline_mean = np.mean(segment[:baseline_size])

    cusum = 0.0
    for i in range(baseline_size, len(segment)):
        cusum = max(0.0, cusum + (segment[i] - baseline_mean - 0.1))
        if cusum > 1.5:
            return start_idx + i
    return start_idx + baseline_size


def _start_threshold(errors: Sequence[float], detection_idx: int, lookback_window: int, window_size: int) -> int:
    """Onset as the first of 20 consecutive positions whose error rate is 1.5 times the baseline rate."""
    if detection_idx < _MIN_HISTORY:
        return 0

    start_idx = max(0, detection_idx - lookback_window)
    baseline_end = min(start_idx + window_size, detection_idx - 50)
    if baseline_end <= start_idx:
        return start_idx
    baseline_rate = float(np.mean(errors[start_idx:baseline_end]))

    sustained = 0
    for i in range(baseline_end, detection_idx):
        local_size = detection_idx - i if i + window_size > detection_idx else window_size
        if local_size < 10:
            continue
        if float(np.mean(errors[i : i + local_size])) > baseline_rate * 1.5:
            sustained += 1
            if sustained >= 20:
                return max(start_idx, i - 20)
        else:
            sustained = 0
    return baseline_end


def _start_gradient(errors: Sequence[float], detection_idx: int, lookback_window: int) -> int:
    """Onset as the first position where the error rate of 20 samples rises by more than 0.01 in one step."""
    if detection_idx < _MIN_HISTORY:
        return 0

    window_size = 20
    start_idx = max(0, detection_idx - lookback_window)
    rates = [float(np.mean(errors[i : i + window_size])) for i in range(start_idx, detection_idx - window_size)]
    if len(rates) < 2:
        return start_idx

    for i, gradient in enumerate(np.diff(rates)):
        if gradient > 0.01:
            return start_idx + i
    return start_idx


def _end_peak(errors: Sequence[float], detection_idx: int, lookforward_window: int, window_size: int) -> int:
    """End as the start of the last window, in steps of `window_size`, before the error rate falls."""
    n_errors = len(errors)
    end_idx = min(detection_idx + lookforward_window, n_errors)
    if detection_idx >= n_errors or detection_idx + window_size > n_errors:
        return detection_idx

    previous_rate = float(np.mean(errors[detection_idx : detection_idx + window_size]))
    best_idx = detection_idx
    current_idx = detection_idx + window_size
    while current_idx + window_size <= end_idx:
        rate = float(np.mean(errors[current_idx : current_idx + window_size]))
        if rate < previous_rate:
            return best_idx
        best_idx = current_idx
        previous_rate = rate
        current_idx += window_size
    return best_idx


def _end_recovery(errors: Sequence[float], detection_idx: int, lookforward_window: int) -> int:
    """End as the point where a one-sided CUSUM of the errors below their level at detection crosses its limit."""
    n_errors = len(errors)
    end_idx = min(detection_idx + lookforward_window, n_errors)
    if detection_idx >= n_errors or end_idx - detection_idx < 20:
        return detection_idx

    window_size = min(20, end_idx - detection_idx)
    high_level = float(np.mean(errors[detection_idx : detection_idx + window_size]))

    cusum = 0.0
    for i in range(detection_idx + window_size, end_idx):
        cusum = max(0.0, cusum + (high_level - errors[i] - 0.1))
        if cusum > 1.5:
            return i
    return end_idx - 1


def estimate_drift_start(
    errors: Sequence[float],
    detection_idx: int,
    method: str = "cusum",
    lookback_window: int = 300,
    window_size: int = 100,
) -> int:
    """Estimate where the error rate began to change before a detection.

    Args:
        errors: The errors of the stream up to the detection at least (0 correct, 1 wrong).
        detection_idx: Position at which the detector reported the drift.
        method: How the onset is searched for:

            - `"cusum"`: where the accumulated excess of the errors over their baseline, the mean
                of the first quarter of the lookback window, crosses a limit;
            - `"threshold"`: the first of 20 consecutive positions whose error rate is 1.5 times
                the baseline rate;
            - `"gradient"`: the first position where the error rate of 20 samples rises by more
                than 0.01 in one step;
            - `"none"`: the start of the lookback window.
        lookback_window: Number of positions before the detection that are searched.
        window_size: Number of samples of an error rate; used by `"threshold"` only.

    Returns:
        Position of the onset, between `detection_idx - lookback_window` (0 at least) and
        `detection_idx`.

    Raises:
        ConfigurationError: If `method` is not one of `LOOKBACK_METHODS`.
    """
    check_option(method, LOOKBACK_METHODS, "method")
    earliest = max(0, detection_idx - lookback_window)
    if method == "cusum":
        start = _start_cusum(errors, detection_idx, lookback_window)
    elif method == "threshold":
        start = _start_threshold(errors, detection_idx, lookback_window, window_size)
    elif method == "gradient":
        start = _start_gradient(errors, detection_idx, lookback_window)
    else:
        start = earliest
    return max(earliest, min(start, detection_idx))


def estimate_drift_end(
    errors: Sequence[float],
    detection_idx: int,
    method: str = "peak",
    lookforward_window: int = 200,
    window_size: int = 100,
) -> int:
    """Estimate where a drift ended from the errors after its detection.

    Args:
        errors: The errors of the stream (0 correct, 1 wrong), including those after the detection.
        detection_idx: Position at which the detector reported the drift.
        method: How the end is searched for:

            - `"peak"`: the error rate is followed in windows of `window_size` samples until it
                falls; the end is the start of the last window before the fall;
            - `"recovery"`: where the accumulated shortfall of the errors below their level at the
                detection crosses a limit, that is where the model recovers;
            - `"none"`: the detection itself.
        lookforward_window: Number of positions after the detection that are searched.
        window_size: Number of samples of an error rate; used by `"peak"` only.

    Returns:
        Position of the end, not before `detection_idx`. The detection itself when too few errors
        follow it.

    Raises:
        ConfigurationError: If `method` is not one of `LOOKFORWARD_METHODS`.
    """
    check_option(method, LOOKFORWARD_METHODS, "method")
    if method == "peak":
        return _end_peak(errors, detection_idx, lookforward_window, window_size)
    if method == "recovery":
        return _end_recovery(errors, detection_idx, lookforward_window)
    return detection_idx
