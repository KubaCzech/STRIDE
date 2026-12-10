"""Helpers shared by the datasets: frames from River streams and the mixing of two concepts."""

import itertools
from collections.abc import Iterable, Sequence

import numpy as np
import pandas as pd

from stride.exceptions import ConfigurationError, DataValidationError
from stride.validation import check_in_range

__all__ = [
    "apply_sigmoid_drift",
    "check_before_after",
    "feature_frame",
    "generate_river_data",
    "generate_river_data_with_selection",
]


def check_before_after(n_samples_before: int, n_samples_after: int, drift_width: int) -> None:
    """Check the parameters that describe a stream with one drift.

    Args:
        n_samples_before: Number of samples before the drift.
        n_samples_after: Number of samples after the drift.
        drift_width: Width of the transition in samples.

    Raises:
        ConfigurationError: If a length is not a positive integer or the width is negative.
    """
    check_in_range(n_samples_before, "n_samples_before", low=1, integer=True)
    check_in_range(n_samples_after, "n_samples_after", low=1, integer=True)
    check_in_range(drift_width, "drift_width", low=0)


def feature_frame(records: Iterable[dict]) -> pd.DataFrame:
    """Build a feature DataFrame from River sample dictionaries.

    Some River generators key features by position (`0, 1, ...`). Integer column names break tools
    that expect named features (LIME, for one), so they are renamed to `x0, x1, ...`; string names
    are kept.

    Args:
        records: One feature dictionary per sample.

    Returns:
        Features DataFrame with string column names.
    """
    X = pd.DataFrame(records)
    X.columns = [f"x{c}" if isinstance(c, (int, np.integer)) else str(c) for c in X.columns]
    return X


def generate_river_data(river_stream: Iterable, total_samples: int, n_features: int = 2) -> tuple[pd.DataFrame, pd.Series]:
    """Take samples from a River stream whose features are keyed by position.

    Args:
        river_stream: Stream of `(features, label)` pairs.
        total_samples: Number of samples to take.
        n_features: Number of leading features to keep.

    Returns:
        Tuple `(X, y)` with the columns `X1, X2, ...` and the labels named `Y`.

    Raises:
        ConfigurationError: If the stream has fewer than `n_features` features keyed by position.
    """
    X_all = []
    y_all = []
    for x, y_val in itertools.islice(river_stream, total_samples):
        try:
            X_all.append([x[i] for i in range(n_features)])
        except KeyError as error:
            raise ConfigurationError(
                f"The stream has no feature at position {error}; it cannot give {n_features} features."
            ) from error
        y_all.append(y_val)

    X = pd.DataFrame(X_all, columns=[f"X{i + 1}" for i in range(n_features)])
    y = pd.Series(y_all, name="Y")
    return X, y


def generate_river_data_with_selection(
    river_stream: Iterable, total_samples: int, feature_names: Sequence[str]
) -> tuple[pd.DataFrame, pd.Series]:
    """Take samples from a River stream and keep the features of the given names.

    Args:
        river_stream: Stream of `(features, label)` pairs.
        total_samples: Number of samples to read.
        feature_names: Names of the features to keep.

    Returns:
        Tuple `(X, y)` with the labels named `Y`. A sample that lacks one of the features is left
        out, so the result can be shorter than `total_samples`.
    """
    X_all = []
    y_all = []
    for x, y_val in itertools.islice(river_stream, total_samples):
        features = [x[name] for name in feature_names if name in x]
        if len(features) == len(feature_names):
            X_all.append(features)
            y_all.append(y_val)

    X = pd.DataFrame(X_all, columns=list(feature_names))
    y = pd.Series(y_all, name="Y")
    return X, y


def apply_sigmoid_drift(arr1: np.ndarray, arr2: np.ndarray, drift_point: int, drift_width: int) -> np.ndarray:
    """Mix two streams so that the second replaces the first around a drift point.

    With a width below 2 the change is abrupt. Otherwise every sample comes from the second stream
    with a probability that follows a sigmoid centred at `drift_point`; the choice is drawn from the
    global NumPy generator, so the caller sets the seed.

    Args:
        arr1: The first concept (before the drift).
        arr2: The second concept (after the drift).
        drift_point: Sample index at which the drift is centred.
        drift_width: Width of the transition in samples.

    Returns:
        Array of the shape of the inputs with every element taken from `arr1` or `arr2`.

    Raises:
        DataValidationError: If the arrays have different shapes.
    """
    if arr1.shape != arr2.shape:
        raise DataValidationError(f"Arrays must have the same shape. Got {arr1.shape} and {arr2.shape}")

    total_samples = arr1.shape[0]
    indices = np.arange(total_samples)

    w = max(1, drift_width)
    if drift_width < 2:
        mask = indices >= drift_point
    else:
        v = -4.0 * (indices - drift_point) / w
        v = np.clip(v, -500, 500)  # keeps exp from overflowing
        p_concept_2 = 1.0 / (1.0 + np.exp(v))
        random_probs = np.random.random(total_samples)
        mask = random_probs < p_concept_2

    if arr1.ndim > 1:
        shape = [1] * arr1.ndim
        shape[0] = total_samples
        mask = mask.reshape(shape)

    return np.where(mask, arr2, arr1)
