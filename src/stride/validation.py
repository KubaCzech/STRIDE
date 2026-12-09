"""Validation of inputs and parameters, shared by every analyzer.

The functions convert the accepted inputs to one form (a data frame of numeric features with text
column names, a one-dimensional array of labels) and raise the exceptions of `stride.exceptions`:

- `DimensionalityError` for a wrong shape;
- `DataValidationError` for wrong content;
- `ConfigurationError` for a wrong parameter value.

All three are also `ValueError`.
"""

from collections.abc import Collection, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from stride.exceptions import ConfigurationError, DataValidationError, DimensionalityError

__all__ = [
    "WindowPair",
    "WindowSequence",
    "check_features",
    "check_in_range",
    "check_labels",
    "check_option",
    "check_window_pair",
    "check_window_sequence",
    "sorted_classes",
]


@dataclass(frozen=True, eq=False)
class WindowPair:
    """Two validated windows of a stream: the reference window and the detection window.

    Attributes:
        X_before: Features of the reference window, with a default index.
        y_before: Labels of the reference window.
        X_after: Features of the detection window, with the columns of `X_before`.
        y_after: Labels of the detection window.
        feature_names: Names of the features, as text.
        classes: Labels found in either window, sorted.
    """

    X_before: pd.DataFrame
    y_before: np.ndarray
    X_after: pd.DataFrame
    y_after: np.ndarray
    feature_names: list[str]
    classes: list[Any]

    @property
    def n_features(self) -> int:
        """Number of features."""
        return len(self.feature_names)

    @property
    def common_classes(self) -> list[Any]:
        """Classes that have samples in both windows, sorted."""
        before, after = set(self.y_before.tolist()), set(self.y_after.tolist())
        return [label for label in self.classes if label in before and label in after]

    def of_class(self, label: Any) -> tuple[pd.DataFrame, pd.DataFrame]:
        """Return the samples of one class from both windows.

        Args:
            label: Class label.

        Returns:
            Tuple of the features of the class in the reference window and in the detection window.
            A frame is empty when the class is missing from that window.
        """
        return self.X_before[self.y_before == label], self.X_after[self.y_after == label]


@dataclass(frozen=True, eq=False)
class WindowSequence:
    """A validated stream cut into consecutive windows of equal length.

    Attributes:
        windows: Features and labels of every window, in the order of the stream.
        window_size: Number of samples per window.
        feature_names: Names of the features, as text.
        classes: Labels found in the stream, sorted.
        n_dropped: Samples at the end of the stream that did not fill a window.
    """

    windows: list[tuple[pd.DataFrame, np.ndarray]]
    window_size: int
    feature_names: list[str]
    classes: list[Any]
    n_dropped: int

    def __len__(self) -> int:
        """Number of windows."""
        return len(self.windows)


def check_option(value: Any, options: Collection[Any], name: str) -> Any:
    """Check that a parameter has one of the allowed values.

    Args:
        value: Value of the parameter.
        options: Allowed values.
        name: Name of the parameter, for the message.

    Returns:
        The value, unchanged.

    Raises:
        ConfigurationError: If the value is not among the options.
    """
    if value not in options:
        allowed = ", ".join(repr(option) for option in options)
        raise ConfigurationError(f"{name} must be one of {allowed}; got {value!r}.")
    return value


def check_in_range(
    value: float,
    name: str,
    *,
    low: float | None = None,
    high: float | None = None,
    low_inclusive: bool = True,
    high_inclusive: bool = True,
    integer: bool = False,
) -> float:
    """Check that a numeric parameter lies within bounds.

    Args:
        value: Value of the parameter.
        name: Name of the parameter, for the message.
        low: Lower bound, or None for no bound.
        high: Upper bound, or None for no bound.
        low_inclusive: Whether `low` itself is allowed.
        high_inclusive: Whether `high` itself is allowed.
        integer: Whether the value must be a whole number.

    Returns:
        The value, unchanged.

    Raises:
        ConfigurationError: If the value is not a number, is not whole when it must be, or lies
            outside the bounds.
    """
    if isinstance(value, bool) or not isinstance(value, (int, float, np.integer, np.floating)) or np.isnan(value):
        raise ConfigurationError(f"{name} must be a number; got {value!r}.")
    if integer and not isinstance(value, (int, np.integer)):
        raise ConfigurationError(f"{name} must be an integer; got {value!r}.")
    below = low is not None and (value < low or (value == low and not low_inclusive))
    above = high is not None and (value > high or (value == high and not high_inclusive))
    if below or above:
        left = "" if low is None else f"{'>=' if low_inclusive else '>'} {low}"
        right = "" if high is None else f"{'<=' if high_inclusive else '<'} {high}"
        raise ConfigurationError(f"{name} must be {' and '.join(part for part in (left, right) if part)}; got {value!r}.")
    return value


def sorted_classes(*labels: np.ndarray) -> list[Any]:
    """Return the distinct labels of the given arrays in a stable order.

    Labels of one type are sorted by value. Labels of several types (for example numbers and text)
    cannot be compared, so they are sorted by type name and then by their text.

    Args:
        *labels: Arrays of labels.

    Returns:
        Sorted list of the distinct labels, as Python scalars.
    """
    distinct = {label for array in labels for label in np.asarray(array).tolist()}
    try:
        return sorted(distinct)
    except TypeError:
        return sorted(distinct, key=lambda label: (type(label).__name__, str(label)))


def check_features(
    X: Any,
    *,
    name: str = "X",
    feature_names: Sequence[str] | None = None,
    min_samples: int = 1,
    min_features: int = 1,
    allow_nan: bool = False,
) -> pd.DataFrame:
    """Convert a feature matrix to a data frame of numeric columns with text names.

    The input is never changed: the result is a copy with a default index.

    Args:
        X: Data frame, two-dimensional array or nested sequence of shape `(n_samples, n_features)`.
        name: Name of the argument, for the messages.
        feature_names: Names to give to the columns. By default a data frame keeps its column
            names, converted to text, and an array gets `x0, x1, ...`.
        min_samples: Smallest allowed number of rows.
        min_features: Smallest allowed number of columns.
        allow_nan: Whether missing values are accepted.

    Returns:
        Data frame of shape `(n_samples, n_features)`.

    Raises:
        DimensionalityError: If the input is not two-dimensional, has too few rows or columns, or
            the number of `feature_names` differs from the number of columns.
        DataValidationError: If a column is not numeric, two columns have the same name, or the
            input holds missing values while `allow_nan` is False.
    """
    if isinstance(X, pd.DataFrame):
        frame = X.copy()
    else:
        values = np.asarray(X)
        if values.ndim != 2:
            raise DimensionalityError(
                f"{name} must be two-dimensional (n_samples, n_features); got {values.ndim} dimension(s)."
            )
        frame = pd.DataFrame(values).infer_objects()
        frame.columns = [f"x{i}" for i in range(frame.shape[1])]
    frame = frame.reset_index(drop=True)

    if feature_names is not None:
        if len(feature_names) != frame.shape[1]:
            raise DimensionalityError(f"{name} has {frame.shape[1]} feature(s), but {len(feature_names)} name(s) were given.")
        frame.columns = list(feature_names)
    frame.columns = [str(column) for column in frame.columns]

    if frame.shape[0] < min_samples:
        raise DimensionalityError(f"{name} needs at least {min_samples} sample(s); got {frame.shape[0]}.")
    if frame.shape[1] < min_features:
        raise DimensionalityError(f"{name} needs at least {min_features} feature(s); got {frame.shape[1]}.")

    duplicated = frame.columns[frame.columns.duplicated()].unique().tolist()
    if duplicated:
        raise DataValidationError(f"{name} has more than one feature named {', '.join(duplicated)}.")
    non_numeric = [column for column in frame.columns if not pd.api.types.is_numeric_dtype(frame[column])]
    if non_numeric:
        raise DataValidationError(
            f"{name} has non-numeric feature(s): {', '.join(non_numeric)}. Encode them as numbers first."
        )
    if not allow_nan:
        n_missing = int(frame.isna().to_numpy().sum())
        if n_missing:
            raise DataValidationError(f"{name} has {n_missing} missing value(s). Impute or drop them first.")
    return frame


def check_labels(y: Any, n_samples: int, *, name: str = "y") -> np.ndarray:
    """Convert labels to a one-dimensional array and compare its length with the features.

    Args:
        y: Series, array or sequence of labels of any type.
        n_samples: Number of rows of the matching feature matrix.
        name: Name of the argument, for the messages.

    Returns:
        One-dimensional array of labels (a copy).

    Raises:
        DimensionalityError: If the labels are not one-dimensional or their number differs from
            `n_samples`.
        DataValidationError: If a label is missing.
    """
    if y is None:
        raise DataValidationError(f"{name} is required: the analysis is done per class.")
    labels = np.array(y)
    if labels.ndim == 2 and labels.shape[1] == 1:
        labels = labels.ravel()
    if labels.ndim != 1:
        raise DimensionalityError(f"{name} must be one-dimensional; got {labels.ndim} dimension(s).")
    if labels.shape[0] != n_samples:
        raise DimensionalityError(f"{name} has {labels.shape[0]} label(s) for {n_samples} sample(s).")
    if pd.isna(labels).any():
        raise DataValidationError(f"{name} has missing labels.")
    return labels


def check_window_pair(
    X_before: Any,
    y_before: Any,
    X_after: Any,
    y_after: Any,
    *,
    feature_names: Sequence[str] | None = None,
    min_samples: int = 1,
    min_features: int = 1,
    allow_nan: bool = False,
) -> WindowPair:
    """Validate the two windows that a window-pair analyzer compares.

    Both windows end up with the same columns in the same order. When only one of them is a data
    frame, its column names are used for both; a detection window with the same columns in another
    order is reordered.

    Args:
        X_before: Features of the reference window.
        y_before: Labels of the reference window.
        X_after: Features of the detection window.
        y_after: Labels of the detection window.
        feature_names: Names to give to the features of both windows.
        min_samples: Smallest allowed number of samples per window.
        min_features: Smallest allowed number of features.
        allow_nan: Whether missing feature values are accepted.

    Returns:
        The validated windows.

    Raises:
        DimensionalityError: If a window has a wrong shape, or the windows differ in the number of
            features.
        DataValidationError: If a window has wrong content, or two data frames have different
            column names.
    """
    options: dict[str, Any] = {"min_samples": min_samples, "min_features": min_features, "allow_nan": allow_nan}
    before = check_features(X_before, name="X_before", feature_names=feature_names, **options)
    after = check_features(X_after, name="X_after", feature_names=feature_names, **options)

    if before.shape[1] != after.shape[1]:
        raise DimensionalityError(f"X_before has {before.shape[1]} feature(s) and X_after has {after.shape[1]}.")
    if feature_names is None:
        named_before, named_after = isinstance(X_before, pd.DataFrame), isinstance(X_after, pd.DataFrame)
        if named_before and named_after:
            if set(before.columns) != set(after.columns):
                different = sorted(set(before.columns) ^ set(after.columns))
                raise DataValidationError(f"X_before and X_after have different features: {', '.join(different)}.")
            after = after[before.columns]
        elif named_after:
            before.columns = after.columns
        else:
            after.columns = before.columns

    labels_before = check_labels(y_before, len(before), name="y_before")
    labels_after = check_labels(y_after, len(after), name="y_after")
    return WindowPair(
        X_before=before,
        y_before=labels_before,
        X_after=after,
        y_after=labels_after,
        feature_names=list(before.columns),
        classes=sorted_classes(labels_before, labels_after),
    )


def check_window_sequence(
    X: Any,
    y: Any,
    window_size: int,
    *,
    feature_names: Sequence[str] | None = None,
    min_windows: int = 2,
    allow_nan: bool = False,
) -> WindowSequence:
    """Validate a stream and cut it into consecutive windows of `window_size` samples.

    Samples at the end of the stream that do not fill a window are left out.

    Args:
        X: Features of the stream, in the order of arrival.
        y: Labels of the stream.
        window_size: Number of samples per window.
        feature_names: Names to give to the features.
        min_windows: Smallest allowed number of complete windows.
        allow_nan: Whether missing feature values are accepted.

    Returns:
        The validated windows.

    Raises:
        ConfigurationError: If `window_size` is not a positive integer.
        DimensionalityError: If the stream has a wrong shape or is too short for `min_windows`
            windows.
        DataValidationError: If the stream has wrong content.
    """
    check_in_range(window_size, "window_size", low=1, integer=True)
    frame = check_features(X, feature_names=feature_names, allow_nan=allow_nan)
    labels = check_labels(y, len(frame))
    n_windows = len(frame) // window_size
    if n_windows < min_windows:
        raise DimensionalityError(
            f"The stream has {len(frame)} sample(s), which gives {n_windows} window(s) of {window_size}; "
            f"at least {min_windows} are needed."
        )
    windows = [
        (
            frame.iloc[start : start + window_size].reset_index(drop=True),
            labels[start : start + window_size],
        )
        for start in range(0, n_windows * window_size, window_size)
    ]
    return WindowSequence(
        windows=windows,
        window_size=int(window_size),
        feature_names=list(frame.columns),
        classes=sorted_classes(labels),
        n_dropped=len(frame) - n_windows * window_size,
    )
