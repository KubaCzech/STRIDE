"""Tables that describe the windows of a stream and their prototypes."""

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
import pandas as pd

from stride.recurrence.full_window_storage import FullWindowStorage

__all__ = [
    "WINDOW_SUMMARY_COLUMNS",
    "class_counts",
    "nearest_prototype_class",
    "prototype_counts",
    "prototype_coverage",
    "prototype_feature_statistics",
    "summarize_windows",
]

WINDOW_SUMMARY_COLUMNS: tuple[str, ...] = (
    "window",
    "n_samples",
    "n_prototypes",
    "n_classes",
    "n_classes_with_prototypes",
    "compression",
    "class_entropy",
    "class_imbalance",
)
"""Columns of the table of `summarize_windows`, in this order."""


def _chosen(storage: FullWindowStorage, windows: Sequence[int] | None) -> list[int]:
    return storage.get_all_iterations() if windows is None else list(windows)


def _distance(prototype: Mapping, sample: Mapping) -> float:
    """Euclidean distance over the features both have; infinite when they share none."""
    common = set(prototype) & set(sample)
    if not common:
        return float("inf")
    return float(np.sqrt(sum((prototype[name] - sample[name]) ** 2 for name in common)))


def _nearest_classes(samples: Sequence[Mapping], prototypes: Mapping[Any, Sequence[Mapping]]) -> list:
    """Class of the nearest prototype of every sample; None when no prototype shares a feature with it."""
    nearest = []
    for sample in samples:
        best, best_class = float("inf"), None
        for label, class_prototypes in prototypes.items():
            for prototype in class_prototypes:
                distance = _distance(prototype, sample)
                if distance < best:
                    best, best_class = distance, label
        nearest.append(best_class)
    return nearest


def _samples_nearest_to(
    prototype: Mapping, class_prototypes: Sequence[Mapping], samples: Sequence[Mapping], candidates: Sequence[int]
) -> list[int]:
    """Those of the candidate samples to which no other prototype of the class is closer."""
    chosen: list[int] = []
    for index in candidates:
        sample = samples[index]
        own = _distance(prototype, sample)
        if not any(_distance(other, sample) < own for other in class_prototypes if other is not prototype):
            chosen.append(index)
    return chosen


def summarize_windows(storage: FullWindowStorage, windows: Sequence[int] | None = None) -> pd.DataFrame:
    """Describe every window of a stream by its size, its prototypes and its classes.

    Args:
        storage: Storage with the windows of a stream, for example `details["storage"]` of the
            explanation of `RecurringConceptAnalyzer`.
        windows: Numbers of the windows to describe; by default all.

    Returns:
        One row per window with the columns of `WINDOW_SUMMARY_COLUMNS`: `window`, `n_samples`,
        `n_prototypes`, `n_classes` (labels among the samples), `n_classes_with_prototypes`,
        `compression` (prototypes per sample), `class_entropy` (entropy of the labels in bits) and
        `class_imbalance` (size of the largest class over the smallest; missing for one class).

    Raises:
        ConfigurationError: If the storage has no window with one of the numbers.
    """
    rows = []
    for window in _chosen(storage, windows):
        _, y, prototypes, _ = storage.get_window_data(window)
        counts = pd.Series(list(y)).value_counts()
        shares = counts / len(y)
        n_prototypes = sum(len(class_prototypes) for class_prototypes in prototypes.values())
        rows.append(
            {
                "window": window,
                "n_samples": len(y),
                "n_prototypes": n_prototypes,
                "n_classes": len(counts),
                "n_classes_with_prototypes": len(prototypes),
                "compression": n_prototypes / len(y),
                "class_entropy": float(-np.sum(shares * np.log2(shares))),
                "class_imbalance": counts.max() / counts.min() if len(counts) > 1 else np.nan,
            }
        )
    return pd.DataFrame(rows, columns=list(WINDOW_SUMMARY_COLUMNS))


def class_counts(storage: FullWindowStorage, windows: Sequence[int] | None = None) -> pd.DataFrame:
    """Count the samples of every class in every window.

    Args:
        storage: Storage with the windows of a stream.
        windows: Numbers of the windows to count; by default all.

    Returns:
        Table with one row per window (index `window`) and one column per class, sorted; 0 where a
        window has no sample of the class.

    Raises:
        ConfigurationError: If the storage has no window with one of the numbers.
    """
    chosen = _chosen(storage, windows)
    counts = [pd.Series(list(storage.get_window_data(window)[1])).value_counts() for window in chosen]
    return _count_table(counts, chosen)


def prototype_counts(storage: FullWindowStorage, windows: Sequence[int] | None = None) -> pd.DataFrame:
    """Count the prototypes of every class in every window.

    Args:
        storage: Storage with the windows of a stream.
        windows: Numbers of the windows to count; by default all.

    Returns:
        Table with one row per window (index `window`) and one column per class, sorted; 0 where a
        window has no prototype of the class.

    Raises:
        ConfigurationError: If the storage has no window with one of the numbers.
    """
    chosen = _chosen(storage, windows)
    counts = [
        pd.Series({label: len(class_prototypes) for label, class_prototypes in storage.get_window_data(window)[2].items()})
        for window in chosen
    ]
    return _count_table(counts, chosen)


def _count_table(counts: Sequence[pd.Series], windows: Sequence[int]) -> pd.DataFrame:
    labels = sorted({label for series in counts for label in series.index})
    table = pd.DataFrame([[int(series.get(label, 0)) for label in labels] for series in counts], columns=labels)
    table.index = pd.Index(list(windows), name="window")
    return table


def nearest_prototype_class(storage: FullWindowStorage, window_nr: int) -> pd.Series:
    """Find for every sample of a window the class of its nearest prototype.

    The distance is Euclidean. A sample whose nearest prototype belongs to another class than its
    own is one the prototypes misrepresent.

    Args:
        storage: Storage with the windows of a stream.
        window_nr: Number of the window.

    Returns:
        One value per sample, in the order of the window: the class of the nearest prototype, or
        None when the window has no prototype.

    Raises:
        ConfigurationError: If the storage has no window with that number.
    """
    x, _, prototypes, _ = storage.get_window_data(window_nr)
    return pd.Series(_nearest_classes(list(x), prototypes), dtype=object, name="nearest_prototype_class")


def prototype_coverage(storage: FullWindowStorage, window_nr: int) -> pd.DataFrame:
    """Count the samples every prototype of a window stands for, by the class of the samples.

    A sample belongs to the class of its nearest prototype (see `nearest_prototype_class`) and,
    within that class, to the prototype closest to it; samples at the same distance from two
    prototypes count for both.

    Args:
        storage: Storage with the windows of a stream.
        window_nr: Number of the window.

    Returns:
        One row per prototype and class of samples, with the columns `class` (of the prototype),
        `prototype` (its number within the class, from 1), `sample_class` and `n_samples`. Every
        prototype has a row for every class of the window, 0 where it stands for no such sample.

    Raises:
        ConfigurationError: If the storage has no window with that number.
    """
    x, y, prototypes, _ = storage.get_window_data(window_nr)
    samples, labels = list(x), list(y)
    nearest = _nearest_classes(samples, prototypes)
    sample_classes = sorted(set(labels))
    rows = []
    for label in sorted(prototypes):
        candidates = [index for index, nearest_class in enumerate(nearest) if nearest_class == label]
        for number, prototype in enumerate(prototypes[label], start=1):
            covered = [labels[index] for index in _samples_nearest_to(prototype, prototypes[label], samples, candidates)]
            rows += [
                {"class": label, "prototype": number, "sample_class": sample_class, "n_samples": covered.count(sample_class)}
                for sample_class in sample_classes
            ]
    return pd.DataFrame(rows, columns=["class", "prototype", "sample_class", "n_samples"])


def prototype_feature_statistics(storage: FullWindowStorage, window_nr: int) -> pd.DataFrame:
    """Summarize the features of the prototypes of every class of a window.

    Args:
        storage: Storage with the windows of a stream.
        window_nr: Number of the window.

    Returns:
        One row per class and feature with the columns `class`, `feature`, `mean`, `std` (with `n`
        in the denominator), `min` and `max` over the prototypes of the class.

    Raises:
        ConfigurationError: If the storage has no window with that number.
    """
    _, _, prototypes, _ = storage.get_window_data(window_nr)
    rows = []
    for label in sorted(prototypes):
        values: dict[Any, list[float]] = {}
        for prototype in prototypes[label]:
            for feature, value in prototype.items():
                values.setdefault(feature, []).append(value)
        rows += [
            {
                "class": label,
                "feature": feature,
                "mean": np.mean(values[feature]),
                "std": np.std(values[feature]),
                "min": np.min(values[feature]),
                "max": np.max(values[feature]),
            }
            for feature in sorted(values)
        ]
    return pd.DataFrame(rows, columns=["class", "feature", "mean", "std", "min", "max"])
