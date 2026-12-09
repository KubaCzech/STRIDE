"""Steps of the recurring concept analysis: prototypes per window, clusters of windows, and their evaluation."""

import logging
from collections.abc import Sequence
from typing import Any

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from sklearn.metrics import confusion_matrix

from stride.exceptions import ConfigurationError, OptionalDependencyError
from stride.recurrence.full_window_storage import FullWindowStorage
from stride.recurrence.protree.explainers import APete

__all__ = [
    "cluster_windows",
    "clustered_labels_accuracy",
    "create_prototypes_for_stream",
    "get_drift_from_clusters",
    "median_mask",
    "median_mask_2d",
    "prepare_dataset_from_generator",
    "require_hdbscan",
    "threshold_test",
]

logger = logging.getLogger(__name__)

_MIN_PROTOTYPES = 3
"""A class with fewer prototypes than this gets its prototypes selected again, on its samples alone."""


def median_mask(arr: Any, k: int = 3) -> np.ndarray:
    """Smooth a sequence with a moving median.

    Args:
        arr: Values in their order.
        k: Number of neighbouring values the median is taken of. The ends are padded with the
            first and the last value.

    Returns:
        The smoothed values, as many as given and of the same type.
    """
    arr = np.asarray(arr)
    padded = np.pad(arr, pad_width=k // 2, mode="edge")
    windows = np.lib.stride_tricks.sliding_window_view(padded, k)
    return np.median(windows, axis=1).astype(arr.dtype)


def median_mask_2d(arr: Any, ky: int = 3, kx: int = 3) -> np.ndarray:
    """Smooth a matrix with a moving median.

    Args:
        arr: The matrix.
        ky: Height of the neighbourhood, an odd number.
        kx: Width of the neighbourhood, an odd number.

    Returns:
        The smoothed matrix of the same shape. The edges are padded with their own values.

    Raises:
        ConfigurationError: If `ky` or `kx` is even.
    """
    arr = np.asarray(arr, dtype=np.float64)
    if ky % 2 == 0 or kx % 2 == 0:
        raise ConfigurationError("Both ky and kx must be odd.")

    py, px = ky // 2, kx // 2
    padded = np.pad(arr, pad_width=((py, py), (px, px)), mode="edge")
    windows = np.lib.stride_tricks.sliding_window_view(padded, (ky, kx))
    return np.median(windows, axis=(2, 3))


def require_hdbscan() -> Any:
    """Import `hdbscan`, or say which extra installs it."""
    try:
        import hdbscan
    except ImportError as err:
        raise OptionalDependencyError(
            package_name="hdbscan",
            feature_name="Window clustering (HDBSCAN)",
            extra_name="clustering",
        ) from err
    return hdbscan


def cluster_windows(
    matrix: pd.DataFrame, fix_outliers: bool = True, median_mask_width: int = 1, min_cluster_size: int = 3
) -> np.ndarray:
    """Group the windows of a stream into concepts from the distances between them.

    The distance matrix is clustered with HDBSCAN. Windows of one cluster are close to each other,
    so they share a concept; a window that fits no cluster gets the label -1.

    Args:
        matrix: Distance between every pair of windows, as returned by
            `FullWindowStorage.compute_distance_matrix`.
        fix_outliers: Whether a window between two windows of the same cluster joins that cluster.
        median_mask_width: Size of the median filter applied to the matrix before clustering, an
            odd number; 1 leaves the matrix as it is.
        min_cluster_size: Smallest number of windows that form a concept.

    Returns:
        The cluster of every window, in the order of the matrix; -1 for a window without a cluster.

    Raises:
        OptionalDependencyError: If `hdbscan` is not installed.
        ConfigurationError: If `median_mask_width` is even.
    """
    hdbscan = require_hdbscan()
    clusterer = hdbscan.HDBSCAN(metric="precomputed", min_cluster_size=min_cluster_size)

    if median_mask_width != 1:
        matrix = pd.DataFrame(median_mask_2d(matrix, kx=median_mask_width, ky=median_mask_width))

    labels = clusterer.fit_predict(matrix.values)

    if fix_outliers:
        for i in range(len(labels) - 2):
            if labels[i] == labels[i + 2] and labels[i] != -1:
                labels[i + 1] = labels[i]

    return labels


def get_drift_from_clusters(labels: Sequence[int] | np.ndarray) -> list[int]:
    """Find the windows at which the concept changes.

    Args:
        labels: Cluster of every window, in the order of the stream; -1 for a window without one.

    Returns:
        Positions of the windows whose cluster differs from the cluster of the last window that
        had one. Windows without a cluster are skipped: they neither start nor end a concept.
    """
    drift_locations = []
    last_label = labels[0]
    for i, label in enumerate(labels):
        if label == -1:
            continue
        if label != last_label:
            last_label = label
            drift_locations.append(i)
    return drift_locations


def clustered_labels_accuracy(labels: np.ndarray, true_concept: np.ndarray, outliers_included: bool = True) -> float:
    """Share of the windows whose cluster agrees with the true concept.

    The numbers of the clusters carry no meaning, so the clusters are first matched to the true
    concepts one to one, in the way that gives the most agreements (Hungarian algorithm).

    Args:
        labels: Cluster of every window; -1 for a window without one.
        true_concept: True concept of every window.
        outliers_included: Whether the windows without a cluster count as errors. When False they
            are left out.

    Returns:
        The accuracy, between 0 and 1.
    """
    mask = labels != -1
    pred = labels[mask]
    true_non_out = true_concept[mask]

    cm = confusion_matrix(true_non_out, pred)
    row_ind, col_ind = linear_sum_assignment(cm.max() - cm)
    mapping = dict(zip(col_ind, row_ind))

    pred_mapped = np.array([mapping[p] for p in pred])
    accuracy_no_outliers = np.mean(pred_mapped == true_non_out)

    n_outliers = sum([x == -1 for x in labels])
    accuracy_with_outliers = accuracy_no_outliers * (1 - (n_outliers / len(labels)))

    return accuracy_with_outliers if outliers_included else accuracy_no_outliers


def _evaluate_threshold(concepts_same: bool, distance: float, threshold: float) -> bool:
    """Whether a threshold on the distance judges a pair of windows correctly.

    Args:
        concepts_same: Whether the two windows truly share a concept.
        distance: Distance between the two windows.
        threshold: A distance below it predicts the same concept, above it different concepts.

    Returns:
        True when the prediction agrees with `concepts_same`.
    """
    if concepts_same:
        return distance < threshold
    return distance > threshold


def threshold_test(
    M: pd.DataFrame, true_concept: Sequence[Any], median_mask_dimensions: tuple[int, int] = (1, 1)
) -> list[dict[str, float]]:
    """Measure how well a single threshold on the distance separates same from different concepts.

    Every threshold from 0 to 0.995 in steps of 0.005 is applied to the pairs of windows, and the
    predictions ("same concept" below the threshold) are compared with the true concepts.

    Args:
        M: Distance between every pair of windows.
        true_concept: True concept of every window.
        median_mask_dimensions: Height and width of the median filter applied to the matrix first;
            `(1, 1)` leaves it as it is.

    Returns:
        One dictionary per threshold with `threshold`, `accuracy`, `precision`, `recall`, `fpr`,
        `fnr` and `f1`, where a pair of the same concept is the positive class.
    """
    M = M.to_numpy()
    M = median_mask_2d(M, ky=median_mask_dimensions[0], kx=median_mask_dimensions[1])

    results = []
    for threshold in [x * 0.005 for x in range(200)]:
        TP = FP = TN = FN = 0

        for i in range(len(M)):
            for j in range(i - 1):
                concepts_same = true_concept[i] == true_concept[j]
                prediction_correct = _evaluate_threshold(concepts_same, M[i][j], threshold)

                if concepts_same and prediction_correct:
                    TP += 1
                elif not concepts_same and prediction_correct:
                    TN += 1
                elif concepts_same and not prediction_correct:
                    FN += 1
                else:
                    FP += 1

        total = TP + FP + TN + FN
        precision = TP / (TP + FP) if (TP + FP) > 0 else 0
        recall = TP / (TP + FN) if (TP + FN) > 0 else 0
        results.append(
            {
                "threshold": threshold,
                "accuracy": (TP + TN) / total,
                "precision": precision,
                "recall": recall,
                "fpr": FP / (FP + TN) if (FP + TN) > 0 else 0,
                "fnr": FN / (FN + TP) if (FN + TP) > 0 else 0,
                "f1": 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0,
            }
        )
    return results


def create_prototypes_for_stream(
    model: Any,
    storage: FullWindowStorage,
    dataset: Sequence[Sequence[Any]],
    verbose: bool = True,
    alpha: float = 0.01,
    fallback_alpha: float = 0.05,
) -> None:
    """Train a model on a stream window by window and select the prototypes of every window.

    After the model has learned a window, A-PETE selects the samples of that window that
    represent each class best, as the model sees them. A class that ends with fewer than three
    prototypes gets them selected again on its own samples with `fallback_alpha`.

    Args:
        model: Online random forest of river (for example `ARFClassifier`). It is trained in place.
        storage: Storage that receives every window with its prototypes.
        dataset: The windows as pairs of samples (dictionaries of feature values) and labels, as
            returned by `prepare_dataset_from_generator`.
        verbose: Whether progress is logged at level INFO, to the logger `stride.recurrence.methods`.
        alpha: Stopping threshold of A-PETE: the selection ends when a new prototype improves the
            coverage by less than this share.
        fallback_alpha: Threshold of the second selection for a class with too few prototypes.
    """
    for i in range(len(dataset)):
        if verbose and i % 10 == 0:
            logger.info("Window %d/%d", i, len(dataset))

        x_block, y_block = dataset[i]

        for x, y in zip(x_block, y_block):
            model.learn_one(x, y)

        # A fresh selector sees the model as it is after this window.
        current_prototypes = APete(model=model, alpha=alpha).select_prototypes(x_block, y_block)

        for class_name in set(y_block):
            if len(current_prototypes[class_name]) < _MIN_PROTOTYPES:
                if verbose:
                    logger.info(
                        "Window %d: fewer than %d prototypes of class %s, selecting again.", i, _MIN_PROTOTYPES, class_name
                    )

                x_block_class = tuple(x for x, y in zip(x_block, y_block) if y == class_name)
                y_block_class = tuple([class_name] * len(x_block_class))
                class_prototypes = APete(model=model, alpha=fallback_alpha).select_prototypes(x_block_class, y_block_class)
                current_prototypes[class_name] = class_prototypes[class_name]

        storage.store_window(iteration=i, x=x_block, y=y_block, prototypes=current_prototypes, explainer=None, drift=False)

    if verbose:
        logger.info("Stored %d windows", len(storage.get_all_iterations()))


def prepare_dataset_from_generator(X: Any, y: Any, window_size: int) -> list[list[tuple]]:
    """Cut a stream into consecutive windows in the format of river.

    Args:
        X: Features of the stream, a data frame or an array of shape `(n_samples, n_features)`.
            The features of an array are named `f0, f1, ...`.
        y: Labels of the stream.
        window_size: Number of samples per window.

    Returns:
        One pair per complete window: the samples as dictionaries of feature values, and the
        labels. Samples at the end that do not fill a window are left out.
    """
    X_np = X.to_numpy() if hasattr(X, "to_numpy") else X
    y_np = y.to_numpy() if hasattr(y, "to_numpy") else y
    feature_names = list(X.columns) if hasattr(X, "columns") else [f"f{k}" for k in range(X.shape[1])]

    dataset = []
    for i in range(len(X) // window_size):
        x_block = X_np[i * window_size : (i + 1) * window_size]
        y_block = y_np[i * window_size : (i + 1) * window_size]

        x_dicts = []
        for row in x_block:
            if hasattr(row, "tolist"):
                row = row.tolist()
            x_dicts.append({feature_names[k]: v for k, v in enumerate(row)})
        y_list = y_block.tolist() if hasattr(y_block, "tolist") else list(y_block)

        dataset.append([tuple(x_dicts), tuple(y_list)])
    return dataset
