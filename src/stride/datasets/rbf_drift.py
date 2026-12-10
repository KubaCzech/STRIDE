"""The dataset `rbf_drift`."""

import numpy as np
import pandas as pd
from sklearn.metrics.pairwise import rbf_kernel

from stride.validation import check_in_range

from .base import BaseDataset
from .utils import apply_sigmoid_drift, check_before_after

__all__ = ["RBFDriftDataset"]

# Four cluster centres in four dimensions, two per class.
_CENTERS_CLASS_0 = np.array([[0.2, 0.8, 0.2, 0.8], [0.8, 0.2, 0.8, 0.2]])
_CENTERS_CLASS_1 = np.array([[0.2, 0.2, 0.8, 0.8], [0.8, 0.8, 0.2, 0.2]])


class RBFDriftDataset(BaseDataset):
    """Stream of four Gaussian clusters in four dimensions whose classes swap at the drift.

    The samples lie around four fixed centres, two per class; the label of a sample is the class
    whose centres give the stronger RBF response. After the drift the centres of the two classes
    are exchanged, so the features keep their distribution and the labels change.

    The features are named `x1, ..., x4` and the labels `target`.

    Args:
        n_samples_before: Number of samples before the drift.
        n_samples_after: Number of samples after the drift.
        gamma: Width parameter of the RBF kernel that assigns the labels.
        noise: Share of labels that are flipped, between 0 and 1.
        cluster_std: Standard deviation of every cluster.
        random_seed: Seed of the stream.
        drift_width: Width of the transition in samples. Below 2 the drift is abrupt.
    """

    def __init__(
        self,
        n_samples_before: int = 2000,
        n_samples_after: int = 2000,
        gamma: float = 30.0,
        noise: float = 0.0,
        cluster_std: float = 0.05,
        random_seed: int = 42,
        drift_width: int = 1,
    ) -> None:
        self.n_samples_before = n_samples_before
        self.n_samples_after = n_samples_after
        self.gamma = gamma
        self.noise = noise
        self.cluster_std = cluster_std
        self.random_seed = random_seed
        self.drift_width = drift_width

    @property
    def name(self) -> str:
        """Key of the dataset in `DATASETS`."""
        return "rbf_drift"

    @property
    def display_name(self) -> str:
        """Name of the dataset as shown to a user."""
        return "RBF Drift"

    @staticmethod
    def _cluster_data(centers: np.ndarray, total_samples: int, std: float) -> np.ndarray:
        """Draw Gaussian clusters with the samples spread evenly over the centres."""
        base, remainder = divmod(total_samples, len(centers))
        blocks = [
            np.random.normal(loc=center, scale=std, size=(base + (1 if i < remainder else 0), len(center)))
            for i, center in enumerate(centers)
        ]
        return np.vstack(blocks)

    @staticmethod
    def _labels(X: np.ndarray, centers_0: np.ndarray, centers_1: np.ndarray, gamma: float) -> np.ndarray:
        """Assign the class whose centres give the stronger RBF response."""
        response_0 = np.max(rbf_kernel(X, centers_0, gamma=gamma), axis=1)
        response_1 = np.max(rbf_kernel(X, centers_1, gamma=gamma), axis=1)
        return (response_1 > response_0).astype(int)

    @staticmethod
    def _flip_labels(y: np.ndarray, ratio: float) -> np.ndarray:
        n_flip = int(ratio * len(y))
        if n_flip > 0:
            idx = np.random.choice(len(y), n_flip, replace=False)
            y[idx] = 1 - y[idx]
        return y

    def _concept(self, total_samples: int, centers_0: np.ndarray, centers_1: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Draw one concept for the whole length of the stream, in random order."""
        X = self._cluster_data(np.vstack([_CENTERS_CLASS_0, _CENTERS_CLASS_1]), total_samples, self.cluster_std)
        y = self._labels(X, centers_0, centers_1, self.gamma)
        order = np.random.permutation(total_samples)
        return X[order], y[order]

    def _generate(self) -> tuple[pd.DataFrame, pd.Series]:
        check_before_after(self.n_samples_before, self.n_samples_after, self.drift_width)
        check_in_range(self.noise, "noise", low=0, high=1)
        check_in_range(self.cluster_std, "cluster_std", low=0)
        check_in_range(self.gamma, "gamma", low=0, low_inclusive=False)

        np.random.seed(self.random_seed)
        total_samples = self.n_samples_before + self.n_samples_after

        X_before, y_before = self._concept(total_samples, _CENTERS_CLASS_0, _CENTERS_CLASS_1)
        X_after, y_after = self._concept(total_samples, _CENTERS_CLASS_1, _CENTERS_CLASS_0)
        y_before = self._flip_labels(y_before, self.noise)
        y_after = self._flip_labels(y_after, self.noise)

        X = apply_sigmoid_drift(X_before, X_after, self.n_samples_before, self.drift_width)
        y = apply_sigmoid_drift(y_before, y_after, self.n_samples_before, self.drift_width)

        feature_names = [f"x{i + 1}" for i in range(X.shape[1])]
        return pd.DataFrame(X, columns=feature_names), pd.Series(y, name="target")
