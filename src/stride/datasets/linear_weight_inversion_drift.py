"""The dataset `linear_weight_inversion_drift`."""

import numpy as np
import pandas as pd

from stride.exceptions import ConfigurationError
from stride.validation import check_in_range

from .base import BaseDataset
from .utils import apply_sigmoid_drift, check_before_after

__all__ = ["LinearWeightInversionDriftDataset"]


class LinearWeightInversionDriftDataset(BaseDataset):
    """Stream with stable features whose label is a linear score, with some weights inverted by the drift.

    All features are uniform on `[0, 1]` for the whole stream, so the features do not drift. The
    label tells whether a noisy weighted sum of the features lies above its median. Before the
    drift every weight is 1; after it the weights of the first `n_drift_features` features are -1.
    The features of equal weight magnitude make the drift a pure change of the concept.

    The features are named `X1, X2, ...` and the labels `Y`.

    Args:
        n_samples_before: Number of samples before the drift.
        n_samples_after: Number of samples after the drift.
        n_features: Number of features.
        n_drift_features: Number of features whose weight is inverted; between 1 and `n_features`.
        random_seed: Seed of the stream.
        drift_width: Width of the transition in samples. Below 2 the drift is abrupt.
    """

    def __init__(
        self,
        n_samples_before: int = 1000,
        n_samples_after: int = 1000,
        n_features: int = 11,
        n_drift_features: int = 5,
        random_seed: int = 42,
        drift_width: int = 1,
    ) -> None:
        self.n_samples_before = n_samples_before
        self.n_samples_after = n_samples_after
        self.n_features = n_features
        self.n_drift_features = n_drift_features
        self.random_seed = random_seed
        self.drift_width = drift_width

    @property
    def name(self) -> str:
        """Key of the dataset in `DATASETS`."""
        return "linear_weight_inversion_drift"

    @property
    def display_name(self) -> str:
        """Name of the dataset as shown to a user."""
        return "Linear Weight Inversion Drift"

    def _generate(self) -> tuple[pd.DataFrame, pd.Series]:
        check_before_after(self.n_samples_before, self.n_samples_after, self.drift_width)
        check_in_range(self.n_features, "n_features", low=1, integer=True)
        check_in_range(self.n_drift_features, "n_drift_features", low=0, integer=True)
        if self.n_drift_features > self.n_features:
            raise ConfigurationError(
                f"n_drift_features cannot exceed n_features; got {self.n_drift_features} and {self.n_features}."
            )
        if self.n_drift_features == 0:
            raise ConfigurationError("n_drift_features must be greater than 0 to observe drift.")

        np.random.seed(self.random_seed)
        total_samples = self.n_samples_before + self.n_samples_after
        n_stable = self.n_features - self.n_drift_features

        X = np.random.uniform(0, 1, (total_samples, self.n_features))
        weights_before = np.concatenate([np.full(self.n_drift_features, 1.0), np.full(n_stable, 1.0)])
        weights_after = np.concatenate([np.full(self.n_drift_features, -1.0), np.full(n_stable, 1.0)])

        # Both concepts label every sample; the drift decides which label a sample keeps.
        scores_before = X @ weights_before + np.random.normal(0, 0.1, total_samples)
        y_before = (scores_before > np.median(scores_before)).astype(int)
        scores_after = X @ weights_after + np.random.normal(0, 0.1, total_samples)
        y_after = (scores_after > np.median(scores_after)).astype(int)
        y = apply_sigmoid_drift(y_before, y_after, self.n_samples_before, self.drift_width)

        feature_names = [f"X{i + 1}" for i in range(self.n_features)]
        return pd.DataFrame(X, columns=feature_names), pd.Series(y, name="Y")
