"""The dataset `hyperplane_drift`."""

import itertools
from collections.abc import Iterable
from typing import Any

import pandas as pd
from river.datasets import synth

from stride.exceptions import ConfigurationError
from stride.validation import check_in_range

from .base import BaseDataset
from .utils import check_before_after, generate_river_data

__all__ = ["HyperplaneDriftDataset"]

_ABRUPT_BELOW = 50


class HyperplaneDriftDataset(BaseDataset):
    """Stream of the Hyperplane generator of River with one drift between two of its concepts.

    Both concepts are generated with the same seed. For an abrupt drift the stream after the drift
    therefore starts from the same feature sequence: the first `n_samples_after` samples after the
    drift have exactly the features of the first samples of the stream and only their labels
    differ. This is intended and isolates concept drift (identical inputs, changed decision
    boundary). To compare two independent feature samples, use windows of at most
    `n_samples_before / 2` samples on each side of the drift.

    The features are named `X1, X2, ...` and the labels `Y`.

    Args:
        n_samples_before: Number of samples before the drift.
        n_samples_after: Number of samples after the drift.
        n_features: Number of features; at least 2.
        n_drift_features: Number of features whose weight changes; between 2 and `n_features`.
        noise_percentage: Share of flipped labels before the drift.
        drift_noise_percentage: Share of flipped labels after the drift.
        mag_change: How much the weights of the drifting features change with every sample after
            the drift (the `mag_change` of River's Hyperplane); 0 keeps the weights of the first concept.
        drift_width: Width of the transition in samples. Below 50 the drift is abrupt.
        random_seed: Seed of both concepts.
    """

    def __init__(
        self,
        n_samples_before: int = 1000,
        n_samples_after: int = 1000,
        n_features: int = 2,
        n_drift_features: int = 2,
        noise_percentage: float = 0.05,
        drift_noise_percentage: float = 0.1,
        mag_change: float = 0.2,
        drift_width: int = 1,
        random_seed: int = 42,
    ) -> None:
        self.n_samples_before = n_samples_before
        self.n_samples_after = n_samples_after
        self.n_features = n_features
        self.n_drift_features = n_drift_features
        self.noise_percentage = noise_percentage
        self.drift_noise_percentage = drift_noise_percentage
        self.mag_change = mag_change
        self.drift_width = drift_width
        self.random_seed = random_seed

    @property
    def name(self) -> str:
        """Key of the dataset in `DATASETS`."""
        return "hyperplane_drift"

    @property
    def display_name(self) -> str:
        """Name of the dataset as shown to a user."""
        return "Hyperplane Drift"

    def _generate(self) -> tuple[pd.DataFrame, pd.Series]:
        check_before_after(self.n_samples_before, self.n_samples_after, self.drift_width)
        check_in_range(self.n_features, "n_features", low=2, integer=True)
        check_in_range(self.n_drift_features, "n_drift_features", low=2, integer=True)
        if self.n_drift_features > self.n_features:
            raise ConfigurationError(
                f"n_drift_features cannot exceed n_features; got {self.n_drift_features} and {self.n_features}."
            )

        before = synth.Hyperplane(
            n_features=self.n_features,
            n_drift_features=self.n_drift_features,
            seed=self.random_seed,
            noise_percentage=self.noise_percentage,
        )
        after = synth.Hyperplane(
            n_features=self.n_features,
            n_drift_features=self.n_drift_features,
            seed=self.random_seed,
            mag_change=self.mag_change,
            noise_percentage=self.drift_noise_percentage,
        )
        if self.drift_width < _ABRUPT_BELOW:
            # River's ConceptDriftStream overflows for small widths (its sigmoid is
            # 1 / (1 + exp(-4 * (i - position) / width))), so the two concepts are chained.
            stream: Iterable[Any] = itertools.chain(
                itertools.islice(before, self.n_samples_before), itertools.islice(after, self.n_samples_after)
            )
        else:
            stream = synth.ConceptDriftStream(
                stream=before,
                drift_stream=after,
                position=self.n_samples_before,
                width=self.drift_width,
                seed=self.random_seed,
            )
        return generate_river_data(stream, self.n_samples_before + self.n_samples_after, self.n_features)
