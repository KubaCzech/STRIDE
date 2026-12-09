"""The dataset `sea_drift`."""

import itertools
from collections.abc import Iterable
from typing import Any

import pandas as pd
from river.datasets import synth

from stride.validation import check_in_range

from .base import BaseDataset
from .utils import check_before_after, generate_river_data

__all__ = ["SeaDriftDataset"]

_ABRUPT_BELOW = 5


class SeaDriftDataset(BaseDataset):
    """Stream of the SEA generator of River that drifts from variant 0 to variant 3.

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
        random_seed: Seed of both concepts.
        n_features: Number of the three SEA features to keep, counted from the first.
        drift_width: Width of the transition in samples. Below 5 the drift is abrupt.
    """

    def __init__(
        self,
        n_samples_before: int = 1000,
        n_samples_after: int = 1000,
        random_seed: int = 42,
        n_features: int = 3,
        drift_width: int = 1,
    ) -> None:
        self.n_samples_before = n_samples_before
        self.n_samples_after = n_samples_after
        self.random_seed = random_seed
        self.n_features = n_features
        self.drift_width = drift_width

    @property
    def name(self) -> str:
        """Key of the dataset in `DATASETS`."""
        return "sea_drift"

    @property
    def display_name(self) -> str:
        """Name of the dataset as shown to a user."""
        return "SEA Drift"

    def _generate(self) -> tuple[pd.DataFrame, pd.Series]:
        check_before_after(self.n_samples_before, self.n_samples_after, self.drift_width)
        check_in_range(self.n_features, "n_features", low=1, high=3, integer=True)

        if self.drift_width < _ABRUPT_BELOW:
            # River's ConceptDriftStream overflows for small widths, so the two concepts are chained.
            stream: Iterable[Any] = itertools.chain(
                itertools.islice(synth.SEA(seed=self.random_seed, variant=0), self.n_samples_before),
                itertools.islice(synth.SEA(seed=self.random_seed, variant=3), self.n_samples_after),
            )
        else:
            stream = synth.ConceptDriftStream(
                stream=synth.SEA(seed=self.random_seed, variant=0),
                drift_stream=synth.SEA(seed=self.random_seed, variant=3),
                position=self.n_samples_before,
                width=self.drift_width,
                seed=self.random_seed,
            )
        return generate_river_data(stream, self.n_samples_before + self.n_samples_after, n_features=self.n_features)
