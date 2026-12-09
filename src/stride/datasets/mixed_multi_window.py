"""The dataset `mixed_multi_window`."""

from collections.abc import Sequence
from typing import Literal, cast

from ._multi_window import MultiWindowDataset
from .protree_data.river_generators import Mixed

__all__ = ["MixedMultiWindowDataset"]


class MixedMultiWindowDataset(MultiWindowDataset):
    """Stream of the Mixed generator: two boolean and two numeric features.

    The stream has `num_windows * window_length` samples and comes from the `Mixed` generator of
    `protree`; the labels are named `target`.

    Args:
        num_windows: Number of windows to generate.
        window_length: Number of samples per window.
        drift_positions: Sample positions at which the concept changes. Without any, the generator
            places one drift at sample 500.
        drift_duration: Number of samples over which one concept replaces the other.
        classification_function: Labelling function at the start, 0 or 1; other values are taken modulo 2.
        random_seed: Seed of the generator.
    """

    def __init__(
        self,
        num_windows: int = 100,
        window_length: int = 1000,
        drift_positions: Sequence[int] | None = None,
        drift_duration: int = 1,
        classification_function: int = 1,
        random_seed: int = 42,
    ) -> None:
        super().__init__(num_windows, window_length, drift_positions, drift_duration, random_seed)
        self.classification_function = classification_function

    @property
    def name(self) -> str:
        """Key of the dataset in `DATASETS`."""
        return "mixed_multi_window"

    @property
    def display_name(self) -> str:
        """Name of the dataset as shown to a user."""
        return "Mixed Multi-Window"

    def _make_generator(self, drift_position: list[int] | int) -> Mixed:
        return Mixed(
            drift_position=drift_position,
            drift_duration=self.drift_duration,
            seed=self.random_seed,
            classification_function=cast(Literal[0, 1], self.classification_function % 2),
        )
