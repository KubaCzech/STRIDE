"""The dataset `random_tree_multi_window`."""

from collections.abc import Sequence

from ._multi_window import MultiWindowDataset
from .protree_data.stream_generators import RandomTree

__all__ = ["RandomTreeMultiWindowDataset"]


class RandomTreeMultiWindowDataset(MultiWindowDataset):
    """Stream labelled by a random decision tree on the informative features.

    At every drift the two classes swap.

    The stream has `num_windows * window_length` samples and comes from the `RandomTree` generator of
    `protree`; the labels are named `target`.

    Args:
        num_windows: Number of windows to generate.
        window_length: Number of samples per window.
        drift_positions: Sample positions at which the concept changes. Without any, the generator
            places one drift at sample 500.
        drift_duration: Number of samples over which one concept replaces the other.
        n_informative: Number of informative features.
        n_redundant: Number of redundant features.
        random_seed: Seed of the generator.
    """

    def __init__(
        self,
        num_windows: int = 100,
        window_length: int = 1000,
        drift_positions: Sequence[int] | None = None,
        drift_duration: int = 1,
        n_informative: int = 4,
        n_redundant: int = 2,
        random_seed: int = 42,
    ) -> None:
        super().__init__(num_windows, window_length, drift_positions, drift_duration, random_seed)
        self.n_informative = n_informative
        self.n_redundant = n_redundant

    @property
    def name(self) -> str:
        """Key of the dataset in `DATASETS`."""
        return "random_tree_multi_window"

    @property
    def display_name(self) -> str:
        """Name of the dataset as shown to a user."""
        return "Random Tree Multi-Window"

    def _make_generator(self, drift_position: list[int] | int) -> RandomTree:
        return RandomTree(
            drift_position=drift_position,
            drift_duration=self.drift_duration,
            seed=self.random_seed,
            n_informative=self.n_informative,
            n_redundant=self.n_redundant,
        )
