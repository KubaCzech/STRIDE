"""The dataset `rbf_multi_window`."""

from collections.abc import Sequence

from ._multi_window import MultiWindowDataset
from .protree_data.river_generators import Rbf

__all__ = ["RbfMultiWindowDataset"]


class RbfMultiWindowDataset(MultiWindowDataset):
    """Stream of the random RBF generator: samples around centroids, each centroid with a class.

    The stream has `num_windows * window_length` samples and comes from the `Rbf` generator of
    `protree`; the labels are named `target`.

    Args:
        num_windows: Number of windows to generate.
        window_length: Number of samples per window.
        drift_positions: Sample positions at which the concept changes. Without any, the generator
            places one drift at sample 500.
        drift_duration: Number of samples over which one concept replaces the other.
        n_informative: Number of features.
        n_centroids: Number of centroids.
        random_seed: Seed of the generator.
    """

    def __init__(
        self,
        num_windows: int = 100,
        window_length: int = 1000,
        drift_positions: Sequence[int] | None = None,
        drift_duration: int = 1,
        n_informative: int = 5,
        n_centroids: int = 11,
        random_seed: int = 42,
    ) -> None:
        super().__init__(num_windows, window_length, drift_positions, drift_duration, random_seed)
        self.n_informative = n_informative
        self.n_centroids = n_centroids

    @property
    def name(self) -> str:
        """Key of the dataset in `DATASETS`."""
        return "rbf_multi_window"

    @property
    def display_name(self) -> str:
        """Name of the dataset as shown to a user."""
        return "RBF Multi-Window"

    def _make_generator(self, drift_position: list[int] | int) -> Rbf:
        return Rbf(
            drift_position=drift_position,
            drift_duration=self.drift_duration,
            seed=self.random_seed,
            n_informative=self.n_informative,
            n_centroids=self.n_centroids,
        )
