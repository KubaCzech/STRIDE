"""The dataset `sea_multi_window`."""

from ._multi_window import MultiWindowDataset
from .protree_data.river_generators import Sea

__all__ = ["SeaMultiWindowDataset"]


class SeaMultiWindowDataset(MultiWindowDataset):
    """Stream of the SEA generator: three features, the label is a threshold on the sum of two.

    The stream has `num_windows * window_length` samples and comes from the `Sea` generator of
    `protree`; the labels are named `target`.

    Args:
        num_windows: Number of windows to generate.
        window_length: Number of samples per window.
        drift_positions: Sample positions at which the concept changes. Without any, the generator
            places one drift at sample 500.
        drift_duration: Number of samples over which one concept replaces the other.
        random_seed: Seed of the generator.
    """

    @property
    def name(self) -> str:
        """Key of the dataset in `DATASETS`."""
        return "sea_multi_window"

    @property
    def display_name(self) -> str:
        """Name of the dataset as shown to a user."""
        return "SEA Multi-Window"

    def _make_generator(self, drift_position: list[int] | int) -> Sea:
        return Sea(drift_position=drift_position, drift_duration=self.drift_duration, seed=self.random_seed)
