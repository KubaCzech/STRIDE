"""The dataset `sine_multi_window`."""

from collections.abc import Sequence

from ._multi_window import MultiWindowDataset
from .protree_data.stream_generators import Sine

__all__ = ["SineMultiWindowDataset"]


class SineMultiWindowDataset(MultiWindowDataset):
    """Stream with six features, four of them sine curves of one hidden value and two of them noise.

    The label tells whether one informative feature exceeds the other; at every drift another pair
    of the four sine features becomes informative.

    The stream has `num_windows * window_length` samples and comes from the `Sine` generator of
    `protree`; the labels are named `target`.

    Args:
        num_windows: Number of windows to generate.
        window_length: Number of samples per window.
        drift_positions: Sample positions at which the concept changes. Without any, the generator
            places one drift at sample 500.
        drift_duration: Number of samples over which one concept replaces the other.
        informative_attr_0: Index (0 to 3) of the first informative feature at the start.
        informative_attr_1: Index (0 to 3) of the second informative feature at the start.
        random_seed: Seed of the generator.
    """

    def __init__(
        self,
        num_windows: int = 100,
        window_length: int = 1000,
        drift_positions: Sequence[int] | None = None,
        drift_duration: int = 1,
        informative_attr_0: int = 3,
        informative_attr_1: int = 2,
        random_seed: int = 42,
    ) -> None:
        super().__init__(num_windows, window_length, drift_positions, drift_duration, random_seed)
        self.informative_attr_0 = informative_attr_0
        self.informative_attr_1 = informative_attr_1

    @property
    def name(self) -> str:
        """Key of the dataset in `DATASETS`."""
        return "sine_multi_window"

    @property
    def display_name(self) -> str:
        """Name of the dataset as shown to a user."""
        return "Sine Multi-Window"

    def _make_generator(self, drift_position: list[int] | int) -> Sine:
        return Sine(
            drift_position=drift_position,
            drift_duration=self.drift_duration,
            seed=self.random_seed,
            informative_attrs=(self.informative_attr_0, self.informative_attr_1),
        )
