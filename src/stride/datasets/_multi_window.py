"""Base of the streams that are built from the generators of `protree` and can hold several drifts."""

from abc import abstractmethod
from collections.abc import Sequence
from typing import Any

import pandas as pd

from stride.exceptions import ConfigurationError
from stride.validation import check_in_range

from .base import BaseDataset
from .utils import feature_frame

__all__ = ["MultiWindowDataset"]

_DEFAULT_DRIFT_POSITION = 500


class MultiWindowDataset(BaseDataset):
    """A stream of `num_windows * window_length` samples whose concept changes at given positions.

    A window is only the unit in which the length of the stream is given; the stream itself is one
    sequence of samples.

    A subclass implements `name` and `_make_generator`, and adds the parameters of its generator to
    the constructor.

    Args:
        num_windows: Number of windows to generate.
        window_length: Number of samples per window.
        drift_positions: Sample positions at which the concept changes. Without any, the generator
            of `protree` places one drift at sample 500.
        drift_duration: Number of samples over which one concept replaces the other.
        random_seed: Seed of the generator.
    """

    def __init__(
        self,
        num_windows: int = 100,
        window_length: int = 1000,
        drift_positions: Sequence[int] | None = None,
        drift_duration: int = 1,
        random_seed: int = 42,
    ) -> None:
        self.num_windows = num_windows
        self.window_length = window_length
        self.drift_positions = drift_positions
        self.drift_duration = drift_duration
        self.random_seed = random_seed

    @abstractmethod
    def _make_generator(self, drift_position: Sequence[int] | int) -> Any:
        """Build the generator of `protree` for the drift positions and the parameters of the object."""

    def _drift_positions(self) -> list[int]:
        positions = self.drift_positions
        if positions is None:
            return []
        if isinstance(positions, (str, bytes)) or not isinstance(positions, Sequence):
            raise ConfigurationError(
                f"drift_positions must be a sequence of sample positions such as [28000, 52000]; got {positions!r}."
            )
        for position in positions:
            check_in_range(position, "a drift position", low=0, integer=True)
        return list(positions)

    def _generate(self) -> tuple[pd.DataFrame, pd.Series]:
        check_in_range(self.num_windows, "num_windows", low=1, integer=True)
        check_in_range(self.window_length, "window_length", low=1, integer=True)
        check_in_range(self.drift_duration, "drift_duration", low=0, integer=True)
        positions = self._drift_positions()
        generator = self._make_generator(positions if positions else _DEFAULT_DRIFT_POSITION)

        all_x: list[dict] = []
        all_y: list = []
        for _ in range(self.num_windows):
            x_block, y_block = zip(*generator.take(self.window_length))
            all_x.extend(x_block)
            all_y.extend(y_block)

        return feature_frame(all_x), pd.Series(all_y, name="target")
