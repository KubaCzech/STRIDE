"""Real-world streams that ship with River."""

import itertools
from enum import Enum
from typing import Any

import numpy as np
import pandas as pd
from river import datasets

from stride.exceptions import ConfigurationError
from stride.validation import check_in_range

from .base import BaseDataset
from .utils import generate_river_data, generate_river_data_with_selection

__all__ = ["RiverDataset", "RiverDatasetType"]

_ELECTRICITY_FEATURES = ["nswprice", "nswdemand", "vicprice", "vicdemand", "transfer"]


class RiverDatasetType(Enum):
    """Names of the River datasets that `RiverDataset` knows."""

    ELECTRICITY = "Electricity"
    AIRLINES = "Airlines"
    BIKES = "Bikes"


class RiverDataset(BaseDataset):
    """A block of consecutive samples from a real-world dataset of River.

    Only `"Electricity"` (Elec2) is registered in `DATASETS`. River downloads the data on the first
    call of `generate`.

    Args:
        name: Name of the River dataset, a value of `RiverDatasetType`.
        size_of_block: Number of consecutive samples to read.
        starting_point: Index of the first sample. `None` or -1 draws it at random with
            `random_seed`; other values are moved into the range that leaves room for the block.
        random_seed: Seed for the random starting point.

    Raises:
        ConfigurationError: If `name` is not a known River dataset.
    """

    _fixed_arguments = ("name",)

    def __init__(
        self,
        name: str = RiverDatasetType.ELECTRICITY.value,
        size_of_block: int = 2000,
        starting_point: int | None = None,
        random_seed: int = 42,
    ) -> None:
        self.dataset_name = name
        if self.dataset_name == RiverDatasetType.ELECTRICITY.value:
            self.dataset: Any = datasets.Elec2()
        elif self.dataset_name == RiverDatasetType.AIRLINES.value:
            self.dataset = datasets.AirlinePassengers()
        elif self.dataset_name == RiverDatasetType.BIKES.value:
            self.dataset = datasets.Bikes()
        else:
            known = ", ".join(repr(member.value) for member in RiverDatasetType)
            raise ConfigurationError(f"Unsupported dataset name: {self.dataset_name!r}. Known names: {known}.")
        self.size_of_block = size_of_block
        self.starting_point = starting_point
        self.random_seed = random_seed

    @property
    def name(self) -> str:
        """Key of the dataset in `DATASETS`."""
        return f"{self.dataset_name.lower()}_drift"

    @property
    def display_name(self) -> str:
        """Name of the dataset as shown to a user."""
        return f"{self.dataset_name} Drift"

    def _generate(self) -> tuple[pd.DataFrame, pd.Series]:
        check_in_range(self.size_of_block, "size_of_block", low=1, integer=True)
        size_of_dataset = self.dataset.n_samples
        np.random.seed(self.random_seed)
        if self.starting_point is None or self.starting_point == -1:
            starting_point = np.random.randint(0, size_of_dataset - self.size_of_block)
        else:
            starting_point = max(0, min(self.starting_point, size_of_dataset - self.size_of_block))

        stream = itertools.islice(iter(self.dataset), starting_point, None)
        if self.dataset_name == RiverDatasetType.ELECTRICITY.value:
            return generate_river_data_with_selection(stream, self.size_of_block, _ELECTRICITY_FEATURES)
        return generate_river_data(stream, self.size_of_block)
