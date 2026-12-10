"""A dataset that was uploaded as a CSV file and saved in a `DatasetRegistry`."""

from collections.abc import Sequence
from typing import Any

import pandas as pd

from stride.exceptions import DataValidationError

from .base import BaseDataset
from .dataset_registry import DatasetRegistry

__all__ = ["ImportedCSVDataset"]


class ImportedCSVDataset(BaseDataset):
    """A CSV file of a `DatasetRegistry`, read as a stream in the order of its rows.

    The dataset has two parameters, which start from the entry of the registry: `target_column`,
    the column with the labels, and `features`, the columns to keep (all others by default).

    Args:
        name: Name of the dataset in the registry.
        registry_info: Entry of the registry for the dataset.
        registry: Registry that stores the file.
    """

    def __init__(self, name: str, registry_info: dict, registry: DatasetRegistry) -> None:
        self._name = name
        self.registry_info = registry_info
        self.registry = registry
        self.target_column: str = registry_info.get("target_column", "target")
        self.features: Sequence[str] | None = registry_info.get("selected_features")

    @property
    def name(self) -> str:
        """Key of the dataset in `DATASETS`."""
        return self._name

    @property
    def display_name(self) -> str:
        """Name of the dataset as shown to a user."""
        return f"{self._name} (Imported)"

    @classmethod
    def _param_names(cls) -> list[str]:
        return ["target_column", "features"]

    @classmethod
    def default_params(cls) -> dict[str, Any]:
        """Return the parameters of an imported dataset with their defaults."""
        return {"target_column": "target", "features": None}

    def _generate(self) -> tuple[pd.DataFrame, pd.Series]:
        file_path = self.registry.get_dataset_path(self._name)
        if not file_path:
            raise FileNotFoundError(f"File for dataset {self._name} not found.")

        df = pd.read_csv(file_path)
        if self.target_column not in df.columns:
            raise DataValidationError(f"Target column '{self.target_column}' not found in dataset")

        y = df[self.target_column]
        if self.features:
            # Names that the file does not have, and the target itself, are left out.
            kept = [feature for feature in self.features if feature in df.columns and feature != self.target_column]
            X = df[kept]
        else:
            X = df.drop(columns=[self.target_column])
        return X, y
