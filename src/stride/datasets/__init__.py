"""Data streams: synthetic generators with drift, river datasets, saved files and blends of two concepts.

Every dataset is a `BaseDataset`; `DATASETS` holds one instance of each under its name.
"""

from stride.exceptions import ConfigurationError

from ._multi_window import MultiWindowDataset
from .base import BaseDataset
from .benchmarks import get_sample_wine_quality_data
from .dataset_registry import DATA_DIR_VARIABLE, DatasetRegistry, default_data_dir
from .drift_blending import DriftBlender, DriftBlendResult, DriftSchedule
from .feature_matching import FeatureAlignmentResult, FeatureMatcher
from .hyperplane_drift import HyperplaneDriftDataset
from .imported_dataset import ImportedCSVDataset
from .linear_weight_inversion_drift import LinearWeightInversionDriftDataset
from .mixed_multi_window import MixedMultiWindowDataset
from .plane_multi_window import PlaneMultiWindowDataset
from .random_tree_multi_window import RandomTreeMultiWindowDataset
from .rbf_drift import RBFDriftDataset
from .rbf_multi_window import RbfMultiWindowDataset
from .river_dataset import RiverDataset, RiverDatasetType
from .sea_drift import SeaDriftDataset
from .sea_multi_window import SeaMultiWindowDataset
from .semi_synthetic import SemiSyntheticDriftDataset
from .sine_multi_window import SineMultiWindowDataset
from .stagger_multi_window import StaggerMultiWindowDataset


def load_datasets() -> dict[str, BaseDataset]:
    """Build the registry: the datasets of STRIDE with their default parameters and the saved ones.

    The saved datasets (uploaded files and semi-synthetic streams) are read from the default
    `DatasetRegistry`, whose directory is `default_data_dir()`.

    Returns:
        Mapping from dataset name to dataset.
    """
    base_datasets = [
        SeaDriftDataset(),
        HyperplaneDriftDataset(),
        LinearWeightInversionDriftDataset(),
        RBFDriftDataset(),
        RbfMultiWindowDataset(),
        SineMultiWindowDataset(),
        MixedMultiWindowDataset(),
        PlaneMultiWindowDataset(),
        RandomTreeMultiWindowDataset(),
        SeaMultiWindowDataset(),
        StaggerMultiWindowDataset(),
        RiverDataset(RiverDatasetType.ELECTRICITY.value),
    ]

    datasets_dict: dict[str, BaseDataset] = {d.name: d for d in base_datasets}

    registry = DatasetRegistry()
    for name, info in registry.list_datasets().items():
        if info.get("type") == "semi_synthetic":
            datasets_dict[name] = SemiSyntheticDriftDataset.from_registry_info(name, info, registry)
        else:
            datasets_dict[name] = ImportedCSVDataset(name, info, registry)

    return datasets_dict


DATASETS = load_datasets()
"""One instance of every dataset by its key: the built-in generators and the datasets saved with `DatasetRegistry`."""


def reload_datasets() -> None:
    """Rebuild the registry `DATASETS` in place, for example after a dataset was saved."""
    new_datasets = load_datasets()
    DATASETS.clear()
    DATASETS.update(new_datasets)


def get_dataset(name: str) -> BaseDataset:
    """Return the registered dataset of a name.

    Args:
        name: Name of the dataset, a key of `DATASETS`.

    Returns:
        The registered dataset. It is shared: pass other parameters to `generate`, or build an
        object of the class, instead of changing it.

    Raises:
        ConfigurationError: If no dataset of that name is registered.
    """
    if name not in DATASETS:
        raise ConfigurationError(f"Unknown dataset {name!r}. Registered datasets: {', '.join(DATASETS)}.")
    return DATASETS[name]


def get_all_datasets() -> list[BaseDataset]:
    """Return the registered datasets in the order of the registry."""
    return list(DATASETS.values())


__all__ = [
    "BaseDataset",
    "MultiWindowDataset",
    "DATA_DIR_VARIABLE",
    "DatasetRegistry",
    "default_data_dir",
    "ImportedCSVDataset",
    "SeaDriftDataset",
    "HyperplaneDriftDataset",
    "LinearWeightInversionDriftDataset",
    "RBFDriftDataset",
    "RbfMultiWindowDataset",
    "SineMultiWindowDataset",
    "MixedMultiWindowDataset",
    "PlaneMultiWindowDataset",
    "RandomTreeMultiWindowDataset",
    "SeaMultiWindowDataset",
    "StaggerMultiWindowDataset",
    "RiverDataset",
    "RiverDatasetType",
    "FeatureMatcher",
    "FeatureAlignmentResult",
    "DriftBlender",
    "DriftBlendResult",
    "DriftSchedule",
    "SemiSyntheticDriftDataset",
    "get_sample_wine_quality_data",
    "DATASETS",
    "load_datasets",
    "reload_datasets",
    "get_dataset",
    "get_all_datasets",
]
