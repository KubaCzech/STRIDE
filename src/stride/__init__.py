"""
STRIDE: Explainable AI and Drift Detection Framework.

A comprehensive research framework for detecting, characterizing, and explaining
concept drift in machine learning pipelines.
"""

from . import common, datasets, drift, models, plotting, xai
from .exceptions import (
    ConfigurationError,
    DimensionalityError,
    DriftDetectionError,
    OptionalDependencyError,
    StrideError,
)

# Top-level convenient access to core estimators and analyzers
from .datasets import DriftBlender, FeatureMatcher, SemiSyntheticDriftDataset
from .drift import BinaryErrorDriftDescriptor
from .models import MODELS, BaseModel, MLPModel, RandomForestModel
from .xai import (
    ClusterBasedDriftDetector,
    DecisionBoundaryDriftAnalyzer,
    DescriptiveStatisticsDriftDetector,
    FeatureImportanceDriftAnalyzer,
)

__version__ = "0.4.0"

__all__ = [
    "__version__",
    # Subpackages
    "common",
    "datasets",
    "drift",
    "models",
    "plotting",
    "xai",
    # Datasets & Semi-Synthetic Drift
    "DriftBlender",
    "FeatureMatcher",
    "SemiSyntheticDriftDataset",
    # Core Analyzers
    "BinaryErrorDriftDescriptor",
    "ClusterBasedDriftDetector",
    "DecisionBoundaryDriftAnalyzer",
    "DescriptiveStatisticsDriftDetector",
    "FeatureImportanceDriftAnalyzer",
    # Models
    "BaseModel",
    "MLPModel",
    "RandomForestModel",
    "MODELS",
    # Exceptions
    "StrideError",
    "DriftDetectionError",
    "DimensionalityError",
    "ConfigurationError",
    "OptionalDependencyError",
]
