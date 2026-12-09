"""
STRIDE: Explainable AI and Drift Detection Framework.

A comprehensive research framework for detecting, characterizing, and explaining
concept drift in machine learning pipelines.
"""

from . import base, common, datasets, drift, models, plotting, results, validation, xai
from .exceptions import (
    ConfigurationError,
    DataValidationError,
    DimensionalityError,
    DriftDetectionError,
    OptionalDependencyError,
    StrideError,
)

# Top-level convenient access to core estimators and analyzers
from .datasets import DriftBlender, FeatureMatcher, SemiSyntheticDriftDataset
from .drift import BinaryErrorDriftDescriptor
from .models import MODELS, BaseModel, MLPModel, RandomForestModel
from .results import DetectionResult, DriftDescription, Explanation
from .xai import (
    ClusterBasedDriftDetector,
    DecisionBoundaryDriftAnalyzer,
    DescriptiveStatisticsDetector,
    FeatureImportanceDriftAnalyzer,
    StatisticalTestsDetector,
)

__version__ = "0.4.0"

__all__ = [
    "__version__",
    # Subpackages
    "base",
    "common",
    "datasets",
    "drift",
    "models",
    "plotting",
    "results",
    "validation",
    "xai",
    # Datasets & Semi-Synthetic Drift
    "DriftBlender",
    "FeatureMatcher",
    "SemiSyntheticDriftDataset",
    # Core Analyzers
    "BinaryErrorDriftDescriptor",
    "ClusterBasedDriftDetector",
    "DecisionBoundaryDriftAnalyzer",
    "DescriptiveStatisticsDetector",
    "StatisticalTestsDetector",
    "FeatureImportanceDriftAnalyzer",
    # Results
    "DetectionResult",
    "DriftDescription",
    "Explanation",
    # Models
    "BaseModel",
    "MLPModel",
    "RandomForestModel",
    "MODELS",
    # Exceptions
    "StrideError",
    "DriftDetectionError",
    "DimensionalityError",
    "DataValidationError",
    "ConfigurationError",
    "OptionalDependencyError",
]
