"""
STRIDE: Explainable AI and Drift Detection Framework.

A comprehensive research framework for detecting, characterizing, and explaining
concept drift in machine learning pipelines.
"""

from . import (
    base,
    boundary,
    clustering,
    common,
    datasets,
    drift,
    importance,
    models,
    plotting,
    recurrence,
    results,
    stats,
    validation,
)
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
from .drift import ErrorRateDriftDescriptor
from .models import MODELS, BaseModel, MLPModel, RandomForestModel
from .results import DetectionResult, DriftDescription, Explanation
from .boundary import DecisionBoundaryExplainer
from .clustering import ClusterDriftDetector
from .importance import FeatureImportanceExplainer
from .recurrence import RecurringConceptAnalyzer
from .stats import DescriptiveStatisticsDetector, StatisticalTestsDetector

__version__ = "0.4.0"

__all__ = [
    "__version__",
    # Subpackages
    "base",
    "boundary",
    "clustering",
    "common",
    "datasets",
    "drift",
    "importance",
    "models",
    "plotting",
    "recurrence",
    "results",
    "stats",
    "validation",
    # Datasets & Semi-Synthetic Drift
    "DriftBlender",
    "FeatureMatcher",
    "SemiSyntheticDriftDataset",
    # Core Analyzers
    "ErrorRateDriftDescriptor",
    "ClusterDriftDetector",
    "DecisionBoundaryExplainer",
    "DescriptiveStatisticsDetector",
    "StatisticalTestsDetector",
    "FeatureImportanceExplainer",
    "RecurringConceptAnalyzer",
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
