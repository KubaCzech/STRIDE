"""STRIDE: Explainable AI and Drift Detection Framework.

A comprehensive research framework for detecting, characterizing, and explaining
concept drift in machine learning pipelines.
"""

import logging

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
from .boundary import DecisionBoundaryExplainer
from .clustering import ClusterDriftDetector

# Top-level convenient access to core estimators and analyzers
from .datasets import DriftBlender, FeatureMatcher, SemiSyntheticDriftDataset
from .drift import ErrorRateDriftDescriptor
from .exceptions import (
    ConfigurationError,
    DataValidationError,
    DimensionalityError,
    DriftDetectionError,
    OptionalDependencyError,
    StrideError,
)
from .importance import FeatureImportanceExplainer
from .models import MODELS, BaseModel, MLPModel, RandomForestModel
from .recurrence import RecurringConceptAnalyzer
from .results import DetectionResult, DriftDescription, Explanation
from .stats import DescriptiveStatisticsDetector, StatisticalTestsDetector

__version__ = "0.4.0"

# The library reports through `logging` and stays silent until the application configures it.
logging.getLogger(__name__).addHandler(logging.NullHandler())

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
