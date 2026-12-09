"""Classifier model wrappers compatible with Scikit-learn estimator interface."""

from .base import BaseModel
from .mlp import MLPModel
from .online import build_online_estimator
from .random_forest import RandomForestModel

MODELS: dict[str, type[BaseModel]] = {"mlp": MLPModel, "random_forest": RandomForestModel}

__all__ = ["BaseModel", "MLPModel", "RandomForestModel", "MODELS", "build_online_estimator"]
