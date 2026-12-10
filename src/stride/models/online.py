"""Estimators that learn one sample at a time, built from the model wrappers."""

from collections.abc import Mapping
from typing import Any

__all__ = ["build_online_estimator"]


def build_online_estimator(model_class: type, model_params: Mapping[str, Any] | None = None) -> tuple[Any, bool]:
    """Build the estimator of a model wrapper that learns one sample at a time.

    Test-then-train evaluation (`stride.drift.generate_error_stream`) needs `partial_fit`. A
    scikit-learn pipeline has none, so a model that standardizes its features (the default of
    `MLPModel`) is built without the scaling step.

    Args:
        model_class: Model wrapper class, for example `MLPModel`.
        model_params: Parameters of the wrapper.

    Returns:
        Tuple of the estimator, or None when the model cannot learn incrementally, and a flag
        saying whether the scaling step was left out.
    """
    params = dict(model_params or {})
    wrapper = model_class(**params)
    estimator = wrapper.get_model()
    if hasattr(estimator, "partial_fit"):
        return estimator, False
    if getattr(wrapper, "scale_features", False):
        estimator = model_class(**{**params, "scale_features": False}).get_model()
        if hasattr(estimator, "partial_fit"):
            return estimator, True
    return None, False
