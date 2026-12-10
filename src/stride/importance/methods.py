"""Feature importance of a fitted classifier by permutation, SHAP or LIME."""

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from sklearn.inspection import permutation_importance

from stride.exceptions import OptionalDependencyError
from stride.validation import check_option

from .base import FeatureImportanceMethod

__all__ = ["ImportanceScores", "calculate_feature_importance"]


@dataclass(frozen=True, eq=False)
class ImportanceScores:
    """Importance of every feature for one fitted classifier.

    Attributes:
        method: Label of the method: `PFI`, `SHAP` or `LIME`.
        feature_names: Names of the features, in the order of the scores.
        mean: Mean importance of every feature.
        std: Standard deviation of the importance of every feature.
        scores: The single scores behind the mean, of shape `(n_features, n_scores)`: one column
            per permutation (PFI) or per explained sample (SHAP, LIME).
    """

    method: str
    feature_names: list[str]
    mean: np.ndarray
    std: np.ndarray
    scores: np.ndarray

    def to_frame(self) -> pd.DataFrame:
        """Return the scores as a table.

        Returns:
            Data frame with the columns `feature`, `importance` and `std`, in the order of the features.
        """
        return pd.DataFrame({"feature": self.feature_names, "importance": self.mean, "std": self.std})

    def select(self, keep: Sequence[int]) -> "ImportanceScores":
        """Return the scores of some of the features.

        Args:
            keep: Positions of the features to keep.

        Returns:
            New scores with the chosen features, in the given order.
        """
        keep = list(keep)
        return ImportanceScores(
            self.method, [self.feature_names[i] for i in keep], self.mean[keep], self.std[keep], self.scores[keep]
        )


def calculate_feature_importance(
    model: Any,
    X: Any,
    y: Any,
    method: str = "permutation",
    feature_names: Sequence[str] | None = None,
    n_repeats: int = 30,
    random_state: int | None = 42,
) -> ImportanceScores:
    """Measure how much a fitted classifier relies on every feature.

    Args:
        model: Fitted classifier. SHAP and LIME need `predict_proba`.
        X: Features of shape `(n_samples, n_features)`.
        y: Labels of the samples.
        method: `"permutation"` (drop of the score when a feature is shuffled), `"shap"` (mean
            absolute SHAP value of at most 500 samples) or `"lime"` (mean absolute LIME weight of at
            most 100 samples).
        feature_names: Names of the features. By default the columns of `X` when it is a data
            frame, `x0, x1, ...` otherwise.
        n_repeats: Number of permutations per feature; used by `"permutation"` only.
        random_state: Seed of the permutations and of the choice of the explained samples.

    Returns:
        The scores of the features.

    Raises:
        ConfigurationError: If `method` is not one of the three names.
        OptionalDependencyError: If `shap` or `lime` is asked for and not installed.
    """
    check_option(method, FeatureImportanceMethod.all_available(), "method")
    if feature_names is None:
        if isinstance(X, pd.DataFrame):
            feature_names = [str(column) for column in X.columns]
        else:
            feature_names = [f"x{i}" for i in range(np.asarray(X).shape[1])]
    feature_names = list(feature_names)

    X_arr = np.asarray(X)
    y_arr = np.asarray(y) if y is not None else None

    if method == FeatureImportanceMethod.PFI:
        return _calculate_pfi(model, X_arr, y_arr, feature_names, n_repeats, random_state)
    if method == FeatureImportanceMethod.SHAP:
        return _calculate_shap(model, X_arr, feature_names, random_state)
    return _calculate_lime(model, X_arr, y_arr, feature_names, random_state)


def _calculate_pfi(
    model: Any, X: np.ndarray, y: np.ndarray | None, feature_names: list[str], n_repeats: int, random_state: int | None
) -> ImportanceScores:
    """Calculate the permutation feature importance."""
    result = permutation_importance(model, X, y, n_repeats=n_repeats, random_state=random_state, n_jobs=-1)
    return ImportanceScores("PFI", feature_names, result.importances_mean, result.importances_std, result.importances)


def _calculate_shap(model: Any, X: np.ndarray, feature_names: list[str], random_state: int | None) -> ImportanceScores:
    """Calculate the mean absolute SHAP values with a kernel explainer."""
    try:
        import shap
    except ImportError as err:
        raise OptionalDependencyError(
            package_name="shap",
            feature_name="SHAP feature importance",
            extra_name="xai",
        ) from err

    # A sample keeps the kernel explainer affordable on large windows.
    background = shap.sample(X, min(100, len(X)))
    explainer = shap.KernelExplainer(model.predict_proba, background)

    rng = np.random.RandomState(random_state)
    X_sample = X[rng.choice(len(X), min(500, len(X)), replace=False)]
    shap_values = explainer.shap_values(X_sample)

    # The explainer returns a list or a third axis with one entry per class: the positive class is
    # taken for two classes and the mean absolute value over the classes for more.
    if isinstance(shap_values, list):
        if len(shap_values) == 2:
            shap_values = shap_values[1]
        elif len(shap_values) == 1:
            shap_values = shap_values[0]
        else:
            shap_values = np.mean([np.abs(values) for values in shap_values], axis=0)
    if shap_values.ndim == 3:
        if shap_values.shape[2] == 2:
            shap_values = shap_values[:, :, 1]
        elif shap_values.shape[2] == 1:
            shap_values = shap_values[:, :, 0]
        else:
            shap_values = np.mean(np.abs(shap_values), axis=2)
    if shap_values.ndim == 1:
        shap_values = shap_values.reshape(-1, 1)

    absolute = np.abs(shap_values)
    mean = np.atleast_1d(np.mean(absolute, axis=0)).flatten()
    std = np.atleast_1d(np.std(absolute, axis=0)).flatten()
    scores = absolute.T if absolute.shape[1] == len(feature_names) else absolute
    return ImportanceScores("SHAP", feature_names, mean, std, scores)


def _calculate_lime(
    model: Any, X: np.ndarray, y: np.ndarray | None, feature_names: list[str], random_state: int | None
) -> ImportanceScores:
    """Calculate the mean absolute LIME weights."""
    try:
        from lime.lime_tabular import LimeTabularExplainer
    except ImportError as err:
        raise OptionalDependencyError(
            package_name="lime",
            feature_name="LIME feature importance",
            extra_name="xai",
        ) from err

    classes = getattr(model, "classes_", None)
    if classes is None:
        classes = getattr(getattr(model, "model_", None), "classes_", None)
    if classes is not None:
        class_names = [str(label) for label in classes]
    elif y is not None:
        class_names = [str(label) for label in np.unique(y)]
    else:
        class_names = ["Class 0", "Class 1"]

    explainer = LimeTabularExplainer(
        X, feature_names=feature_names, class_names=class_names, mode="classification", random_state=random_state
    )

    rng = np.random.RandomState(random_state)
    sample = rng.choice(len(X), min(100, len(X)), replace=False)
    explained_label = 0 if len(class_names) == 1 else 1

    weights: list[list[float]] = []
    for index in sample:
        explanation = explainer.explain_instance(
            X[index], model.predict_proba, num_features=len(feature_names), labels=(explained_label,)
        )
        # LIME names a weight by a condition on the feature, such as "0.2 < x1 <= 0.7".
        by_condition = dict(explanation.as_list(label=explained_label))
        row = []
        for name in feature_names:
            weight = 0.0
            for condition, value in by_condition.items():
                if name in condition or condition.startswith(name):
                    weight = abs(value)
                    break
            row.append(weight)
        weights.append(row)

    weight_matrix = np.array(weights)
    return ImportanceScores(
        "LIME", feature_names, np.mean(weight_matrix, axis=0), np.std(weight_matrix, axis=0), weight_matrix.T
    )
