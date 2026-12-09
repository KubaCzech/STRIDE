"""Which features tell two windows apart, and which features a classifier relies on in each of them."""

import warnings
from collections.abc import Sequence
from typing import Any

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.preprocessing import LabelEncoder

from stride.base import ExplanationLayerMixin, WindowPairAnalyzer
from stride.exceptions import ConfigurationError
from stride.results import Explanation
from stride.validation import WindowPair, check_in_range, check_option

from .base import AbstainStrategy, FeatureImportanceMethod
from .localization import confidence_locus, conformal_locus
from .methods import ImportanceScores, calculate_feature_importance

__all__ = ["ANALYSES", "FeatureImportanceExplainer"]

ANALYSES: tuple[str, ...] = ("drift", "predictive")
"""Names of the two analyses of `FeatureImportanceExplainer`."""

_TARGET = "Y"
"""Name of the column that holds the label when it is given to the discriminator."""


def _plot_drift(explanation: Explanation, **kwargs: Any) -> Any:
    from .visualization import plot_drift_importance

    return plot_drift_importance(explanation, **kwargs)


def _plot_predictive(explanation: Explanation, **kwargs: Any) -> Any:
    from .visualization import plot_predictive_importance_shift

    return plot_predictive_importance_shift(explanation, **kwargs)


class FeatureImportanceExplainer(ExplanationLayerMixin, WindowPairAnalyzer):
    r"""Attribute the change between two windows to the features.

    Two analyses answer two questions.

    **Drift importance: which features tell the windows apart?** A classifier, the temporal
    discriminator, is trained to say whether a sample comes from the reference window ($T=0$) or
    from the detection window ($T=1$). A feature the discriminator relies on is a feature whose
    distribution changed. With `include_target` the label is given to the discriminator as one more
    input, so that it can also use a changed relation between features and label (a change of
    $P(Y \mid X)$); without it only a change of $P(X)$ can be found. Optionally the importance is
    measured only on the drift locus, the samples the discriminator can assign to their window,
    which keeps regions where nothing changed from diluting the scores.

    **Predictive importance: which features does a model of the label rely on, before and after?**
    One classifier is trained per window to predict the label, and the importance of the features
    is compared between the two.

    Args:
        method: How the importance is measured: `"permutation"`, `"shap"` or `"lime"`.
        model: Unfitted classifier with `fit`, `predict` and `score`; SHAP and LIME also need
            `predict_proba`. It is copied for every fit, never fitted itself. By default an
            `MLPModel`.
        analyses: Which of the two analyses to run: `"drift"`, `"predictive"` or both.
        include_target: Whether the discriminator sees the label.
        abstain_strategy: How the drift locus is found: None (every sample belongs to it),
            `"confidence_threshold"` (see `confidence_locus`) or `"conformal"` (see
            `conformal_locus`).
        tau: Margin of indifference of `"confidence_threshold"`, in $[0, 0.5]$.
        alpha: Significance level of `"conformal"`, in $(0, 1)$.
        min_samples: Smallest drift locus on which the importance is measured. A smaller locus is
            reported, but the importance is then measured on all samples, with a warning.
        n_bootstraps: Number of bootstrap samples of `"conformal"`.
        n_repeats: Number of permutations per feature of `"permutation"`.
        random_state: Seed of the permutations, of the samples explained by SHAP and LIME and of
            the bootstrap. The classifier keeps its own seed.

    Attributes:
        explanation_: The result of the last call of `explain`.
        feature_names_in_: Names of the features of the last compared windows.
        n_features_in_: Number of those features.
        classes_: Labels found in either of the last compared windows, sorted.

    Examples:
        >>> from stride.xai.importance import FeatureImportanceExplainer
        >>> explainer = FeatureImportanceExplainer(abstain_strategy="confidence_threshold")
        >>> explanation = explainer.explain(X_before, y_before, X_after, y_after)
        >>> explanation.to_frame("drift_importance").sort_values("importance", ascending=False)
        >>> explanation.details["drift_coverage"]
        0.31
        >>> fig = explanation.plot("predictive_importance")
    """

    display_name = "Feature Importance"

    def __init__(
        self,
        method: str = "permutation",
        model: Any = None,
        analyses: Sequence[str] = ANALYSES,
        include_target: bool = True,
        abstain_strategy: str | None = None,
        tau: float = 0.15,
        alpha: float = 0.05,
        min_samples: int = 20,
        n_bootstraps: int = 25,
        n_repeats: int = 30,
        random_state: int | None = 42,
    ) -> None:
        self.method = method
        self.model = model
        self.analyses = analyses
        self.include_target = include_target
        self.abstain_strategy = abstain_strategy
        self.tau = tau
        self.alpha = alpha
        self.min_samples = min_samples
        self.n_bootstraps = n_bootstraps
        self.n_repeats = n_repeats
        self.random_state = random_state

    def explain(self, X_before: Any, y_before: Any, X_after: Any, y_after: Any) -> Explanation:
        """Measure the importance of the features for the change between the two windows.

        Args:
            X_before: Features of the reference window, of shape `(n_samples, n_features)`.
            y_before: Labels of the reference window.
            X_after: Features of the detection window.
            y_after: Labels of the detection window.

        Returns:
            Explanation with one table and one figure per analysis that was run:

            - `drift_importance`: columns `feature`, `importance` and `std` of the discriminator;
            - `predictive_importance`: columns `feature`, `importance_before`, `std_before`,
                `importance_after`, `std_after` and `change` (after minus before).

            `details` holds `method` and, for the drift analysis, `discriminator`,
            `discriminator_accuracy`, `drift_locus` (boolean array over the samples of the
            reference window followed by those of the detection window), `drift_coverage` (share of
            the samples in the locus), `rejection_rate` (one minus the coverage),
            `selective_accuracy` (accuracy of the discriminator on the locus), `drift_locus_fallback`
            (whether the locus was smaller than `min_samples`), `include_target`,
            `target_importance` (importance of the label, None without it) and `drift_scores`; for
            the predictive analysis `model_before`, `model_after`, `accuracy_before`,
            `accuracy_after`, `scores_before` and `scores_after`. The scores are `ImportanceScores`.

        Raises:
            DimensionalityError: If a window has a wrong shape, or the windows differ in the number
                of features.
            DataValidationError: If a window has wrong content.
            ConfigurationError: If a parameter is out of range or not one of its options.
            OptionalDependencyError: If `shap` or `lime` is asked for and not installed.
        """
        windows = self._validate_windows(X_before, y_before, X_after, y_after)
        analyses = self._check_params()

        tables: dict[str, pd.DataFrame] = {}
        details: dict[str, Any] = {"method": self.method}
        plotters: dict[str, Any] = {}

        if "drift" in analyses:
            scores, drift_details = self._drift_importance(windows)
            tables["drift_importance"] = scores.to_frame()
            details.update(drift_details)
            plotters["drift_importance"] = _plot_drift
        if "predictive" in analyses:
            before, after, predictive_details = self._predictive_importance(windows)
            tables["predictive_importance"] = pd.DataFrame(
                {
                    "feature": before.feature_names,
                    "importance_before": before.mean,
                    "std_before": before.std,
                    "importance_after": after.mean,
                    "std_after": after.std,
                    "change": after.mean - before.mean,
                }
            )
            details.update(predictive_details)
            plotters["predictive_importance"] = _plot_predictive

        self.explanation_ = Explanation(method=self.name, tables=tables, details=details, plotters=plotters)
        return self.explanation_

    def _check_params(self) -> list[str]:
        check_option(self.method, FeatureImportanceMethod.all_available(), "method")
        if self.abstain_strategy is not None:
            check_option(self.abstain_strategy, AbstainStrategy.all_available(), "abstain_strategy")
        analyses = [self.analyses] if isinstance(self.analyses, str) else list(self.analyses)
        if not analyses:
            raise ConfigurationError(f"analyses must name at least one of {', '.join(ANALYSES)}.")
        for analysis in analyses:
            check_option(analysis, ANALYSES, "analyses")
        check_in_range(self.tau, "tau", low=0.0, high=0.5)
        check_in_range(self.alpha, "alpha", low=0.0, high=1.0, low_inclusive=False, high_inclusive=False)
        check_in_range(self.min_samples, "min_samples", low=0, integer=True)
        check_in_range(self.n_bootstraps, "n_bootstraps", low=1, integer=True)
        check_in_range(self.n_repeats, "n_repeats", low=1, integer=True)
        if isinstance(self.model, type):
            raise ConfigurationError(
                f"model must be a classifier instance, for example {self.model.__name__}(); got the class itself."
            )
        return analyses

    def _new_model(self) -> Any:
        """Return an unfitted copy of the configured classifier."""
        if self.model is None:
            from stride.models.mlp import MLPModel

            return MLPModel()
        return clone(self.model, safe=False)

    def _importance(self, model: Any, X: np.ndarray, y: np.ndarray, feature_names: list[str]) -> ImportanceScores:
        return calculate_feature_importance(
            model,
            X,
            y,
            method=self.method,
            feature_names=feature_names,
            n_repeats=self.n_repeats,
            random_state=self.random_state,
        )

    def _drift_importance(self, windows: WindowPair) -> tuple[ImportanceScores, dict[str, Any]]:
        """Train the discriminator of the two windows and measure what it relies on."""
        X = np.concatenate([windows.X_before.to_numpy(dtype=float), windows.X_after.to_numpy(dtype=float)])
        feature_names = list(windows.feature_names)
        if self.include_target:
            y = np.concatenate([windows.y_before, windows.y_after])
            if not np.issubdtype(y.dtype, np.number):
                y = LabelEncoder().fit_transform(y.astype(str))
            X = np.column_stack([X, np.asarray(y, dtype=float)])
            feature_names = [*feature_names, _TARGET]
        time_labels = np.array([0] * len(windows.X_before) + [1] * len(windows.X_after))

        discriminator = self._new_model()
        discriminator.fit(X, time_labels)
        accuracy = float(discriminator.score(X, time_labels))

        if self.abstain_strategy is None:
            locus = np.ones(len(X), dtype=bool)
        elif self.abstain_strategy == AbstainStrategy.CONFIDENCE_THRESHOLD:
            locus = confidence_locus(discriminator, X, tau=self.tau)
        else:
            locus = conformal_locus(
                self._new_model(),
                X,
                time_labels,
                alpha=self.alpha,
                n_bootstraps=self.n_bootstraps,
                random_state=self.random_state,
            )

        n_locus = int(np.sum(locus))
        coverage = float(np.mean(locus))
        selective_accuracy = accuracy
        fallback = False
        X_scored, time_scored = X, time_labels
        if self.abstain_strategy is not None:
            if n_locus > 0:
                selective_accuracy = float(np.mean(discriminator.predict(X[locus]) == time_labels[locus]))
            if n_locus >= self.min_samples:
                X_scored, time_scored = X[locus], time_labels[locus]
            else:
                warnings.warn(
                    f"The drift locus holds only {n_locus} samples (fewer than min_samples={self.min_samples}). "
                    "The feature importance is measured on all samples instead.",
                    UserWarning,
                    stacklevel=3,
                )
                fallback = True

        scores = self._importance(discriminator, X_scored, time_scored, feature_names)
        target_importance = None
        if self.include_target:
            target_importance = float(scores.mean[-1])
            scores = scores.select(range(windows.n_features))

        return scores, {
            "discriminator": discriminator,
            "discriminator_accuracy": accuracy,
            "drift_locus": locus,
            "drift_coverage": coverage,
            "rejection_rate": float(1.0 - coverage),
            "selective_accuracy": selective_accuracy,
            "drift_locus_fallback": fallback,
            "include_target": bool(self.include_target),
            "target_importance": target_importance,
            "drift_scores": scores,
        }

    def _predictive_importance(self, windows: WindowPair) -> tuple[ImportanceScores, ImportanceScores, dict[str, Any]]:
        """Train one classifier of the label per window and measure what each relies on."""
        feature_names = list(windows.feature_names)
        fitted = {}
        for name, X, y in (
            ("before", windows.X_before.to_numpy(), windows.y_before),
            ("after", windows.X_after.to_numpy(), windows.y_after),
        ):
            model = self._new_model()
            model.fit(X, y)
            fitted[name] = (model, float(model.score(X, y)), self._importance(model, X, y, feature_names))

        return (
            fitted["before"][2],
            fitted["after"][2],
            {
                "model_before": fitted["before"][0],
                "model_after": fitted["after"][0],
                "accuracy_before": fitted["before"][1],
                "accuracy_after": fitted["after"][1],
                "scores_before": fitted["before"][2],
                "scores_after": fitted["after"][2],
            },
        )
