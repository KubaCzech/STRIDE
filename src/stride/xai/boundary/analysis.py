"""Decision boundaries of a classifier before and after a drift, and where they differ."""

import random
from dataclasses import dataclass
from typing import Any

import numpy as np
from sklearn.base import clone
from sklearn.preprocessing import MinMaxScaler

from stride.base import ExplanationLayerMixin, WindowPairAnalyzer
from stride.exceptions import ConfigurationError, OptionalDependencyError
from stride.results import Explanation
from stride.validation import check_in_range
from stride.xai.boundary.disagreement import compute_disagreement_analysis

__all__ = ["DecisionBoundaryExplainer", "DecisionMap", "IdentityProjector"]

_BATCH = 50_000
"""Number of grid points taken back to the feature space at once."""


class IdentityProjector:
    """Projection that changes nothing, used when the data have two features already."""

    def fit(self, X: np.ndarray, y: Any = None) -> "IdentityProjector":
        """Do nothing.

        Args:
            X: Features of shape `(n_samples, 2)`.
            y: Ignored.

        Returns:
            The projector itself.
        """
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        """Return the features as they are.

        Args:
            X: Features of shape `(n_samples, 2)`.

        Returns:
            The same array.
        """
        return X

    def inverse_transform(self, X: np.ndarray) -> np.ndarray:
        """Return the points as they are.

        Args:
            X: Points of shape `(n_samples, 2)`.

        Returns:
            The same array.
        """
        return X


@dataclass(frozen=True, eq=False)
class DecisionMap:
    """Decision map of one window: what its classifier predicts on a grid of the plane.

    Attributes:
        model: Classifier fitted on the scaled features of the window.
        X_2d: The samples of the window in the plane, of shape `(n_samples, 2)`.
        y: Labels of the samples.
        labels: Predicted label of every grid point, of shape `(grid_size, grid_size)`; the first
            axis runs along the vertical direction of the plane.
        confidence: Largest predicted class probability of every grid point, of the same shape.
        bounds: Extent of the grid as `(x_min, x_max, y_min, y_max)`: the samples of the window with
            a margin of 10 % on every side.
    """

    model: Any
    X_2d: np.ndarray
    y: np.ndarray
    labels: np.ndarray
    confidence: np.ndarray
    bounds: tuple[float, float, float, float]


def _grid_points(bounds: tuple[float, float, float, float], grid_size: int) -> np.ndarray:
    """Return the points of a regular grid over `bounds`, row by row from the bottom."""
    x_min, x_max, y_min, y_max = bounds
    xx, yy = np.meshgrid(np.linspace(x_min, x_max, num=grid_size), np.linspace(y_min, y_max, num=grid_size))
    return np.c_[xx.ravel(), yy.ravel()]


def _plot_boundaries(explanation: Explanation, **kwargs: Any) -> Any:
    from stride.xai.boundary.visualization import plot_decision_boundary

    return plot_decision_boundary(explanation, **kwargs)


def _plot_drift_map(explanation: Explanation, **kwargs: Any) -> Any:
    from stride.xai.boundary.visualization import plot_categorical_drift_map

    return plot_categorical_drift_map(explanation, **kwargs)


class DecisionBoundaryExplainer(ExplanationLayerMixin, WindowPairAnalyzer):
    r"""Show how the decision boundary of a classifier moves between two windows.

    One classifier is trained on the reference window ($f_{\text{before}}$) and one on the detection
    window ($f_{\text{after}}$), both on features scaled to $[0, 1]$ with the range of the reference
    window. The feature space is shown as a plane: data with two features are drawn as they are,
    data with more features are projected with a Self-Supervised Neighbor Projection (SSNP) that is
    trained once on both windows, so that the two maps share their coordinates. Every point of a
    regular grid on the plane is taken back to the feature space and labelled by the classifier,
    which gives one decision map per window.

    The disagreement of the two classifiers is measured on the samples of the detection window. A
    shallow decision tree, trained on the grid of the detection window, then describes the regions
    in which the classifiers disagree as rules on the original features.

    Args:
        model: Unfitted classifier with `fit`, `predict` and `predict_proba`. It is copied for every
            window, never fitted itself. By default an `MLPModel`.
        grid_size: Number of grid points along each axis of the plane.
        ssnp_epochs: Largest number of training epochs of the projection. Unused for two features.
        ssnp_patience: Epochs without improvement after which the training of the projection stops.
        random_state: Seed of the tree and of the projection. The classifier keeps its own seed.
            For more than two features the seed is also given to the global generators of Python,
            NumPy and TensorFlow, which the projection needs to be reproducible; None leaves them
            untouched.

    Attributes:
        explanation_: The result of the last call of `explain`.
        feature_names_in_: Names of the features of the last compared windows.
        n_features_in_: Number of those features.
        classes_: Labels found in either of the last compared windows, sorted.

    Examples:
        >>> from stride.xai.boundary import DecisionBoundaryExplainer
        >>> explainer = DecisionBoundaryExplainer(grid_size=200)
        >>> explanation = explainer.explain(X_before, y_before, X_after, y_after)
        >>> explanation.details["disagreement_rate"]
        0.47
        >>> explanation.to_frame("rules")
        >>> fig = explanation.plot("boundaries")
    """

    display_name = "Decision Boundary"

    def __init__(
        self,
        model: Any = None,
        grid_size: int = 300,
        ssnp_epochs: int = 10,
        ssnp_patience: int = 5,
        random_state: int | None = 42,
    ) -> None:
        self.model = model
        self.grid_size = grid_size
        self.ssnp_epochs = ssnp_epochs
        self.ssnp_patience = ssnp_patience
        self.random_state = random_state

    def explain(self, X_before: Any, y_before: Any, X_after: Any, y_after: Any) -> Explanation:
        """Build the decision maps of both windows and the rules of their disagreement.

        Args:
            X_before: Features of the reference window, of shape `(n_samples, n_features)`.
            y_before: Labels of the reference window.
            X_after: Features of the detection window.
            y_after: Labels of the detection window.

        Returns:
            Explanation with:

            - the table `rules`, one row per region of disagreement (see `DisagreementAnalysis`);
            - the figures `boundaries` (the two decision maps) and `drift_map` (the regions of the
                rules on the plane);
            - `details`: `disagreement_rate` (share of the detection window on which the two
                classifiers differ), `map_before` and `map_after` (`DecisionMap`), `rule_map` (number
                of the rule of every grid point of the detection window, 0 where the classifiers
                agree), `tree` (None without disagreement), `scaler`, `projector`, `projected`
                (whether the plane is a projection), `axis_labels`, `feature_names` and `classes`.

        Raises:
            DimensionalityError: If a window has a wrong shape, or the windows differ in the number
                of features.
            DataValidationError: If a window has wrong content.
            ConfigurationError: If a parameter is out of range, or `model` is a class and not an
                instance.
            OptionalDependencyError: If the data have more than two features and `tensorflow` is not
                installed.
        """
        windows = self._validate_windows(X_before, y_before, X_after, y_after)
        self._check_params()

        scaler = MinMaxScaler()
        X_before_scaled = scaler.fit_transform(windows.X_before.to_numpy())
        X_after_scaled = scaler.transform(windows.X_after.to_numpy())

        projected = windows.n_features != 2
        projector = self._fit_projector(X_before_scaled, X_after_scaled, windows.y_before, windows.y_after, projected)

        map_before, _ = self._decision_map(X_before_scaled, windows.y_before, projector)
        map_after, grid_after = self._decision_map(X_after_scaled, windows.y_after, projector)

        # The tree is trained on the grid of the detection window, so its rules and the drift map
        # describe the same regions.
        disagreement = compute_disagreement_analysis(
            map_before.model,
            map_after.model,
            windows.X_after.to_numpy(),
            X_after_scaled,
            X_grid=grid_after,
            feature_names=windows.feature_names,
            scaler=scaler,
            random_state=42 if self.random_state is None else self.random_state,
        )

        rule_map = np.zeros((self.grid_size, self.grid_size), dtype=int)
        if disagreement.tree is not None and len(disagreement.rules):
            rule_of_leaf = {leaf: number for number, leaf in enumerate(disagreement.leaves, start=1)}
            leaves = disagreement.tree.apply(grid_after)
            rule_map = np.array([rule_of_leaf.get(int(leaf), 0) for leaf in leaves]).reshape(rule_map.shape)

        self.explanation_ = Explanation(
            method=self.name,
            tables={"rules": disagreement.rules},
            details={
                "disagreement_rate": disagreement.rate,
                "map_before": map_before,
                "map_after": map_after,
                "rule_map": rule_map,
                "tree": disagreement.tree,
                "scaler": scaler,
                "projector": projector,
                "projected": projected,
                "axis_labels": ("SSNP component 1", "SSNP component 2") if projected else tuple(windows.feature_names),
                "feature_names": list(windows.feature_names),
                "classes": list(windows.classes),
            },
            plotters={"boundaries": _plot_boundaries, "drift_map": _plot_drift_map},
        )
        return self.explanation_

    def _check_params(self) -> None:
        check_in_range(self.grid_size, "grid_size", low=2, integer=True)
        check_in_range(self.ssnp_epochs, "ssnp_epochs", low=1, integer=True)
        check_in_range(self.ssnp_patience, "ssnp_patience", low=0, integer=True)
        if isinstance(self.model, type):
            raise ConfigurationError(
                f"model must be a classifier instance, for example {self.model.__name__}(); got the class itself."
            )

    def _new_model(self) -> Any:
        """Return an unfitted copy of the configured classifier."""
        if self.model is None:
            from stride.models.mlp import MLPModel

            return MLPModel()
        return clone(self.model, safe=False)

    def _fit_projector(
        self, X_before: np.ndarray, X_after: np.ndarray, y_before: np.ndarray, y_after: np.ndarray, projected: bool
    ) -> Any:
        if not projected:
            return IdentityProjector()
        try:
            import tensorflow as tf

            from stride.xai.boundary.ssnp import SSNP
        except ImportError as err:
            raise OptionalDependencyError(
                package_name="tensorflow",
                feature_name="High-dimensional decision boundary projection (SSNP)",
                extra_name="deeplearning",
            ) from err

        if self.random_state is not None:
            np.random.seed(self.random_state)
            random.seed(self.random_state)
            tf.random.set_seed(self.random_state)

        # One projection trained on both windows: a projection trained on the reference window
        # alone decodes only points that look like it, so the map of the detection window loses
        # fidelity when its data move away from them.
        projector = SSNP(epochs=self.ssnp_epochs, patience=self.ssnp_patience, verbose=0)
        projector.fit(np.vstack([X_before, X_after]), np.concatenate([y_before, y_after]))
        return projector

    def _decision_map(self, X_scaled: np.ndarray, y: np.ndarray, projector: Any) -> tuple[DecisionMap, np.ndarray]:
        """Fit a classifier on one window and label a grid around its samples.

        Returns:
            The decision map, and its grid points in the scaled feature space.
        """
        model = self._new_model()
        model.fit(X_scaled, y)

        X_2d = projector.transform(X_scaled)
        x_min, x_max = float(np.min(X_2d[:, 0])), float(np.max(X_2d[:, 0]))
        y_min, y_max = float(np.min(X_2d[:, 1])), float(np.max(X_2d[:, 1]))
        x_margin, y_margin = (x_max - x_min) * 0.1, (y_max - y_min) * 0.1
        bounds = (x_min - x_margin, x_max + x_margin, y_min - y_margin, y_max + y_margin)

        points = _grid_points(bounds, self.grid_size)
        grid = np.vstack([projector.inverse_transform(points[i : i + _BATCH]) for i in range(0, len(points), _BATCH)])
        labels = model.predict(grid)
        confidence = model.predict_proba(grid).max(axis=1) if hasattr(model, "predict_proba") else np.ones(len(grid))

        shape = (self.grid_size, self.grid_size)
        return DecisionMap(model, X_2d, y, labels.reshape(shape), confidence.reshape(shape), bounds), grid
