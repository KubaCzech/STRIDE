"""Recurring concept analysis: which windows of a stream share a concept, and where a concept returns."""

import copy
from typing import Any

import numpy as np
import pandas as pd
from river import forest

from stride.base import ExplanationLayerMixin, WindowSequenceAnalyzer
from stride.exceptions import ConfigurationError, DataValidationError
from stride.results import Explanation
from stride.validation import check_in_range, check_option

from .full_window_storage import FullWindowStorage
from .methods import cluster_windows, create_prototypes_for_stream, get_drift_from_clusters, require_hdbscan

__all__ = ["MEASURES", "STRATEGIES", "RecurringConceptAnalyzer"]

MEASURES: tuple[str, ...] = ("centroid_displacement", "minimal_distance", "prototype_reassignment_impact")
"""Distances between the prototypes of two windows that the analyzer accepts."""

STRATEGIES: tuple[str, ...] = ("total", "class")
"""Whether a distance is taken over all prototypes at once or per class and then averaged."""


def _plot_timeline(explanation: Explanation, **kwargs: Any) -> Any:
    from .visualization import plot_cluster_timeline

    return plot_cluster_timeline(explanation.details["labels"], explanation.details["drift_windows"], **kwargs)


def _plot_distances(explanation: Explanation, **kwargs: Any) -> Any:
    from .visualization import plot_distance_matrix

    kwargs.setdefault("drift_windows", explanation.details["drift_windows"])
    return plot_distance_matrix(explanation.to_frame("distances"), **kwargs)


def _plot_prototypes(explanation: Explanation, windows: Any = None, **kwargs: Any) -> Any:
    from .visualization import plot_prototype_comparison

    if windows is None:
        windows = [0, *explanation.details["drift_windows"]]
    return plot_prototype_comparison(explanation.details["storage"], list(windows), **kwargs)


class RecurringConceptAnalyzer(ExplanationLayerMixin, WindowSequenceAnalyzer):
    """Find the concepts of a stream and the places where an earlier concept returns.

    The stream is cut into consecutive windows. An online random forest learns the stream window
    by window, and after every window A-PETE selects its prototypes: the samples that represent
    each class best, as the forest sees them. Windows whose prototypes lie close to each other
    hold the same concept, so the distances between the prototypes of all pairs of windows are
    clustered (HDBSCAN). Every cluster is a concept; a concept that is replaced and appears again
    later is a recurring concept.

    Args:
        window_size: Number of samples per window.
        model: Unfitted online random forest of river, for example `ARFClassifier`. A fresh copy is
            trained at every call of `explain`. By default `ARFClassifier(seed=random_state)`.
        measure: Distance between the prototypes of two windows:

            - `"centroid_displacement"`: mean displacement of the class centroids of the
                prototypes;
            - `"minimal_distance"`: mean distance from a prototype to the nearest prototype of the
                other window;
            - `"prototype_reassignment_impact"`: how much the accuracy of predicting a sample by
                its nearest prototype changes when a prototype of one window is added to those of
                the other, in both directions. Slower.
        strategy: `"total"` takes the distance over all prototypes at once, `"class"` per class
            and averages. `"prototype_reassignment_impact"` has only the first.
        alpha: Stopping threshold of A-PETE: the selection of prototypes ends when one more
            prototype improves the coverage by less than this share.
        fallback_alpha: Threshold of a second selection for a class that got fewer than three
            prototypes.
        min_cluster_size: Smallest number of windows that form a concept.
        fix_outliers: Whether a window between two windows of one concept joins that concept.
        median_filter_width: Size of the median filter applied to the distance matrix before
            clustering, an odd number; 1 leaves the matrix as it is.
        random_state: Seed of the default model. A model passed as `model` keeps its own seed.

    Attributes:
        explanation_: The result of the last call of `explain`.
        feature_names_in_: Names of the features of the last stream.
        n_features_in_: Number of those features.
        classes_: Labels found in the last stream, sorted.
        n_windows_: Number of windows of the last stream.

    Examples:
        >>> from stride.recurrence import RecurringConceptAnalyzer
        >>> analyzer = RecurringConceptAnalyzer(window_size=1000)
        >>> explanation = analyzer.explain(X, y)
        >>> explanation.to_frame("windows")
        >>> explanation.details["drift_windows"]
        >>> fig = explanation.plot("distance_matrix")
    """

    display_name = "Recurring Concepts"

    def __init__(
        self,
        window_size: int = 1000,
        model: Any = None,
        measure: str = "centroid_displacement",
        strategy: str = "total",
        alpha: float = 0.01,
        fallback_alpha: float = 0.05,
        min_cluster_size: int = 3,
        fix_outliers: bool = True,
        median_filter_width: int = 1,
        random_state: int | None = 42,
    ) -> None:
        self.window_size = window_size
        self.model = model
        self.measure = measure
        self.strategy = strategy
        self.alpha = alpha
        self.fallback_alpha = fallback_alpha
        self.min_cluster_size = min_cluster_size
        self.fix_outliers = fix_outliers
        self.median_filter_width = median_filter_width
        self.random_state = random_state

    def explain(self, X: Any, y: Any) -> Explanation:
        """Find the concepts of a stream.

        Args:
            X: Features of the stream in the order of arrival, a data frame or an array of shape
                `(n_samples, n_features)`.
            y: Labels of the stream.

        Returns:
            The explanation, also kept as `explanation_`.

            Tables:

            - `windows`: one row per window with `window`, the positions `start` and `end` of its
                samples in the stream (`end` not included), `concept` (-1 when the window fits no
                concept), `n_prototypes`, `drift` (the concept differs from the one before) and
                `recurring` (the concept that starts here was seen earlier in the stream);
            - `concepts`: one row per concept with `concept`, `n_windows`, `occurrences` (separate
                stretches of the stream), `first_window`, `last_window` and `recurring`;
            - `distances`: the distance between every pair of windows.

            Details: `labels` (the concept of every window), `drift_windows` and `drift_positions`
            (the windows at which the concept changes and their first samples), `storage` (a
            `FullWindowStorage` with the samples and prototypes of every window), `model` (the
            trained forest), `window_size`, `n_dropped` (samples at the end that did not fill a
            window), `measure`, `strategy`, `feature_names` and `classes`.

            Figures: `timeline` (the concept of every window; needs Plotly), `distance_matrix`
            (heatmap of `distances`) and `prototypes` (the prototypes of chosen windows, by default
            the first window and every window where the concept changes; pass `windows=[...]`).

        Raises:
            ConfigurationError: If a parameter is out of range or not one of its options.
            DimensionalityError: If the stream has a wrong shape or fewer windows than
                `min_cluster_size`.
            DataValidationError: If the stream has wrong content.
            OptionalDependencyError: If `hdbscan` is not installed.
        """
        self._check_params()
        require_hdbscan()
        sequence = self._split_windows(X, y, self.window_size, min_windows=max(2, self.min_cluster_size))

        names = sequence.feature_names
        windows = [
            [tuple(dict(zip(names, row)) for row in frame.to_numpy().tolist()), tuple(labels.tolist())]
            for frame, labels in sequence.windows
        ]

        model = self._new_model()
        storage = FullWindowStorage()
        create_prototypes_for_stream(
            model, storage, windows, verbose=False, alpha=self.alpha, fallback_alpha=self.fallback_alpha
        )
        return self._explain_storage(
            storage,
            model,
            window_size=sequence.window_size,
            n_dropped=sequence.n_dropped,
            feature_names=list(names),
            classes=list(sequence.classes),
        )

    def recluster(self, explanation: Explanation) -> Explanation:
        """Find the concepts again from the prototypes of an earlier explanation.

        Training the forest and selecting the prototypes takes most of the time of `explain`. This
        method keeps both and repeats only what follows: the distances between the windows and
        their clustering, with the current `measure`, `strategy`, `min_cluster_size`,
        `fix_outliers` and `median_filter_width` of the analyzer. `window_size`, `model`, `alpha`
        and `fallback_alpha` have no effect here.

        Args:
            explanation: Explanation returned by `explain` of this or another
                `RecurringConceptAnalyzer`.

        Returns:
            A new explanation with the same tables, details and figures as `explain` returns, also
            kept as `explanation_`. It shares the storage and the model with the given one.

        Raises:
            ConfigurationError: If a parameter is out of range or not one of its options.
            DataValidationError: If the explanation does not come from a recurring concept analysis.
            OptionalDependencyError: If `hdbscan` is not installed.
        """
        self._check_params()
        require_hdbscan()
        details = explanation.details
        missing = [key for key in ("storage", "model", "window_size", "feature_names", "classes") if key not in details]
        if missing:
            raise DataValidationError(
                f"The explanation does not come from a recurring concept analysis: its details lack {missing}."
            )
        return self._explain_storage(
            details["storage"],
            details["model"],
            window_size=details["window_size"],
            n_dropped=details.get("n_dropped", 0),
            feature_names=list(details["feature_names"]),
            classes=list(details["classes"]),
        )

    def _explain_storage(
        self,
        storage: FullWindowStorage,
        model: Any,
        window_size: int,
        n_dropped: int,
        feature_names: list[str],
        classes: list,
    ) -> Explanation:
        """Cluster the windows of a storage by the distances between their prototypes."""
        distances = storage.compute_distance_matrix(measure=self.measure, strategy=self.strategy)
        labels = cluster_windows(
            distances,
            fix_outliers=self.fix_outliers,
            median_mask_width=self.median_filter_width,
            min_cluster_size=self.min_cluster_size,
        )
        drift_windows = get_drift_from_clusters(labels)

        size = window_size
        window_table = pd.DataFrame(
            {
                "window": np.arange(len(labels)),
                "start": np.arange(len(labels)) * size,
                "end": (np.arange(len(labels)) + 1) * size,
                "concept": np.asarray(labels, dtype=int),
                "n_prototypes": [sum(len(p) for p in storage.prototypes[i].values()) for i in range(len(labels))],
                "drift": [i in drift_windows for i in range(len(labels))],
                "recurring": [i in drift_windows and labels[i] in labels[:i] for i in range(len(labels))],
            }
        )

        self.explanation_ = Explanation(
            method=self.name,
            tables={"windows": window_table, "concepts": _concept_table(labels), "distances": distances},
            details={
                "labels": labels,
                "drift_windows": drift_windows,
                "drift_positions": [window * size for window in drift_windows],
                "storage": storage,
                "model": model,
                "window_size": size,
                "n_dropped": n_dropped,
                "measure": self.measure,
                "strategy": self.strategy,
                "feature_names": feature_names,
                "classes": classes,
            },
            plotters={"timeline": _plot_timeline, "distance_matrix": _plot_distances, "prototypes": _plot_prototypes},
        )
        return self.explanation_

    def _check_params(self) -> None:
        check_option(self.measure, MEASURES, "measure")
        check_option(self.strategy, STRATEGIES, "strategy")
        check_in_range(self.alpha, "alpha", low=0.0, high=1.0, low_inclusive=False, high_inclusive=False)
        check_in_range(self.fallback_alpha, "fallback_alpha", low=0.0, high=1.0, low_inclusive=False, high_inclusive=False)
        check_in_range(self.min_cluster_size, "min_cluster_size", low=2, integer=True)
        check_in_range(self.median_filter_width, "median_filter_width", low=1, integer=True)
        if self.median_filter_width % 2 == 0:
            raise ConfigurationError(f"median_filter_width must be odd, got {self.median_filter_width}.")
        if self.model is not None and not callable(getattr(self.model, "learn_one", None)):
            raise ConfigurationError(
                "model must be an unfitted online classifier of river with learn_one, for example "
                f"river.forest.ARFClassifier(); got {type(self.model).__name__}."
            )

    def _new_model(self) -> Any:
        if self.model is None:
            return forest.ARFClassifier(seed=self.random_state)
        if callable(getattr(self.model, "clone", None)):
            return self.model.clone()
        return copy.deepcopy(self.model)


def _concept_table(labels: np.ndarray) -> pd.DataFrame:
    """One row per concept: how many windows it holds and in how many separate stretches."""
    assigned = [(window, int(label)) for window, label in enumerate(labels) if label != -1]
    rows = []
    for concept in sorted({label for _, label in assigned}):
        windows = [window for window, label in assigned if label == concept]
        # A stretch begins where the window before it, among those with a concept, held another one.
        occurrences = sum(
            1 for k, (_, label) in enumerate(assigned) if label == concept and (k == 0 or assigned[k - 1][1] != concept)
        )
        rows.append(
            {
                "concept": concept,
                "n_windows": len(windows),
                "occurrences": occurrences,
                "first_window": windows[0],
                "last_window": windows[-1],
                "recurring": occurrences > 1,
            }
        )
    return pd.DataFrame(rows, columns=["concept", "n_windows", "occurrences", "first_window", "last_window", "recurring"])
