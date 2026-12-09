"""Cluster-based drift detector: the analyzer class.

The computation lives in stateless modules:

- `xmeans`: X-means clustering of one class;
- `matching`: relating the clusters of the detection window to those of the reference window;
- `statistics`: statistics per cluster and the significance of their changes;
- `_comparison`: the four drift criteria and the drift strength.
"""

from collections.abc import Sequence
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd

from stride.base import DataLayerMixin, ExplanationLayerMixin, WindowPairAnalyzer
from stride.common import DataScaler, ScalingType
from stride.exceptions import ConfigurationError
from stride.results import DetectionResult, Explanation, evidence_frame
from stride.validation import WindowPair, check_in_range, check_option

from ._comparison import Comparison, Settings, compare_windows, permuted_strength

if TYPE_CHECKING:
    from matplotlib.figure import Figure

__all__ = ["ClusterDriftDetector"]

CLUSTER_COLUMNS: tuple[str, ...] = (
    "cluster",
    "class",
    "status",
    "n_before",
    "n_after",
    "share_before",
    "share_after",
    "centroid_shift",
    "centroid_flagged",
    "spread_before",
    "spread_after",
    "spread_change",
    "spread_flagged",
    "statistics_flagged",
)


class ClusterDriftDetector(DataLayerMixin, ExplanationLayerMixin, WindowPairAnalyzer):
    r"""Detect and describe drift through the clusters of every class in two windows.

    Within each class, X-means finds the clusters of the reference window. By default
    (`matching="reference"`) the detection window is assigned to the nearest reference centroid,
    so both windows are compared on the same partition; clusters that appeared (regions the
    reference clusters do not cover) and clusters that disappeared (reference clusters that lose
    their samples) are found relative to it. The features are standardised with the mean and the
    standard deviation of the reference window. Four criteria are evaluated:

    | Criterion | Measured for | Flagged when |
    | :--- | :--- | :--- |
    | `cluster_count` | every class | at least `thr_clusters` clusters appeared or disappeared |
    | `statistics` (`mean`, `median`, `std`) | every feature of every tracked cluster | the change exceeds `thr_desc_stats` standard deviations of the feature |
    | `centroid_shift` | every tracked cluster | $\lVert c_{\text{after}} - c_{\text{before}} \rVert_2$ exceeds `thr_centroid_shift` $\cdot \sqrt{d}$ |
    | `spread` | every tracked cluster | the mean distance of the samples to the centroid changes by more than `thr_avg_distance_to_center_change` (relative) |

    A tracked cluster has samples in both windows. The drift strength is the weighted share of
    flagged measurements over the four criteria. The decision is taken by a permutation test: the
    samples of both windows are pooled within each class and split again at random, and the
    strength of every such split shows how large it is without drift.

    The analyzer belongs to two layers. `detect` takes the decision and `explain` describes the
    change without one, which skips the permutations. Both describe the same clusters, so `detect`
    fills `explanation_` as well.

    Attributes:
        result_: The result of the last call of `detect`.
        explanation_: The description of the last call of `explain` or `detect`.
        feature_names_in_: Names of the features of the last compared windows.
        classes_: Labels found in either of the last compared windows.

    Examples:
        >>> detector = ClusterDriftDetector(k_max=8, n_permutations=50)
        >>> result = detector.detect(X_before, y_before, X_after, y_after)
        >>> result.drift, result.strength, result.p_value
        (True, 0.56, 0.02)
        >>> result.details["clusters"]
        >>> fig = detector.explanation_.plot("changes")
    """  # noqa: E501

    def __init__(
        self,
        k_init: int = 2,
        k_max: int = 10,
        thr_clusters: int = 1,
        thr_centroid_shift: float = 0.15,
        thr_centroid_disappear: float = 0.5,
        thr_desc_stats: float = 0.2,
        thr_avg_distance_to_center_change: float = 0.1,
        decision_thr: float = 0.5,
        weights: Sequence[float] = (0.4, 0.25, 0.25, 0.1),
        random_state: int | None = 42,
        matching: str = "reference",
        alpha: float | None = None,
        n_permutations: int = 50,
        permutation_alpha: float = 0.05,
        xmeans_repeat: int = 1,
        novelty_quantile: float = 0.95,
        n_jobs: int | None = None,
    ) -> None:
        r"""Configure the detector.

        Args:
            k_init: Number of clusters X-means starts from in every class.
            k_max: Largest number of clusters per class.
            thr_clusters: Number of appeared or disappeared clusters from which a class is flagged.
            thr_centroid_shift: Centroid shift above which a tracked cluster is flagged, per
                $\sqrt{d}$ for $d$ features, in standardised features.
            thr_centroid_disappear: With `matching="independent"`, distance (per $\sqrt{d}$) above
                which two centroids are not paired, so one cluster disappeared and one appeared.
                It must exceed `thr_centroid_shift`.
            thr_desc_stats: Change of the mean, the median or the standard deviation of a feature
                within a cluster above which the statistic is flagged, in standard deviations of
                the feature.
            thr_avg_distance_to_center_change: Relative change of the mean distance of the samples
                to their centroid above which a tracked cluster is flagged.
            decision_thr: Drift strength above which drift is reported when `n_permutations` is 0.
                With permutations the decision is taken by the permutation test.
            weights: Weights of the four criteria in the order cluster count, statistics, centroid
                shift, spread. They are scaled to sum to one.
            random_state: Seed of the clustering and of the permutations; None gives results that
                differ between calls.
            matching: How the clusters of the detection window are related to those of the
                reference window. `"reference"` assigns the samples of the detection window to
                the nearest reference centroid (see `assign_to_reference`). `"independent"`
                clusters both windows separately and pairs the centroids with the Hungarian
                algorithm (see `map_new_clusters_to_old`).
            alpha: Significance level per measurement. When set, a centroid shift, a change of a
                statistic or a change of the spread is flagged only if it also passes a
                two-sample test that accounts for the size of the cluster (see
                `calculate_shift_significance`). None uses the thresholds alone. With
                `matching="reference"` it is also the level of the test for a disappeared cluster
                (0.01 when None).
            n_permutations: Number of random splits of the pooled windows for the permutation
                test; 0 compares the strength with `decision_thr` instead.
            permutation_alpha: Significance level of the permutation test.
            xmeans_repeat: Number of X-means runs per clustering; the run with the best BIC is kept.
            novelty_quantile: With `matching="reference"`, quantile of the distances within a
                reference cluster beyond which a sample of the detection window counts as novel.
            n_jobs: Number of worker processes for the permutation test (joblib semantics; None
                or 1 runs in this process). The result does not depend on it. Every worker imports
                `stride` anew, which takes a few seconds, so workers pay off for long series of
                detections and not for a single one.
        """
        self.k_init = k_init
        self.k_max = k_max
        self.thr_clusters = thr_clusters
        self.thr_centroid_shift = thr_centroid_shift
        self.thr_centroid_disappear = thr_centroid_disappear
        self.thr_desc_stats = thr_desc_stats
        self.thr_avg_distance_to_center_change = thr_avg_distance_to_center_change
        self.decision_thr = decision_thr
        self.weights = weights
        self.random_state = random_state
        self.matching = matching
        self.alpha = alpha
        self.n_permutations = n_permutations
        self.permutation_alpha = permutation_alpha
        self.xmeans_repeat = xmeans_repeat
        self.novelty_quantile = novelty_quantile
        self.n_jobs = n_jobs

    def detect(self, X_before: Any, y_before: Any, X_after: Any, y_after: Any) -> DetectionResult:
        """Decide whether the clusters of the classes changed between two windows.

        Args:
            X_before: Features of the reference window, of shape `(n_samples, n_features)`.
            y_before: Labels of the reference window.
            X_after: Features of the detection window.
            y_after: Labels of the detection window.

        Returns:
            The decision, the drift strength and, with permutations, its p-value. The evidence has
            one row per measurement, with the further columns `cluster`, `before`, `after`,
            `threshold` and `p_value` (the latter of the test that `alpha` adds). A cluster that
            appeared or disappeared has its measurements with a missing value. `details` holds the
            tables `criteria` (counts and weights behind the strength), `clusters` (one row per
            cluster) and `centroids`, the cluster ID of every sample as `cluster_labels_before` and
            `cluster_labels_after`, and `null_strengths`, the strengths of the permuted splits
            (None without permutations).

        Raises:
            ConfigurationError: If a parameter of the detector has a value that is not allowed.
            DimensionalityError: If a window has a wrong shape or the windows differ in the number
                of features.
            DataValidationError: If a window has wrong content.
            OptionalDependencyError: If `pyclustering` is not installed.
        """
        windows, scaled_before, scaled_after, settings = self._prepare(X_before, y_before, X_after, y_after)
        data = (scaled_before, windows.y_before, scaled_after, windows.y_after, windows.classes, windows.feature_names)
        comparison = compare_windows(*data, settings)

        threshold: float | None
        null_strengths, p_value, threshold = None, None, float(self.decision_thr)
        drift = comparison.strength > self.decision_thr
        if self.n_permutations > 0:
            null_strengths = self._permutation_strengths(*data, settings)
            # The tolerance lets a split that ties with the observed strength count as at least as
            # extreme despite rounding.
            n_extreme = int(np.sum(null_strengths >= comparison.strength - 1e-12))
            p_value = (1 + n_extreme) / (1 + self.n_permutations)
            drift, threshold = p_value < self.permutation_alpha, None

        tables = self._tables(comparison, windows)
        self.explanation_ = self._explanation(comparison, windows, scaled_before, scaled_after, tables)
        self.result_ = DetectionResult(
            self.name,
            drift=bool(drift),
            strength=comparison.strength,
            threshold=threshold,
            p_value=p_value,
            evidence=tables["evidence"],
            details={
                "criteria": tables["criteria"],
                "clusters": tables["clusters"],
                "centroids": tables["centroids"],
                "cluster_labels_before": comparison.labels_before,
                "cluster_labels_after": comparison.labels_after,
                "null_strengths": null_strengths,
            },
        )
        return self.result_

    def explain(self, X_before: Any, y_before: Any, X_after: Any, y_after: Any) -> Explanation:
        """Describe how the clusters of the classes changed between two windows.

        No decision is taken, so no permutation is run.

        Args:
            X_before: Features of the reference window, of shape `(n_samples, n_features)`.
            y_before: Labels of the reference window.
            X_after: Features of the detection window.
            y_after: Labels of the detection window.

        Returns:
            The tables `clusters` (one row per cluster: its class, whether it is tracked, appeared
            or disappeared, its size and share of the class in both windows, the shift of its
            centroid and the change of its spread), `evidence` (one row per measurement, as in
            `detect`), `centroids` (per cluster and window, in standardised features) and
            `criteria`. The figures are `changes` (one panel per class with the fate of its
            clusters), `clusters` (the clusters of every class before and after), `centroids` and
            `feature_shifts` (change of a statistic per feature and tracked cluster). The scatter
            figures show the standardised features, in which the clusters were found, and their
            first two principal components when there are more than two features. `details` holds
            the cluster ID of every sample (`cluster_labels_before`, `cluster_labels_after`), the
            standardised features (`X_before_scaled`, `X_after_scaled`), the labels and the drift
            strength.

        Raises:
            ConfigurationError: If a parameter of the detector has a value that is not allowed.
            DimensionalityError: If a window has a wrong shape or the windows differ in the number
                of features.
            DataValidationError: If a window has wrong content.
            OptionalDependencyError: If `pyclustering` is not installed.
        """
        windows, scaled_before, scaled_after, settings = self._prepare(X_before, y_before, X_after, y_after)
        comparison = compare_windows(
            scaled_before, windows.y_before, scaled_after, windows.y_after, windows.classes, windows.feature_names, settings
        )
        tables = self._tables(comparison, windows)
        self.explanation_ = self._explanation(comparison, windows, scaled_before, scaled_after, tables)
        return self.explanation_

    def _prepare(
        self, X_before: Any, y_before: Any, X_after: Any, y_after: Any
    ) -> tuple[WindowPair, np.ndarray, np.ndarray, Settings]:
        """Validate the parameters and the windows and standardise the features with the reference window."""
        windows = self._validate_windows(X_before, y_before, X_after, y_after)
        settings = self._settings(windows.n_features)
        scaler = DataScaler(ScalingType.Standard)
        scaled_before = np.asarray(scaler.fit_transform(windows.X_before, return_df=False), dtype=float)
        scaled_after = np.asarray(scaler.transform(windows.X_after, return_df=False), dtype=float)
        return windows, scaled_before, scaled_after, settings

    def _settings(self, n_features: int) -> Settings:
        """Check the parameters and scale the centroid thresholds by the number of features.

        Raises:
            ConfigurationError: If a parameter has a value that is not allowed.
        """
        check_in_range(self.k_init, "k_init", low=1, integer=True)
        check_in_range(self.k_max, "k_max", low=self.k_init, integer=True)
        check_in_range(self.thr_clusters, "thr_clusters", low=1, integer=True)
        check_in_range(self.thr_centroid_shift, "thr_centroid_shift", low=0)
        check_in_range(self.thr_centroid_disappear, "thr_centroid_disappear", low=self.thr_centroid_shift, low_inclusive=False)
        check_in_range(self.thr_desc_stats, "thr_desc_stats", low=0)
        check_in_range(self.thr_avg_distance_to_center_change, "thr_avg_distance_to_center_change", low=0)
        check_in_range(self.decision_thr, "decision_thr", low=0, high=1)
        check_option(self.matching, ("reference", "independent"), "matching")
        if self.alpha is not None:
            check_in_range(self.alpha, "alpha", low=0, high=1, low_inclusive=False, high_inclusive=False)
        check_in_range(self.n_permutations, "n_permutations", low=0, integer=True)
        check_in_range(self.permutation_alpha, "permutation_alpha", low=0, high=1, low_inclusive=False, high_inclusive=False)
        check_in_range(self.xmeans_repeat, "xmeans_repeat", low=1, integer=True)
        check_in_range(self.novelty_quantile, "novelty_quantile", low=0, high=1, low_inclusive=False, high_inclusive=False)
        if self.random_state is not None:
            check_in_range(self.random_state, "random_state", low=0, integer=True)
        if self.n_jobs is not None:
            check_in_range(self.n_jobs, "n_jobs", integer=True)

        try:
            weights = np.array(self.weights, dtype=float)
        except (TypeError, ValueError):
            raise ConfigurationError(f"weights must be four numbers; got {self.weights!r}.") from None
        if weights.shape != (4,) or np.isnan(weights).any() or (weights < 0).any() or weights.sum() <= 0:
            raise ConfigurationError(
                f"weights must be four numbers that are not negative and not all zero; got {self.weights!r}."
            )
        weights = weights / weights.sum()

        scale = np.sqrt(n_features)
        return Settings(
            k_init=int(self.k_init),
            k_max=int(self.k_max),
            thr_clusters=int(self.thr_clusters),
            thr_centroid_shift=float(self.thr_centroid_shift * scale),
            thr_centroid_disappear=float(self.thr_centroid_disappear * scale),
            thr_desc_stats=self.thr_desc_stats,
            thr_spread=self.thr_avg_distance_to_center_change,
            weights=tuple(float(weight) for weight in weights),
            random_state=None if self.random_state is None else int(self.random_state),
            matching=self.matching,
            alpha=self.alpha,
            xmeans_repeat=int(self.xmeans_repeat),
            novelty_quantile=self.novelty_quantile,
        )

    def _permutation_strengths(
        self,
        X_before: np.ndarray,
        y_before: np.ndarray,
        X_after: np.ndarray,
        y_after: np.ndarray,
        classes: Sequence[Any],
        feature_names: Sequence[str],
        settings: Settings,
    ) -> np.ndarray:
        """Drift strength of random splits of the pooled windows within each class."""
        rng = np.random.default_rng(self.random_state)

        # All splits are drawn first, so the result does not depend on n_jobs.
        splits = []
        for _ in range(self.n_permutations):
            permuted_before = np.empty_like(X_before)
            permuted_after = np.empty_like(X_after)
            for label in classes:
                in_before, in_after = y_before == label, y_after == label
                pooled = np.vstack([X_before[in_before], X_after[in_after]])
                order = rng.permutation(len(pooled))
                n_before = int(in_before.sum())
                permuted_before[in_before] = pooled[order[:n_before]]
                permuted_after[in_after] = pooled[order[n_before:]]
            splits.append((permuted_before, permuted_after))

        fixed = (classes, feature_names, settings)
        if self.n_jobs is None or self.n_jobs == 1:
            return np.array([permuted_strength(before, y_before, after, y_after, *fixed) for before, after in splits])

        from joblib import Parallel, delayed

        strengths = Parallel(n_jobs=self.n_jobs)(
            delayed(permuted_strength)(before, y_before, after, y_after, *fixed) for before, after in splits
        )
        return np.array(strengths)

    @staticmethod
    def _tables(comparison: Comparison, windows: WindowPair) -> dict[str, pd.DataFrame]:
        """Turn the rows of a comparison into the tables of the results."""
        evidence = evidence_frame(comparison.evidence)
        evidence["cluster"] = evidence["cluster"].astype("Int64")

        centroids = pd.DataFrame(
            [
                np.full(windows.n_features, np.nan) if centroid is None else centroid
                for cluster in comparison.centroids_before
                for centroid in (comparison.centroids_before[cluster], comparison.centroids_after[cluster])
            ],
            index=pd.MultiIndex.from_product(
                [list(comparison.centroids_before), ["before", "after"]], names=["cluster", "window"]
            ),
            columns=list(windows.feature_names),
            dtype=float,
        )
        return {
            "clusters": pd.DataFrame(comparison.clusters, columns=list(CLUSTER_COLUMNS)),
            "evidence": evidence,
            "centroids": centroids,
            "criteria": pd.DataFrame(comparison.criteria),
        }

    def _explanation(
        self,
        comparison: Comparison,
        windows: WindowPair,
        scaled_before: np.ndarray,
        scaled_after: np.ndarray,
        tables: dict[str, pd.DataFrame],
    ) -> Explanation:
        return Explanation(
            self.name,
            tables=tables,
            details={
                "cluster_labels_before": comparison.labels_before,
                "cluster_labels_after": comparison.labels_after,
                "X_before_scaled": pd.DataFrame(scaled_before, columns=list(windows.feature_names)),
                "X_after_scaled": pd.DataFrame(scaled_after, columns=list(windows.feature_names)),
                "y_before": windows.y_before,
                "y_after": windows.y_after,
                "strength": comparison.strength,
            },
            plotters={
                "changes": _plot_changes,
                "clusters": _plot_clusters,
                "centroids": _plot_centroids,
                "feature_shifts": _plot_feature_shifts,
            },
        )


def _windows_and_labels(explanation: Explanation) -> tuple[Any, ...]:
    """Arguments shared by the scatter plots of the clusters per class, in their order."""
    details = explanation.details
    return (
        details["X_before_scaled"],
        details["y_before"],
        details["X_after_scaled"],
        details["y_after"],
        details["cluster_labels_before"],
        details["cluster_labels_after"],
    )


# The plotting module needs Matplotlib and seaborn, which a minimal installation lacks, so it is
# imported when a figure is asked for.
def _plot_changes(explanation: Explanation, **kwargs: Any) -> "Figure":
    from .visualization import plot_cluster_changes_by_class

    return plot_cluster_changes_by_class(*_windows_and_labels(explanation), **kwargs)


def _plot_clusters(explanation: Explanation, **kwargs: Any) -> "Figure":
    from .visualization import plot_clusters_by_class

    return plot_clusters_by_class(*_windows_and_labels(explanation), **kwargs)


def _plot_centroids(explanation: Explanation, **kwargs: Any) -> "Figure":
    from .visualization import plot_centers_shift

    details = explanation.details
    return plot_centers_shift(
        details["X_before_scaled"],
        details["X_after_scaled"],
        details["cluster_labels_before"],
        details["cluster_labels_after"],
        **kwargs,
    )


def _plot_feature_shifts(explanation: Explanation, **kwargs: Any) -> "Figure":
    from .visualization import plot_feature_shift_heatmap

    return plot_feature_shift_heatmap(explanation, **kwargs)
