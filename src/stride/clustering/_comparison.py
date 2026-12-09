"""Comparison of the clusters of two windows: the computation behind `ClusterDriftDetector`.

The functions take arrays and settings and keep no state. One permuted split of the windows is
therefore evaluated by the same code as the observed windows, in this process or in a worker.
"""

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy.stats import norm

from .matching import assign_to_reference, map_new_clusters_to_old, merge_clusters
from .statistics import STATISTICS, calculate_shift_significance, feature_statistics
from .xmeans import run_xmeans

CRITERIA: dict[str, tuple[str, ...]] = {
    "cluster_count": ("cluster_count",),
    "statistics": STATISTICS,
    "centroid_shift": ("centroid_shift",),
    "spread": ("spread",),
}
"""The four criteria in the order of `weights`, each with the measures of the evidence it counts."""


@dataclass(frozen=True)
class Settings:
    """Parameters of one comparison, with the centroid thresholds already scaled by the number of features."""

    k_init: int
    k_max: int
    thr_clusters: int
    thr_centroid_shift: float
    thr_centroid_disappear: float
    thr_desc_stats: float
    thr_spread: float
    weights: tuple[float, ...]
    random_state: int | None
    matching: str
    alpha: float | None
    xmeans_repeat: int
    novelty_quantile: float


@dataclass(frozen=True)
class Comparison:
    """Result of one comparison, as plain rows; the detector turns them into tables.

    Attributes:
        labels_before: Cluster ID of every sample of the reference window.
        labels_after: Cluster ID of every sample of the detection window.
        evidence: One mapping per measurement, with the keys of an evidence table.
        clusters: One mapping per cluster.
        centroids_before: Centroid per cluster ID in the reference window, None when it has no samples there.
        centroids_after: Centroid per cluster ID in the detection window, None when it has no samples there.
        criteria: One mapping per criterion with its counts and weights.
        strength: Weighted share of the flagged measurements.
    """

    labels_before: np.ndarray
    labels_after: np.ndarray
    evidence: list[dict[str, Any]]
    clusters: list[dict[str, Any]]
    centroids_before: dict[int, np.ndarray | None]
    centroids_after: dict[int, np.ndarray | None]
    criteria: list[dict[str, Any]]
    strength: float


def cluster_windows(
    X_before: np.ndarray,
    y_before: np.ndarray,
    X_after: np.ndarray,
    y_after: np.ndarray,
    classes: Sequence[Any],
    settings: Settings,
) -> tuple[np.ndarray, np.ndarray]:
    """Cluster both windows within every class and give the clusters IDs that are valid in both.

    The clusters of the reference window are numbered 0 to n - 1, grouped by class. A cluster of
    the detection window that continues a reference cluster has its ID; the others follow from n.

    Args:
        X_before: Standardised features of the reference window.
        y_before: Labels of the reference window.
        X_after: Standardised features of the detection window.
        y_after: Labels of the detection window.
        classes: Labels found in either window. The order fixes the numbering of the clusters.
        settings: Parameters of the comparison.

    Returns:
        Tuple of the cluster IDs of the samples of the reference window and of the detection window.
    """
    if settings.matching == "reference":
        labels_before, labels_after = _cluster_reference(X_before, y_before, X_after, y_after, classes, settings)
    else:
        labels_before, labels_after = _cluster_independent(X_before, y_before, X_after, y_after, classes, settings)
    return _renumber_clusters(labels_before, labels_after)


def _xmeans(X: np.ndarray, settings: Settings) -> tuple[np.ndarray, list[list[int]]]:
    return run_xmeans(X, settings.k_init, settings.k_max, settings.random_state, settings.xmeans_repeat)


def _cluster_reference(
    X_before: np.ndarray,
    y_before: np.ndarray,
    X_after: np.ndarray,
    y_after: np.ndarray,
    classes: Sequence[Any],
    settings: Settings,
) -> tuple[np.ndarray, np.ndarray]:
    """Cluster the reference window and assign the detection window to its clusters."""
    labels_before = np.zeros(len(y_before), dtype=int)
    labels_after = np.zeros(len(y_after), dtype=int)
    offset = 0
    for label in classes:
        in_before, in_after = y_before == label, y_after == label
        X_before_cl, X_after_cl = X_before[in_before], X_after[in_after]

        centers_before, clusters_before = _xmeans(X_before_cl, settings)
        _, clusters_after = _xmeans(X_after_cl, settings)

        local_before, local_after, appeared, _ = assign_to_reference(
            X_before_cl,
            centers_before,
            clusters_before,
            X_after_cl,
            clusters_after,
            novelty_quantile=settings.novelty_quantile,
            alpha=settings.alpha if settings.alpha is not None else 0.01,
        )
        labels_before[in_before] = local_before + offset
        labels_after[in_after] = local_after + offset
        offset += len(centers_before) + len(appeared)
    return labels_before, labels_after


def _cluster_independent(
    X_before: np.ndarray,
    y_before: np.ndarray,
    X_after: np.ndarray,
    y_after: np.ndarray,
    classes: Sequence[Any],
    settings: Settings,
) -> tuple[np.ndarray, np.ndarray]:
    """Cluster both windows separately and match their centroids with the Hungarian algorithm."""
    clusters_before_all, clusters_after_all, maps = [], [], []
    for label in classes:
        centers_before, clusters_before = _xmeans(X_before[y_before == label], settings)
        centers_after, clusters_after = _xmeans(X_after[y_after == label], settings)

        maps.append(map_new_clusters_to_old(centers_before, centers_after, settings.thr_centroid_disappear))
        clusters_before_all.append(clusters_before)
        clusters_after_all.append(clusters_after)

    labels_before = merge_clusters(clusters_before_all, y_before, classes)
    labels_after = merge_clusters(clusters_after_all, y_after, classes, maps=maps)
    return labels_before, labels_after


def _renumber_clusters(labels_before: np.ndarray, labels_after: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Number the clusters of the reference window 0..n-1 and those found only in the detection window from n.

    The relative order of the original IDs (grouped by class) is kept within both groups.
    """
    before_ids = np.unique(labels_before)
    after_only = np.setdiff1d(np.unique(labels_after), before_ids)
    mapping = {int(k): i for i, k in enumerate(np.concatenate([before_ids, after_only]))}
    renumber = np.vectorize(lambda k: mapping[int(k)], otypes=[int])
    return (
        renumber(labels_before) if len(labels_before) else np.asarray(labels_before, dtype=int),
        renumber(labels_after) if len(labels_after) else np.asarray(labels_after, dtype=int),
    )


def _spread(points: np.ndarray, center: np.ndarray) -> float:
    """Mean distance of the samples of a cluster to its centroid."""
    return float(np.linalg.norm(points - center, axis=1).mean())


def _p_value(z: float) -> float:
    """Two-sided p-value of a z-score; missing for a missing score."""
    return float("nan") if np.isnan(z) else float(2 * norm.sf(abs(z)))


def compare_windows(
    X_before: np.ndarray,
    y_before: np.ndarray,
    X_after: np.ndarray,
    y_after: np.ndarray,
    classes: Sequence[Any],
    feature_names: Sequence[str],
    settings: Settings,
) -> Comparison:
    """Cluster two windows within every class and measure how the clusters changed.

    Args:
        X_before: Standardised features of the reference window.
        y_before: Labels of the reference window.
        X_after: Standardised features of the detection window.
        y_after: Labels of the detection window.
        classes: Labels found in either window.
        feature_names: Names of the features.
        settings: Parameters of the comparison.

    Returns:
        The cluster IDs of the samples, the measurements, the clusters and the drift strength.
    """
    labels_before, labels_after = cluster_windows(X_before, y_before, X_after, y_after, classes, settings)
    return measure_clusters(
        X_before, y_before, X_after, y_after, labels_before, labels_after, classes, feature_names, settings
    )


def measure_clusters(
    X_before: np.ndarray,
    y_before: np.ndarray,
    X_after: np.ndarray,
    y_after: np.ndarray,
    labels_before: np.ndarray,
    labels_after: np.ndarray,
    classes: Sequence[Any],
    feature_names: Sequence[str],
    settings: Settings,
) -> Comparison:
    """Measure how the given clusters of every class changed between two windows.

    Four criteria are evaluated. The number of clusters that appeared or disappeared is measured
    once per class. The other three are measured for the clusters that have samples in both
    windows: the shift of the centroid, the change of the mean, the median and the standard
    deviation of every feature, and the change of the mean distance of the samples to the centroid.
    A cluster that appeared or disappeared has these measurements too, with a missing value, so a
    structural change is counted once and not once per criterion.

    Args:
        X_before: Standardised features of the reference window.
        y_before: Labels of the reference window.
        X_after: Standardised features of the detection window.
        y_after: Labels of the detection window.
        labels_before: Cluster ID of every sample of the reference window. A cluster belongs to
            one class, and a cluster of the detection window that continues a reference cluster
            has its ID.
        labels_after: Cluster ID of every sample of the detection window.
        classes: Labels found in either window.
        feature_names: Names of the features.
        settings: Parameters of the comparison.

    Returns:
        The cluster IDs of the samples, the measurements, the clusters and the drift strength.
    """
    ids = sorted(set(labels_before.tolist()) | set(labels_after.tolist()))

    members = {k: (X_before[labels_before == k], X_after[labels_after == k]) for k in ids}
    centroids_before = {k: (np.mean(a, axis=0) if len(a) else None) for k, (a, _) in members.items()}
    centroids_after = {k: (np.mean(b, axis=0) if len(b) else None) for k, (_, b) in members.items()}
    tracked = [k for k in ids if centroids_before[k] is not None and centroids_after[k] is not None]

    significance = None
    z_critical = np.inf
    if settings.alpha is not None:
        significance = calculate_shift_significance(X_before, X_after, labels_before, labels_after, tracked, feature_names)
        z_critical = float(norm.isf(settings.alpha / 2))

    def significant(z: float) -> bool:
        return significance is None or bool(np.isfinite(z) and abs(z) > z_critical) or bool(np.isinf(z))

    evidence: list[dict[str, Any]] = []
    clusters: list[dict[str, Any]] = []
    for label in classes:
        in_before, in_after = y_before == label, y_after == label
        ids_before = set(labels_before[in_before].tolist())
        ids_after = set(labels_after[in_after].tolist())
        n_class_before, n_class_after = int(in_before.sum()), int(in_after.sum())

        changed = len(ids_before ^ ids_after)
        evidence.append(
            {
                "class": label,
                "feature": None,
                "measure": "cluster_count",
                "value": float(changed),
                "flagged": changed >= settings.thr_clusters,
                "cluster": None,
                "before": float(len(ids_before)),
                "after": float(len(ids_after)),
                "threshold": float(settings.thr_clusters),
                "p_value": np.nan,
            }
        )

        for k in sorted(ids_before | ids_after):
            a, b = members[k]
            # A centroid is None exactly when the cluster has no samples in that window.
            center_before, center_after = centroids_before[k], centroids_after[k]
            is_tracked = center_before is not None and center_after is not None
            tests = significance[k] if significance is not None and is_tracked else None

            def row(measure: str, feature: str | None, value: float, flagged: bool, **more: Any) -> dict[str, Any]:
                # The function is called only within this iteration, so it sees the current label and cluster.
                base = {"class": label, "feature": feature, "measure": measure, "value": value, "flagged": flagged}  # noqa: B023
                return {**base, "cluster": k, "before": np.nan, "after": np.nan, "p_value": np.nan, **more}  # noqa: B023

            distance, centroid_flagged = np.nan, False
            if center_before is not None and center_after is not None:
                distance = float(np.linalg.norm(center_after - center_before))
                centroid_flagged = bool(distance > settings.thr_centroid_shift) and (
                    tests is None or bool(tests["centroid_p"] < settings.alpha)
                )
            evidence.append(
                row(
                    "centroid_shift",
                    None,
                    distance,
                    centroid_flagged,
                    threshold=settings.thr_centroid_shift,
                    p_value=tests["centroid_p"] if tests is not None else np.nan,
                )
            )

            before_stats, after_stats = feature_statistics(a), feature_statistics(b)
            n_statistics_flagged = 0
            for j, feature in enumerate(feature_names):
                for statistic in STATISTICS:
                    old, new = before_stats[statistic][j], after_stats[statistic][j]
                    change = new - old
                    z = tests["stats_z"][feature][statistic] if tests is not None else np.nan
                    flagged = bool(not np.isnan(change) and abs(change) > settings.thr_desc_stats and significant(z))
                    n_statistics_flagged += flagged
                    evidence.append(
                        row(
                            statistic,
                            feature,
                            float(change),
                            flagged,
                            before=float(old),
                            after=float(new),
                            threshold=settings.thr_desc_stats,
                            p_value=_p_value(z),
                        )
                    )

            spread_before = _spread(a, center_before) if center_before is not None else np.nan
            spread_after = _spread(b, center_after) if center_after is not None else np.nan
            spread_change, spread_flagged, z = np.nan, False, np.nan
            if is_tracked:
                # A cluster of one sample has no spread; its change is then given in absolute terms.
                spread_change = (spread_after - spread_before) / (spread_before if spread_before >= 1e-10 else 1.0)
                z = tests["dispersion_z"] if tests is not None else np.nan
                spread_flagged = bool(abs(spread_change) > settings.thr_spread) and significant(z)
            evidence.append(
                row(
                    "spread",
                    None,
                    spread_change,
                    spread_flagged,
                    before=spread_before,
                    after=spread_after,
                    threshold=settings.thr_spread,
                    p_value=_p_value(z),
                )
            )

            clusters.append(
                {
                    "cluster": k,
                    "class": label,
                    "status": "tracked" if is_tracked else ("disappeared" if len(a) else "appeared"),
                    "n_before": len(a),
                    "n_after": len(b),
                    "share_before": len(a) / max(n_class_before, 1),
                    "share_after": len(b) / max(n_class_after, 1),
                    "centroid_shift": distance,
                    "centroid_flagged": centroid_flagged,
                    "spread_before": spread_before,
                    "spread_after": spread_after,
                    "spread_change": spread_change,
                    "spread_flagged": spread_flagged,
                    "statistics_flagged": n_statistics_flagged,
                }
            )

    criteria, strength = drift_strength(evidence, settings.weights)
    clusters.sort(key=lambda cluster: cluster["cluster"])
    return Comparison(labels_before, labels_after, evidence, clusters, centroids_before, centroids_after, criteria, strength)


def drift_strength(evidence: Sequence[dict[str, Any]], weights: Sequence[float]) -> tuple[list[dict[str, Any]], float]:
    """Combine the measurements into the drift strength.

    Every criterion contributes the share of its measurements that are flagged. A criterion
    without any measurement (no cluster has samples in both windows, so there is no centroid shift
    to measure) is left out and the weights of the others are scaled to sum to one.

    Args:
        evidence: The measurements; one with a missing value was not taken and is not counted.
        weights: Weights of the criteria in the order of `CRITERIA`, summing to one.

    Returns:
        Tuple of one mapping per criterion (its weight, the weight used, the number of
        measurements, the number flagged and their share) and the drift strength.
    """
    criterion_of = {measure: i for i, measures in enumerate(CRITERIA.values()) for measure in measures}
    flagged = np.zeros(len(CRITERIA))
    evaluated = np.zeros(len(CRITERIA))
    for row in evidence:
        if not np.isnan(row["value"]):
            evaluated[criterion_of[row["measure"]]] += 1
            flagged[criterion_of[row["measure"]]] += bool(row["flagged"])

    used = np.where(evaluated > 0, np.asarray(weights, dtype=float), 0.0)
    effective = used / used.sum() if used.sum() > 0 else used
    shares = flagged / np.maximum(evaluated, 1)
    strength = float(shares @ effective)
    criteria = [
        {
            "criterion": criterion,
            "weight": float(weights[i]),
            "effective_weight": float(effective[i]),
            "n_evaluated": int(evaluated[i]),
            "n_flagged": int(flagged[i]),
            "flagged_share": float(shares[i]) if evaluated[i] else np.nan,
        }
        for i, criterion in enumerate(CRITERIA)
    ]
    return criteria, strength


def permuted_strength(
    X_before: np.ndarray,
    y_before: np.ndarray,
    X_after: np.ndarray,
    y_after: np.ndarray,
    classes: Sequence[Any],
    feature_names: Sequence[str],
    settings: Settings,
) -> float:
    """Drift strength of one permuted split of the windows."""
    return compare_windows(X_before, y_before, X_after, y_after, classes, feature_names, settings).strength
