"""Tables that say what a cluster detection found, one row per cluster or per feature of a cluster."""

import numpy as np
import pandas as pd

from stride.exceptions import DataValidationError
from stride.results import DetectionResult
from stride.validation import check_in_range

from .statistics import STATISTICS

__all__ = ["CLUSTER_CHANGE_COLUMNS", "applied_threshold", "statistic_shifts", "summarize_cluster_changes"]

CLUSTER_CHANGE_COLUMNS: tuple[str, ...] = (
    "class",
    "cluster",
    "changes",
    "n_before",
    "n_after",
    "share_before",
    "share_after",
    "centroid_shift",
    "spread_change",
    "key_features",
)
"""Columns of the table of `summarize_cluster_changes`, in this order."""


def applied_threshold(result: DetectionResult, measure: str) -> float:
    """Return the threshold a cluster detection applied to one of its measures.

    Args:
        result: Result of `ClusterDriftDetector.detect`.
        measure: Name of the measure in the evidence, for example `"centroid_shift"`, `"spread"`
            or `"mean"`.

    Returns:
        The threshold, as recorded in the evidence.

    Raises:
        DataValidationError: If the evidence has no row for the measure.
    """
    thresholds = result.evidence.loc[result.evidence["measure"] == measure, "threshold"]
    if thresholds.empty:
        raise DataValidationError(f"The evidence of the result has no measure {measure!r}.")
    return float(thresholds.iloc[0])


def _format_shift(feature: object, value: float, statistic: str | None = None) -> str:
    """Write a shift as `"X1 +0.92σ"`, with the statistic when it is not the mean: `"X1 std −0.31σ"`."""
    name = f"{feature} {statistic}" if statistic and statistic != "mean" else f"{feature}"
    return f"{name} {value:+.2f}σ".replace("-", "−")


def _changed_features(result: DetectionResult, cluster: int, top_features: int) -> str:
    """Name the features of a tracked cluster whose statistics changed beyond the threshold, largest change first.

    The change of the mean is reported when it exceeds the threshold; otherwise the largest
    flagged change of another statistic.
    """
    evidence = result.evidence
    flagged = evidence[(evidence["cluster"] == cluster) & evidence["measure"].isin(STATISTICS) & evidence["flagged"]]
    changes = []
    for feature, rows in flagged.groupby("feature", sort=False):
        shifts = dict(zip(rows["measure"], rows["value"]))
        statistic = "mean" if "mean" in shifts else max(shifts, key=lambda name: abs(shifts[name]))
        changes.append((feature, statistic, shifts[statistic]))
    changes.sort(key=lambda change: abs(change[2]), reverse=True)
    return ", ".join(_format_shift(feature, value, statistic) for feature, statistic, value in changes[:top_features])


def _cluster_location(result: DetectionResult, cluster: int, top_features: int) -> str:
    """Name the features in which a cluster lies furthest from the mean of its class in the first window."""
    clusters, centroids = result.details["clusters"], result.details["centroids"]
    row = clusters.set_index("cluster").loc[cluster]
    in_class = clusters[(clusters["class"] == row["class"]) & (clusters["n_before"] > 0)]
    if in_class.empty:
        return ""
    before = centroids.xs("before", level="window")
    sizes = in_class["n_before"].to_numpy(dtype=float)
    class_mean = (before.loc[in_class["cluster"]].to_numpy() * sizes[:, None]).sum(axis=0) / sizes.sum()
    center = centroids.loc[(cluster, "before" if row["n_before"] > 0 else "after")].to_numpy()
    offset = center - class_mean
    threshold = applied_threshold(result, "mean")
    order = [i for i in np.argsort(-np.abs(offset))[:top_features] if abs(offset[i]) > threshold]
    return ", ".join(_format_shift(centroids.columns[i], offset[i]) for i in order)


def summarize_cluster_changes(
    result: DetectionResult,
    top_features: int = 3,
    min_share_change: float = 0.05,
) -> pd.DataFrame:
    """Say for every cluster what changed between the two windows.

    Args:
        result: Result of `ClusterDriftDetector.detect`.
        top_features: Largest number of features named per cluster.
        min_share_change: A cluster grew or shrank when its share of the class at least doubled or
            halved and changed by at least this much (0.05 is five percentage points).

    Returns:
        One row per cluster with the columns `CLUSTER_CHANGE_COLUMNS`:

        - `class`, `cluster`: the class and the number of the cluster;
        - `changes`: what was found, separated by commas: `appeared` or `disappeared`, or for a
            cluster present in both windows any of `moved` (or `statistics changed` when only
            statistics of single features changed), `wider` or `narrower`, `grew` or `shrank`;
            `unchanged` when nothing was found;
        - `n_before`, `n_after`: samples of the cluster in the two windows;
        - `share_before`, `share_after`: its share of the samples of the class;
        - `centroid_shift`, `spread_change`: distance between the centroids in standardized
            features and relative change of the spread; missing unless the cluster is present in
            both windows;
        - `key_features`: for a cluster present in both windows the features whose statistics
            changed most, in standard deviations (the mean unless another statistic is named); for
            an appeared or disappeared cluster the features in which it lies furthest from the
            mean of its class in the first window.

        The rows are grouped by class in the order of the evidence. Within a class the appeared
        and disappeared clusters come first, then the clusters with the most changes.

    Raises:
        ConfigurationError: If `top_features` or `min_share_change` is out of range.
    """
    check_in_range(top_features, "top_features", low=0, integer=True)
    check_in_range(min_share_change, "min_share_change", low=0.0, high=1.0)

    evidence = result.evidence
    class_order = {label: i for i, label in enumerate(evidence.loc[evidence["measure"] == "cluster_count", "class"])}
    rows = []
    for cluster in result.details["clusters"].to_dict("records"):
        number = int(cluster["cluster"])
        share_before, share_after = cluster["share_before"], cluster["share_after"]
        row = {
            "class": cluster["class"],
            "cluster": number,
            "n_before": cluster["n_before"],
            "n_after": cluster["n_after"],
            "share_before": share_before,
            "share_after": share_after,
            "centroid_shift": np.nan,
            "spread_change": np.nan,
        }
        if cluster["status"] != "tracked":
            changes = [cluster["status"]]
            row["key_features"] = _cluster_location(result, number, top_features)
            severity = 1e6 + cluster["n_before"] + cluster["n_after"]
        else:
            changes = []
            if cluster["centroid_flagged"]:
                changes.append("moved")
            if not changes and cluster["statistics_flagged"] > 0:
                changes.append("statistics changed")
            if cluster["spread_flagged"]:
                changes.append("wider" if cluster["spread_change"] > 0 else "narrower")
            if abs(share_after - share_before) >= min_share_change:
                if share_after >= 2 * share_before:
                    changes.append("grew")
                elif share_after <= share_before / 2:
                    changes.append("shrank")
            row["centroid_shift"] = cluster["centroid_shift"]
            row["spread_change"] = cluster["spread_change"]
            row["key_features"] = _changed_features(result, number, top_features)
            severity = len(changes) * 1e3 + cluster["centroid_shift"]
        row["changes"] = ", ".join(changes) or "unchanged"
        row["_class_order"] = class_order[cluster["class"]]
        row["_severity"] = severity
        rows.append(row)

    columns = list(CLUSTER_CHANGE_COLUMNS)
    table = pd.DataFrame(rows, columns=[*columns, "_class_order", "_severity"])
    table = table.sort_values(["_class_order", "_severity", "cluster"], ascending=[True, False, True])
    return table[columns].reset_index(drop=True)


def statistic_shifts(result: DetectionResult) -> pd.DataFrame:
    """Return the change of the statistics of every feature for the clusters present in both windows.

    Args:
        result: Result of `ClusterDriftDetector.detect`.

    Returns:
        One row per cluster and feature with the columns `cluster`, `feature` and one column per
        statistic (`mean`, `median`, `std`): the change between the windows in standard deviations
        of the feature. Empty when no cluster is present in both windows.
    """
    clusters = result.details["clusters"]
    tracked = clusters.loc[clusters["status"] == "tracked", "cluster"]
    evidence = result.evidence
    rows = evidence[evidence["cluster"].isin(tracked) & evidence["measure"].isin(STATISTICS)]
    columns = ["cluster", "feature", *STATISTICS]
    if rows.empty:
        return pd.DataFrame(columns=columns)
    table = rows.pivot(index=["cluster", "feature"], columns="measure", values="value")
    table = table.loc[list(dict.fromkeys(zip(rows["cluster"], rows["feature"]))), list(STATISTICS)].reset_index()
    table.columns = columns
    return table.astype({"cluster": int, "feature": str})
