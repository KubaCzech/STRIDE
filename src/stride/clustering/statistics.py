"""Statistics of clusters in two windows and the significance of their changes.

The functions take the features of two windows together with the cluster ID of every sample, as
`ClusterDriftDetector` reports them, and keep no state.
"""

from collections.abc import Iterable, Sequence

import numpy as np
import pandas as pd

__all__ = ["STATISTICS", "calculate_shift_significance", "cluster_statistics", "feature_statistics"]

STATISTICS: tuple[str, ...] = ("mean", "median", "std")
"""Statistics computed for every feature of a cluster."""


def feature_statistics(points: np.ndarray) -> dict[str, np.ndarray]:
    """Compute the mean, the median and the standard deviation of every feature of one cluster.

    Args:
        points: Samples of the cluster, of shape `(n_samples, n_features)`.

    Returns:
        Mapping from the name of the statistic to one value per feature. All values are missing
        for a cluster without samples, and the standard deviation (with `n - 1` in the
        denominator) is missing for a cluster of one sample.
    """
    points = np.asarray(points, dtype=float)
    missing = np.full(points.shape[1], np.nan)
    if len(points) == 0:
        return {"mean": missing, "median": missing, "std": missing}
    return {
        "mean": points.mean(axis=0),
        "median": np.median(points, axis=0),
        "std": points.std(axis=0, ddof=1) if len(points) > 1 else missing,
    }


def cluster_statistics(
    X_before: np.ndarray | pd.DataFrame,
    X_after: np.ndarray | pd.DataFrame,
    cluster_labels_before: Sequence[int],
    cluster_labels_after: Sequence[int],
    feature_names: Sequence[str] | None = None,
) -> pd.DataFrame:
    """Compute the statistics of every feature per cluster in two windows, and their change.

    Args:
        X_before: Features of the reference window, of shape `(n_before, n_features)`.
        X_after: Features of the detection window, of shape `(n_after, n_features)`.
        cluster_labels_before: Cluster ID of every sample of the reference window.
        cluster_labels_after: Cluster ID of every sample of the detection window.
        feature_names: Names of the features. By default the columns of `X_before` when it is a
            data frame, otherwise `x0`, `x1`, ...

    Returns:
        Data frame with one row per cluster, feature and statistic and the columns `cluster`,
        `feature`, `statistic`, `before`, `after` and `change` (`after - before`). A value is
        missing when the cluster has no samples in that window; the change is then missing too.

    Examples:
        >>> result = detector.detect(X_before, y_before, X_after, y_after)
        >>> labels_before = result.details["cluster_labels_before"]
        >>> labels_after = result.details["cluster_labels_after"]
        >>> cluster_statistics(X_before, X_after, labels_before, labels_after)
    """
    if feature_names is None:
        feature_names = list(X_before.columns) if isinstance(X_before, pd.DataFrame) else None
    points_before, points_after = np.asarray(X_before, dtype=float), np.asarray(X_after, dtype=float)
    if feature_names is None:
        feature_names = [f"x{i}" for i in range(points_before.shape[1])]
    labels_before, labels_after = np.asarray(cluster_labels_before), np.asarray(cluster_labels_after)

    rows = []
    for cluster in sorted(set(labels_before.tolist()) | set(labels_after.tolist())):
        before = feature_statistics(points_before[labels_before == cluster])
        after = feature_statistics(points_after[labels_after == cluster])
        for j, feature in enumerate(feature_names):
            for statistic in STATISTICS:
                old, new = float(before[statistic][j]), float(after[statistic][j])
                rows.append(
                    {
                        "cluster": cluster,
                        "feature": feature,
                        "statistic": statistic,
                        "before": old,
                        "after": new,
                        "change": new - old,
                    }
                )
    return pd.DataFrame(rows, columns=["cluster", "feature", "statistic", "before", "after", "change"])


def calculate_shift_significance(
    X_old: np.ndarray,
    X_new: np.ndarray,
    cluster_labels_old: np.ndarray,
    cluster_labels_new: np.ndarray,
    clusters: Iterable[int],
    columns: Sequence[str],
) -> dict[int, dict]:
    r"""Two-sample test statistics for the per-cluster shifts.

    The thresholds on centroid shift, descriptive statistics and dispersion are
    in absolute units, but the noise of these estimates shrinks with the cluster
    size: a 0.2-sigma change of the mean is noise for 10 samples and a clear
    signal for 500. This function provides the matching standard-error-scaled
    statistics so that a change can be required to be both large *and*
    statistically significant.

    For a cluster with samples $A$ (old) and $B$ (new):

    * **centroid** — $\chi^2 = \sum_f \Delta_f^2 / (s_{A,f}^2/n_A + s_{B,f}^2/n_B)$
      with $d$ degrees of freedom; its upper-tail p-value is returned;
    * **mean / median / std** — Welch-type z-scores using the standard errors
      $s/\sqrt{n}$, $1.2533\,s/\sqrt{n}$ and $s/\sqrt{2(n-1)}$;
    * **dispersion** — Welch z-score of the mean sample-to-centroid distance.

    Statistics are `NaN` when a cluster has fewer than two samples in a block.

    Args:
        X_old: Feature matrix of the old data block.
        X_new: Feature matrix of the new data block.
        cluster_labels_old: Global cluster label per sample in the old block.
        cluster_labels_new: Global cluster label per sample in the new block.
        clusters: Cluster IDs present in both blocks.
        columns: Feature names, used as keys of `stats_z`.

    Returns:
        Nested dictionary of `{cluster: {"centroid_p": float, "stats_z": {feature: {stat: float}}, "dispersion_z": float}}`.
    """
    from scipy.stats import chi2

    def _welch_z(diff: np.ndarray, var_a: np.ndarray, var_b: np.ndarray) -> np.ndarray:
        se = np.sqrt(var_a + var_b)
        with np.errstate(divide="ignore", invalid="ignore"):
            return np.where(se > 0, diff / np.where(se > 0, se, 1.0), np.where(diff == 0, 0.0, np.inf) * np.sign(diff))

    result: dict = {}
    for k in clusters:
        A = X_old[cluster_labels_old == k]
        B = X_new[cluster_labels_new == k]
        n_a, n_b = len(A), len(B)
        if n_a < 2 or n_b < 2:
            nan_stats = {f: {"mean": np.nan, "median": np.nan, "std": np.nan} for f in columns}
            result[k] = {"centroid_p": np.nan, "stats_z": nan_stats, "dispersion_z": np.nan}
            continue

        s_a, s_b = A.std(axis=0, ddof=1), B.std(axis=0, ddof=1)
        mean_diff = B.mean(axis=0) - A.mean(axis=0)
        var_mean_a, var_mean_b = s_a**2 / n_a, s_b**2 / n_b

        z_mean = _welch_z(mean_diff, var_mean_a, var_mean_b)
        z_median = _welch_z(np.median(B, axis=0) - np.median(A, axis=0), 1.2533**2 * var_mean_a, 1.2533**2 * var_mean_b)
        z_std = _welch_z(s_b - s_a, s_a**2 / (2 * (n_a - 1)), s_b**2 / (2 * (n_b - 1)))

        statistic = float(np.sum(np.where(np.isfinite(z_mean), z_mean, 0.0) ** 2))
        centroid_p = 0.0 if np.isinf(z_mean).any() else float(chi2.sf(statistic, df=A.shape[1]))

        d_a = np.linalg.norm(A - A.mean(axis=0), axis=1)
        d_b = np.linalg.norm(B - B.mean(axis=0), axis=1)
        z_disp = float(_welch_z(d_b.mean() - d_a.mean(), d_a.var(ddof=1) / n_a, d_b.var(ddof=1) / n_b))

        result[k] = {
            "centroid_p": centroid_p,
            "stats_z": {
                f: {"mean": float(z_mean[i]), "median": float(z_median[i]), "std": float(z_std[i])}
                for i, f in enumerate(columns)
            },
            "dispersion_z": z_disp,
        }
    return result
