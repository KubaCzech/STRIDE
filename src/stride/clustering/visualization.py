"""Figures of the clusters of two windows and of the results of `ClusterDriftDetector`.

Every function returns the Matplotlib figure and does not show it.
"""

import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

from functools import wraps
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.figure import Figure
from typing import Mapping, Sequence, Union, Callable
from matplotlib.colors import ListedColormap, BoundaryNorm
from stride.common import DataDimensionsReducer, ReducerType
from stride.exceptions import DataValidationError
from stride.plotting._axes import figure_and_axes
from stride.plotting._labels import format_class_label
from stride.results import DetectionResult, Explanation

from .statistics import STATISTICS

__all__ = [
    "cluster_color",
    "plot_centers_shift",
    "plot_cluster_changes_by_class",
    "plot_cluster_fate",
    "plot_clustering_heatmap",
    "plot_clusters_by_class",
    "plot_drift_clustered",
    "plot_feature_shift_heatmap",
    "plot_permutation_histogram",
    "plot_permutation_tests",
]


colors = [
    "#1f77b4",  # blue
    "#ff7f0e",  # orange
    "#2ca02c",  # green
    "#d62728",  # red
    "#9467bd",  # purple
    "#8c564b",  # brown
    "#e377c2",  # pink
    "#7f7f7f",  # gray
    "#bcbd22",  # yellow-green
    "#17becf",  # cyan
    "#aec7e8",  # light blue
    "#ffbb78",  # light orange
    "#98df8a",  # light green
    "#ff9896",  # light red
    "#c5b0d5",  # light purple
    "#c49c94",  # light brown
    "#f7b6d2",  # light pink
    "#c7c7c7",  # light gray
    "#dbdb8d",  # light yellow-green
    "#9edae5",  # light cyan
]

color_map = {i: colors[i] for i in range(len(colors))}

# Colours of the cluster states in :func:`plot_cluster_fate`.
FATE_COLORS = {"tracked": "#c7c7c7", "disappeared": "#1f77b4", "appeared": "#ff7f0e"}

# Cell colours of :func:`plot_clustering_heatmap`.
WITHIN_COLOR = "#dfe6e9"
DRIFT_COLOR = "#e74c3c"
MISSING_COLOR = "#7f8c8d"


def cluster_color(label: int) -> str:
    """Colour of a cluster ID; the palette repeats for IDs beyond its length."""
    return colors[int(label) % len(colors)]


def _axis_labels(X) -> tuple[str, str]:
    """Names of the two plotted dimensions: feature names, or "Component i" after dimensionality reduction."""
    columns = list(X.columns) if isinstance(X, pd.DataFrame) else ["component_1", "component_2"]
    return tuple(
        str(c).replace("component_", "Component ") if str(c).startswith("component_") else str(c) for c in columns[:2]
    )


def _reduce_dimensions(
    n_components: int = 2,
    reducer: ReducerType = ReducerType.PCA,
) -> Callable:
    """
    Decorator to automatically reduce the dimensionality of pandas DataFrame arguments
    passed to the decorated function.

    The decorator:
    - Detects positional and keyword arguments of type `pd.DataFrame`
    - Reduces the number of columns to `n_components` if the DataFrame has more columns
    - Uses a single shared reducer (lazy initialization)
    - Applies `fit_transform` on the first occurrence of a DataFrame, then `transform` for subsequent ones

    Non-DataFrame arguments are passed through unchanged.

    Args:
        n_components: Target number of dimensions (columns) after reduction.
            If the DataFrame has columns less than or equal to `n_components`, no reduction is performed.
        reducer: Type of dimensionality reduction algorithm used by `DataDimensionsReducer` (e.g., PCA, UMAP, t-SNE).

    Returns:
        A decorator that automatically transforms DataFrame arguments before calling the function.
    """

    def decorator(func):
        @wraps(func)
        def wrapper(*args, **kwargs):
            ddr = None  # lazy init

            def reduce_df(X):
                nonlocal ddr
                if not isinstance(X, pd.DataFrame):
                    return X

                if X.shape[1] <= n_components:
                    return X

                if ddr is None:
                    ddr = DataDimensionsReducer(reducer_type=reducer, n_components=n_components)
                    return ddr.fit_transform(X, return_df=True)

                return ddr.transform(X, return_df=True)

            # positional args
            new_args = [reduce_df(arg) for arg in args]

            # keyword args
            for k, v in kwargs.items():
                kwargs[k] = reduce_df(v)

            return func(*new_args, **kwargs)

        return wrapper

    return decorator


def _plot_clusters(X: pd.DataFrame, labels: Sequence[Union[float, int]], title: str) -> None:
    """Plot clusters with different colors for 2D data.

    Args:
        X: Data points to plot.
        labels: Cluster labels for each data point.
        title: Title of the plot. Usually indicating before or after drift.
    """
    xlabel, ylabel = _axis_labels(X)
    if hasattr(X, "values"):
        X = X.values
    if hasattr(labels, "values"):
        labels = labels.values

    # Ensure labels are integers
    if labels.dtype.kind == "f":
        labels = labels.astype(int)

    unique_labels = sorted(np.unique(labels))

    for ul in unique_labels:
        color = cluster_color(ul)
        plt.scatter(X[labels == ul, 0], X[labels == ul, 1], color=color, label=f"Cluster {ul}", s=30)

    plt.title(title)
    plt.xlabel(xlabel)
    plt.ylabel(ylabel)
    plt.legend()


@_reduce_dimensions()
def plot_drift_clustered(
    X_before: pd.DataFrame,
    X_after: pd.DataFrame,
    cluster_labels_before: Sequence[Union[int, float]],
    cluster_labels_after: Sequence[Union[int, float]],
    save: str | None = None,
) -> Figure:
    """Plot clusters from first and second data block to visualize drift for 2D data.

    Args:
        X_before: Feature values from first data block.
        X_after: Feature values from second data block.
        cluster_labels_before: Cluster labels for first data block.
        cluster_labels_after: Cluster labels for second data block.
        save: Optional file path to save the generated plot.

    Returns:
        The generated Matplotlib Figure.
    """
    fig = plt.figure(figsize=(12, 5))

    # Normalize inputs
    if hasattr(cluster_labels_before, "values"):
        cluster_labels_before = cluster_labels_before.values
    if hasattr(cluster_labels_after, "values"):
        cluster_labels_after = cluster_labels_after.values

    if cluster_labels_before.dtype.kind == "f":
        cluster_labels_before = cluster_labels_before.astype(int)
    if cluster_labels_after.dtype.kind == "f":
        cluster_labels_after = cluster_labels_after.astype(int)

    # First data block
    plt.subplot(1, 2, 1)
    _plot_clusters(X_before, cluster_labels_before, "Before Drift")

    # Second data block
    plt.subplot(1, 2, 2)
    _plot_clusters(X_after, cluster_labels_after, "After Drift")

    plt.tight_layout()
    if save is not None and isinstance(save, str):
        plt.savefig(save)
    return fig


@_reduce_dimensions()
def plot_clusters_by_class(
    X_before: pd.DataFrame,
    y_before: Sequence[Union[int, float, str]],
    X_after: pd.DataFrame,
    y_after: Sequence[Union[int, float, str]],
    cluster_labels_before: Sequence[Union[int, float]],
    cluster_labels_after: Sequence[Union[int, float]],
    classes: Sequence[Union[int, float, str]] | None = None,
    save: str | None = None,
) -> Figure:
    """Plot clusters separated by class labels to visualize drift per class for 2D data.

    One row per class: the samples of the class before (left) and after (right) the change,
    coloured by cluster. Both panels of a row share their axes, so a displacement of the
    class between the two blocks can be read directly. Data with more than two features
    are projected onto two principal components fitted on the first block.

    Args:
        X_before: Feature values from first data block.
        y_before: Class labels for first data block.
        X_after: Feature values from second data block.
        y_after: Class labels for second data block.
        cluster_labels_before: Cluster labels for first data block.
        cluster_labels_after: Cluster labels for second data block.
        classes: Classes to plot, one row each in the given order; all classes by default.
        save: Optional file path to save the generated plot.

    Returns:
        The generated Matplotlib Figure.

    Raises:
        DataValidationError: If one of `classes` occurs in neither data block.
    """
    present = set(y_before).union(set(y_after))
    if classes is None:
        classes = sorted(present)
    elif missing := [cl for cl in classes if cl not in present]:
        raise DataValidationError(f"Classes {missing} occur in neither data block.")
    n_classes = len(classes)
    cluster_labels_before, cluster_labels_after = np.asarray(cluster_labels_before), np.asarray(cluster_labels_after)

    fig, axes = plt.subplots(n_classes, 2, figsize=(12, 5 * n_classes), sharex="row", sharey="row", squeeze=False)

    for row, cl in enumerate(classes):
        # first data block
        ax_before = axes[row, 0]
        plt.sca(ax_before)

        mask_before = np.array(y_before) == cl
        _plot_clusters(
            X_before[mask_before], cluster_labels_before[mask_before], title=f"Before Drift – Class {format_class_label(cl)}"
        )

        # second data block
        ax_after = axes[row, 1]
        plt.sca(ax_after)

        mask_after = np.array(y_after) == cl
        _plot_clusters(
            X_after[mask_after], cluster_labels_after[mask_after], title=f"After Drift – Class {format_class_label(cl)}"
        )
        # Shared axes hide the tick labels of the right panel by default.
        ax_after.tick_params(labelleft=True)

    plt.tight_layout()
    if save is not None and isinstance(save, str):
        plt.savefig(save)
    return fig


@_reduce_dimensions()
def plot_centers_shift(
    X_before: pd.DataFrame,
    X_after: pd.DataFrame,
    cluster_labels_before: Sequence[Union[int, float]],
    cluster_labels_after: Sequence[Union[int, float]],
    ax: plt.Axes | None = None,
    save: str | None = None,
) -> Figure:
    """Plot shifts of cluster centroids between two data blocks for 2D data.

    Args:
        X_before: Feature values from first data block.
        X_after: Feature values from second data block.
        cluster_labels_before: Cluster labels for first data block.
        cluster_labels_after: Cluster labels for second data block.
        ax: Axes to draw on; by default a new figure.
        save: Optional file path to save the generated plot.

    Returns:
        The generated Matplotlib Figure.
    """
    unique_labels_old = set(cluster_labels_before)
    unique_labels_new = set(cluster_labels_after)

    all_labels = sorted(list(unique_labels_old.union(unique_labels_new)))

    fig, ax, _ = figure_and_axes(ax, (8, 8))

    # For legend purposes
    ax.scatter([], [], marker="x", color="black", label="Center (before)")
    ax.scatter([], [], marker="o", color="black", label="Center (after)")

    for label in all_labels:
        ax.scatter([], [], marker="o", color=cluster_color(label), label=f"Cluster {label}")

    for label in all_labels:
        center_old = None
        center_new = None

        if label in unique_labels_old:
            center_old = X_before[cluster_labels_before == label].mean().values

        if label in unique_labels_new:
            center_new = X_after[cluster_labels_after == label].mean().values

        # cluster shifted
        if center_old is not None and center_new is not None:
            ax.plot(
                [center_old[0], center_new[0]],
                [center_old[1], center_new[1]],
                linewidth=2,
                linestyle="--",
                color=cluster_color(label),
            )
            ax.scatter(*center_old, marker="x", color=cluster_color(label), s=60)
            ax.scatter(*center_new, marker="o", color=cluster_color(label), s=60)

        # cluster disappeared (only old)
        elif center_old is not None:
            ax.scatter(*center_old, marker="x", color=cluster_color(label), s=60)

        # cluster appeared (only new)
        elif center_new is not None:
            ax.scatter(*center_new, marker="o", color=cluster_color(label), s=60)

    xlabel, ylabel = _axis_labels(X_before)
    ax.set_title("Cluster centroid shifts")
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.grid(True)
    ax.legend()
    if save is not None and isinstance(save, str):
        fig.savefig(save)
    return fig


def _evidence_of(result: DetectionResult | Explanation | pd.DataFrame) -> pd.DataFrame:
    """Evidence table of a result of the detector, of its explanation, or the table itself."""
    if isinstance(result, pd.DataFrame):
        return result
    return result.tables["evidence"] if isinstance(result, Explanation) else result.evidence


def _clusters_of(result: DetectionResult | Explanation | pd.DataFrame) -> pd.DataFrame:
    """Table of the clusters of a result of the detector, of its explanation, or the table itself."""
    if isinstance(result, pd.DataFrame):
        return result
    return result.tables["clusters"] if isinstance(result, Explanation) else result.details["clusters"]


def _statistic_rows(result: DetectionResult | Explanation | pd.DataFrame, statistics: Sequence[str]) -> pd.DataFrame:
    """Rows of the evidence that hold the change of the given statistics per cluster and feature."""
    evidence = _evidence_of(result)
    rows = evidence[evidence["measure"].isin(list(statistics)) & evidence["cluster"].notna()]
    if rows.empty:
        raise DataValidationError(f"The result holds no change of {' or '.join(statistics)} per cluster.")
    return rows


def plot_clustering_heatmap(
    result: DetectionResult | Explanation | pd.DataFrame, ax: plt.Axes | None = None, save: str | None = None
) -> Figure:
    """Plot which statistics of which cluster and feature changed by more than the threshold.

    Args:
        result: Result of `ClusterDriftDetector.detect`, the explanation of the detector, or the
            evidence table of either.
        ax: Axes to draw on; by default a new figure.
        save: Optional file path to save the generated plot.

    Returns:
        Figure with one column per cluster and feature and one row per statistic: flagged cells in
        red, cells within the threshold in grey and unavailable statistics (of clusters that
        appeared or disappeared) in dark grey.

    Raises:
        DataValidationError: If the result holds no statistics per cluster.
    """
    rows = _statistic_rows(result, STATISTICS)
    threshold = float(rows["threshold"].iloc[0])
    labels = "Cluster" + rows["cluster"].astype(int).astype(str) + ":" + rows["feature"].astype(str)
    values = rows.assign(X=labels).pivot(index="measure", columns="X", values="value")
    heatmap_data = values.loc[list(STATISTICS), list(dict.fromkeys(labels))].astype(float)

    hm_na = heatmap_data.isna()
    hm_value = abs(heatmap_data) > threshold

    heatmap_encoded = np.zeros(heatmap_data.shape)
    heatmap_encoded[hm_value] = 1
    heatmap_encoded[hm_na] = 2

    heatmap_to_plot = pd.DataFrame(heatmap_encoded, columns=heatmap_data.columns)
    heatmap_to_plot.index = heatmap_data.index

    cmap = ListedColormap([WITHIN_COLOR, DRIFT_COLOR, MISSING_COLOR])

    bounds = [-0.5, 0.5, 1.5, 2.5]
    norm = BoundaryNorm(bounds, cmap.N)

    fig, ax, _ = figure_and_axes(ax, (14, 5))
    sns.heatmap(heatmap_to_plot, cmap=cmap, norm=norm, cbar=False, linewidths=0.5, linecolor="white", ax=ax)

    ax.set_xlabel("(Cluster, Feature)")
    ax.set_ylabel("Descriptive statistics")
    ax.set_title("Threshold and Missing-Value Diagnostics Across Clusters and Features")

    legend_elements = [
        Patch(facecolor=WITHIN_COLOR, edgecolor="black", label="Within threshold"),
        Patch(facecolor=DRIFT_COLOR, edgecolor="black", label=f"|value| > {threshold:g} (drift)"),
        Patch(facecolor=MISSING_COLOR, edgecolor="black", label="Missing value (NaN)"),
    ]
    ax.legend(handles=legend_elements, loc="upper right", title="Legend", frameon=True)
    if save is not None and isinstance(save, str):
        fig.savefig(save)
    return fig


def plot_feature_shift_heatmap(
    result: DetectionResult | Explanation | pd.DataFrame,
    statistic: str = "mean",
    cluster_names: Mapping[int, str] | None = None,
    ax: plt.Axes | None = None,
    save: str | None = None,
) -> Figure:
    """Plot the signed change of one statistic for every feature (rows) and tracked cluster (columns).

    The changes are in standard deviations (σ) of the feature, because the detector compares
    standardised features. Clusters that appeared or disappeared have no change and are left out.

    Args:
        result: Result of `ClusterDriftDetector.detect`, the explanation of the detector, or the
            evidence table of either.
        statistic: Statistic to show: `"mean"`, `"median"` or `"std"`.
        cluster_names: Column labels per cluster ID; the ID itself by default.
        ax: Axes to draw on; by default a new figure.
        save: Optional file path to save the generated plot.

    Returns:
        Diverging heatmap centred at 0 (red: the feature increased, blue: it decreased), with the
        change written in every cell and the cells beyond the threshold of the detector outlined.

    Raises:
        DataValidationError: If the result holds no such statistic, or no cluster has samples in both windows.
    """
    rows = _statistic_rows(result, [statistic])
    threshold = float(rows["threshold"].iloc[0])
    table = rows.assign(cluster=rows["cluster"].astype(int)).pivot(index="feature", columns="cluster", values="value")
    table = table.loc[list(dict.fromkeys(rows["feature"]))].astype(float).dropna(axis=1, how="all")
    if table.empty:
        raise DataValidationError("No cluster has samples in both windows, so there is no change per cluster to show.")
    clusters, features = list(table.columns), list(table.index)
    values = pd.DataFrame(
        table.to_numpy(),
        index=[str(f) for f in features],
        columns=[(cluster_names or {}).get(k, str(k)) for k in clusters],
        dtype=float,
    )
    limit = max(float(np.nanmax(np.abs(values.to_numpy()))) if values.notna().any().any() else 0.0, 2 * threshold)
    annotations = values.map(lambda v: "" if np.isnan(v) else f"{v:+.2f}".replace("-", "−"))

    fig, ax, own_figure = figure_and_axes(ax, (1.2 * len(clusters) + 3, 0.45 * len(features) + 2))
    sns.heatmap(
        values,
        cmap="RdBu_r",
        vmin=-limit,
        vmax=limit,
        center=0,
        annot=annotations,
        fmt="",
        linewidths=0.5,
        linecolor="white",
        cbar_kws={"label": f"Change of the {statistic} [σ]"},
        ax=ax,
    )
    for i, j in zip(*np.nonzero((values.abs() > threshold).to_numpy())):
        ax.add_patch(plt.Rectangle((j, i), 1, 1, fill=False, edgecolor="black", linewidth=2))
    ax.set_xlabel("Cluster")
    ax.set_ylabel("Feature")
    ax.set_title(f"Change of the {statistic} per cluster (outlined: |change| > {threshold:g} σ)")
    ax.tick_params(axis="x", rotation=0)
    ax.tick_params(axis="y", rotation=0)
    if own_figure:
        fig.tight_layout()
    if save is not None and isinstance(save, str):
        fig.savefig(save)
    return fig


def _cluster_fate_counts(result: DetectionResult | Explanation | pd.DataFrame) -> dict[str, int]:
    """Number of tracked, disappeared and appeared clusters of one comparison."""
    states = list(_clusters_of(result)["status"])
    return {state: states.count(state) for state in FATE_COLORS}


def plot_permutation_tests(
    results: Mapping[str, DetectionResult],
    ax: plt.Axes | None = None,
    save: str | None = None,
) -> Figure:
    """Compare the observed drift strength of several detections with their permutation distributions.

    One row per detection: the grey bar spans the drift strengths obtained on the permuted
    blocks (no drift), the tick is their 95th percentile and the dot is the observed strength,
    filled when drift was detected. The plot shows how far a detection is from the no-drift
    range, which a single threshold on the strength cannot.

    Args:
        results: `{name: result}` of results of `ClusterDriftDetector.detect`, run with
            `n_permutations > 0`.
        ax: Axes to draw on; a new figure is created when omitted.
        save: Optional file path to save the generated plot.

    Returns:
        The generated Matplotlib Figure.

    Raises:
        DataValidationError: If a result has no permutation results (its `null_strengths` is None).
    """
    for name, result in results.items():
        if result.details.get("null_strengths") is None:
            raise DataValidationError(
                f"Result {name!r} has no permutation results; run the detector with `n_permutations > 0`."
            )

    if ax is None:
        _, ax = plt.subplots(figsize=(7, 0.35 * len(results) + 1.6))
    observed = colors[0]
    for row, result in enumerate(results.values()):
        null = np.asarray(result.details["null_strengths"])
        ax.hlines(row, null.min(), null.max(), color="#c7c7c7", linewidth=5)
        ax.plot(np.percentile(null, 95), row, marker="|", color="black", markersize=9, markeredgewidth=1.4)
        face = observed if result.drift else "white"
        ax.plot(
            result.strength,
            row,
            marker="o",
            markersize=7,
            color=observed,
            markerfacecolor=face,
            markeredgewidth=1.4,
        )
    ax.set_yticks(range(len(results)), list(results))
    ax.set_ylim(len(results) - 0.5, -0.5)
    ax.set_xlim(0, 1)
    ax.set_xlabel("Drift strength")
    ax.set_title("Permutation test of the drift strength")
    ax.grid(axis="x", alpha=0.3)
    ax.set_axisbelow(True)
    handles = [
        Line2D([], [], marker="o", linestyle="", markersize=7, color=observed, label="Observed, drift detected"),
        Line2D(
            [], [], marker="o", linestyle="", markersize=7, color=observed, markerfacecolor="white", label="Observed, no drift"
        ),
        Line2D([], [], color="#c7c7c7", linewidth=5, label="Range under permutation"),
        Line2D([], [], marker="|", linestyle="", markersize=9, markeredgewidth=1.4, color="black", label="95th percentile"),
    ]
    ax.legend(handles=handles, fontsize=8, ncol=2, loc="lower left", bbox_to_anchor=(0, 1.08), frameon=False)
    fig = ax.figure
    if save is not None:
        fig.savefig(save, bbox_inches="tight")
    return fig


def plot_permutation_histogram(
    result: DetectionResult,
    ax: plt.Axes | None = None,
    save: str | None = None,
) -> Figure:
    """Draw the drift strengths of the permuted windows of one detection with the observed strength.

    The histogram shows what random re-splits of the pooled windows produce, that is sampling
    noise; the line is the strength found between the real windows.

    Args:
        result: Result of `ClusterDriftDetector.detect`, run with `n_permutations > 0`.
        ax: Axes to draw on; a new figure is created when omitted.
        save: Optional file path to save the generated plot.

    Returns:
        The generated Matplotlib Figure.

    Raises:
        DataValidationError: If the result has no permutation results (its `null_strengths` is None).
    """
    null_strengths = result.details.get("null_strengths")
    if null_strengths is None:
        raise DataValidationError("The result has no permutation results; run the detector with `n_permutations > 0`.")

    fig, ax, own_figure = figure_and_axes(ax, (8, 3.5))
    ax.hist(null_strengths, bins=15, color="#95a5a6", edgecolor="white", label="Random re-splits (sampling noise)")
    ax.axvline(result.strength, color="#c0392b", linewidth=2, label=f"Observed strength (p = {result.p_value:.3f})")
    ax.set_xlabel("Drift strength")
    ax.set_ylabel("Number of re-splits")
    ax.set_title("Permutation test")
    ax.legend()
    if own_figure:
        fig.tight_layout()
    if save is not None:
        fig.savefig(save, bbox_inches="tight")
    return fig


def plot_cluster_fate(
    results: Mapping[str, DetectionResult | Explanation | pd.DataFrame],
    ax: plt.Axes | None = None,
    save: str | None = None,
) -> Figure:
    """Plot how many clusters were tracked, disappeared and appeared in several detections.

    One stacked bar per detection, summed over all classes. Without drift nearly all
    clusters are tracked; a structural change shows as clusters of the reference block
    that disappeared and clusters of the new block that appeared.

    Args:
        results: `{name: result}` of results of `ClusterDriftDetector.detect`, of explanations of
            the detector, or of their `clusters` tables.
        ax: Axes to draw on; a new figure is created when omitted.
        save: Optional file path to save the generated plot.

    Returns:
        The generated Matplotlib Figure.
    """
    counts = pd.DataFrame({name: _cluster_fate_counts(result) for name, result in results.items()}).T
    if ax is None:
        _, ax = plt.subplots(figsize=(7, 0.35 * len(results) + 1.6))
    left = np.zeros(len(counts))
    for state, color in FATE_COLORS.items():
        ax.barh(
            range(len(counts)), counts[state], left=left, color=color, height=0.62, edgecolor="white", label=state.capitalize()
        )
        left += counts[state].to_numpy()
    ax.set_yticks(range(len(counts)), list(counts.index))
    ax.set_ylim(len(counts) - 0.5, -0.5)
    ax.set_xlabel("Number of clusters (all classes)")
    ax.set_title("Fate of the clusters")
    ax.grid(axis="x", alpha=0.3)
    ax.set_axisbelow(True)
    ax.legend(fontsize=8, ncol=3, loc="lower right", bbox_to_anchor=(1, 1.08), frameon=False)
    fig = ax.figure
    if save is not None:
        fig.savefig(save, bbox_inches="tight")
    return fig


@_reduce_dimensions()
def plot_cluster_changes_by_class(
    X_before: pd.DataFrame,
    y_before: Sequence[Union[int, float, str]],
    X_after: pd.DataFrame,
    y_after: Sequence[Union[int, float, str]],
    cluster_labels_before: Sequence[Union[int, float]],
    cluster_labels_after: Sequence[Union[int, float]],
    n_cols: int = 3,
    save: str | None = None,
) -> Figure:
    """Plot both data blocks of every class in one panel, with the fate of its clusters.

    Each panel overlays the samples of one class before and after the change. Centroids
    of tracked clusters are joined by a line from their position before to their position
    after; clusters that disappeared and clusters that appeared are marked separately.
    Unlike `plot_clusters_by_class` the clusters are not coloured individually, so the
    plot stays readable with many clusters and many classes. Data with more than two
    features are projected onto two principal components.

    Args:
        X_before: Feature values from first data block.
        y_before: Class labels for first data block.
        X_after: Feature values from second data block.
        y_after: Class labels for second data block.
        cluster_labels_before: Cluster labels for first data block.
        cluster_labels_after: Cluster labels for second data block.
        n_cols: Number of panels per row.
        save: Optional file path to save the generated plot.

    Returns:
        The generated Matplotlib Figure with one panel per class.
    """
    y_before, y_after = np.asarray(y_before), np.asarray(y_after)
    labels_before, labels_after = np.asarray(cluster_labels_before), np.asarray(cluster_labels_after)
    points_before, points_after = np.asarray(X_before)[:, :2], np.asarray(X_after)[:, :2]
    classes = sorted(set(y_before).union(set(y_after)))
    before_color, after_color = colors[0], colors[1]

    n_cols = min(n_cols, len(classes))
    n_rows = int(np.ceil(len(classes) / n_cols))
    fig, axes = plt.subplots(
        n_rows, n_cols, figsize=(4.2 * n_cols, 3.7 * n_rows + 0.6), sharex=True, sharey=True, squeeze=False
    )
    for ax, cl in zip(axes.ravel(), classes):
        in_before, in_after = y_before == cl, y_after == cl
        ax.scatter(*points_before[in_before].T, s=5, color=before_color, alpha=0.3, linewidths=0)
        ax.scatter(*points_after[in_after].T, s=5, color=after_color, alpha=0.3, linewidths=0)

        counts = dict.fromkeys(FATE_COLORS, 0)
        for k in sorted(set(labels_before[in_before]) | set(labels_after[in_after])):
            old, new = points_before[in_before & (labels_before == k)], points_after[in_after & (labels_after == k)]
            if len(old) and len(new):
                counts["tracked"] += 1
                (x0, y0), (x1, y1) = old.mean(axis=0), new.mean(axis=0)
                ax.plot([x0, x1], [y0, y1], color="black", linewidth=1)
                ax.plot(x0, y0, marker="o", markersize=6, color="black", markeredgecolor="white", markeredgewidth=0.8)
            elif len(old):
                counts["disappeared"] += 1
                ax.plot(*old.mean(axis=0), marker="x", markersize=8, color="black", markeredgewidth=1.8)
            else:
                counts["appeared"] += 1
                ax.plot(
                    *new.mean(axis=0),
                    marker="^",
                    markersize=8,
                    markerfacecolor="white",
                    markeredgecolor="black",
                    markeredgewidth=1.3,
                )
        ax.set_title(f"Class {format_class_label(cl)}")
        summary = "\n".join(f"{n} {state}" for state, n in counts.items())
        box = {"facecolor": "white", "alpha": 0.75, "edgecolor": "none", "pad": 2}
        ax.text(
            0.98, 0.97, summary, transform=ax.transAxes, ha="right", va="top", fontsize=8, color="dimgray", bbox=box, zorder=5
        )
        ax.grid(True, alpha=0.3)
        ax.set_axisbelow(True)
    for ax in axes.ravel()[len(classes) :]:
        ax.set_visible(False)

    # Outliers would otherwise stretch the shared axes.
    low, high = np.percentile(np.vstack([points_before, points_after]), [0.5, 99.5], axis=0)
    axes[0, 0].set(xlim=(low[0], high[0]), ylim=(low[1], high[1]))
    xlabel, ylabel = _axis_labels(X_before)
    for ax in axes[-1]:
        ax.set_xlabel(xlabel)
    for ax in axes[:, 0]:
        ax.set_ylabel(ylabel)

    handles = [
        Line2D([], [], marker="o", linestyle="", markersize=5, color=before_color, label="Samples before"),
        Line2D([], [], marker="o", linestyle="", markersize=5, color=after_color, label="Samples after"),
        Line2D([], [], marker="o", linestyle="-", markersize=6, color="black", label="Tracked cluster (line: centroid shift)"),
        Line2D(
            [], [], marker="x", linestyle="", markersize=8, markeredgewidth=1.8, color="black", label="Disappeared cluster"
        ),
        Line2D(
            [],
            [],
            marker="^",
            linestyle="",
            markersize=8,
            markerfacecolor="white",
            markeredgecolor="black",
            label="Appeared cluster",
        ),
    ]
    fig.legend(handles=handles, ncol=5, loc="upper center", fontsize=8, frameon=False)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    if save is not None:
        fig.savefig(save)
    return fig
