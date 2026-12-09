"""Figures of the recurring concept analysis: distances between windows, concepts over time, prototypes."""

from collections.abc import Mapping, Sequence
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib.axes import Axes
from matplotlib.figure import Figure

from stride.exceptions import OptionalDependencyError
from stride.plotting._axes import figure_and_axes
from stride.recurrence.full_window_storage import FullWindowStorage
from stride.recurrence.summary import _nearest_classes, _samples_nearest_to, class_counts, prototype_counts

try:
    import plotly.graph_objects as go
except ImportError:
    go = None


__all__ = [
    "describe_window",
    "plot_class_shares",
    "plot_cluster_timeline",
    "plot_distance_matrix",
    "plot_distance_to_all_windows",
    "plot_prototype_comparison",
    "plot_prototype_counts",
    "plot_threshold_analysis_results",
    "plot_window_class_counts",
    "plot_window_prototypes",
]


def _compute_global_prototype_range(
    storage: FullWindowStorage, windows_to_compare: Sequence[int], max_prototypes: int | None
) -> tuple[float, float]:
    """Compute global min/max across all prototypes for consistent y-axis scaling."""
    global_min = float("inf")
    global_max = -float("inf")

    for window_nr in windows_to_compare:
        x, y, prototypes, explainer = storage.get_window_data(window_nr)
        for class_name in set(y):
            proto_list = prototypes.get(class_name, [])
            # Limit prototypes if max_prototypes is set
            if max_prototypes is not None:
                proto_list = proto_list[:max_prototypes]

            for prototype in proto_list:
                values = [v for _, v in sorted(prototype.items(), key=lambda x: x[0])]
                local_min = min(values)
                local_max = max(values)
                global_min = min(global_min, local_min)
                global_max = max(global_max, local_max)

    margin = 0.05 * (global_max - global_min)
    return global_min - margin, global_max + margin


def _plot_class_prototypes(
    ax: Axes, prototypes: Mapping[Any, Any], class_name: Any, max_prototypes: int | None, used_min: float, used_max: float
) -> None:
    """Plot prototypes for a specific class in a subplot."""
    proto_list = prototypes.get(class_name, [])
    num_prototypes = len(proto_list)

    # Limit prototypes if max_prototypes is set
    if max_prototypes is not None:
        proto_list = proto_list[:max_prototypes]

    for prototype in proto_list:
        items = sorted(prototype.items(), key=lambda x: x[0])
        feature_names = [str(k) for k, _ in items]
        feature_values = [v for _, v in items]

        ax.plot(feature_names, feature_values)
        ax.tick_params(axis="x", labelrotation=45)

    # Show count info
    count_text = f"prototype_count={num_prototypes}"
    if max_prototypes is not None and num_prototypes > max_prototypes:
        count_text += f" (showing {max_prototypes})"

    ax.text(0.02, 0.95, count_text, transform=ax.transAxes, fontsize=9, verticalalignment="top")

    ax.set_ylim(used_min, used_max)


def plot_prototype_comparison(
    storage: FullWindowStorage, windows_to_compare: Sequence[int], max_prototypes: int | None = None
) -> Figure:
    """Draw the prototypes of several windows side by side, one row per class.

    Every prototype is a line over the features; all panels share the value axis.

    Args:
        storage: Storage with the windows of a stream.
        windows_to_compare: Numbers of the windows, one column each.
        max_prototypes: Largest number of prototypes drawn per class and window; by default all.

    Returns:
        The Matplotlib figure. It is not shown.

    Raises:
        ConfigurationError: If the storage has no window with one of the numbers.
    """
    # Compute global min/max for consistent y-axis scaling
    used_min, used_max = _compute_global_prototype_range(storage, windows_to_compare, max_prototypes)

    # A class may have prototypes in some of the windows only
    classes_sorted = sorted({label for window_nr in windows_to_compare for label in storage.get_window_data(window_nr)[2]})

    fig, ax = plt.subplots(len(classes_sorted), len(windows_to_compare), figsize=(12, 6), sharey=True, squeeze=False)

    # Plot prototypes for each window and class
    for col, window_nr in enumerate(windows_to_compare):
        x, y, prototypes, explainer = storage.get_window_data(window_nr)

        for row, class_name in enumerate(classes_sorted):
            _plot_class_prototypes(ax[row, col], prototypes, class_name, max_prototypes, used_min, used_max)

    # Column titles (windows)
    for col, window_nr in enumerate(windows_to_compare):
        ax[0, col].set_title(f"Window {window_nr}")

    # Row titles (classes)
    for row, class_name in enumerate(classes_sorted):
        ax[row, 0].set_ylabel(f"Class {class_name}", rotation=90, labelpad=10)

    fig.tight_layout()
    return fig


def _plot_counts_over_windows(
    table: pd.DataFrame, drift_windows: Sequence[int] | None, ylabel: str, title: str, ax: Axes | None
) -> Figure:
    """One line per class over the windows, with a dashed line at every window where the concept changes."""
    fig, ax, own_figure = figure_and_axes(ax, (12, 4))
    for label in table.columns:
        ax.plot(table.index, table[label], label=f"Class {label}", linewidth=2)
    for drift in drift_windows or []:
        ax.axvline(x=drift, color="red", linestyle="--", alpha=0.5, linewidth=1)
    ax.set_xlabel("Window")
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.legend()
    ax.grid(True, alpha=0.3)
    if own_figure:
        fig.tight_layout()
    return fig


def plot_class_shares(
    storage: FullWindowStorage,
    drift_windows: Sequence[int] | None = None,
    ax: plt.Axes | None = None,
) -> Figure:
    """Draw the share of every class in every window of a stream.

    Args:
        storage: Storage with the windows of a stream.
        drift_windows: Windows at which the concept changes; each is marked with a line.
        ax: Axes to draw on; by default a new figure.

    Returns:
        The Matplotlib figure. It is not shown.
    """
    counts = class_counts(storage)
    shares = counts.div(counts.sum(axis=1), axis=0) * 100
    return _plot_counts_over_windows(shares, drift_windows, "Percentage (%)", "Class Distribution Over Time", ax)


def plot_prototype_counts(
    storage: FullWindowStorage,
    drift_windows: Sequence[int] | None = None,
    ax: plt.Axes | None = None,
) -> Figure:
    """Draw the number of prototypes of every class in every window of a stream.

    Args:
        storage: Storage with the windows of a stream.
        drift_windows: Windows at which the concept changes; each is marked with a line.
        ax: Axes to draw on; by default a new figure.

    Returns:
        The Matplotlib figure. It is not shown.
    """
    counts = prototype_counts(storage)
    return _plot_counts_over_windows(counts, drift_windows, "Number of Prototypes", "Prototype Counts Over Time", ax)


def plot_window_class_counts(storage: FullWindowStorage, window_nr: int, ax: plt.Axes | None = None) -> Figure:
    """Draw the number of samples of every class in one window as bars.

    Args:
        storage: Storage with the windows of a stream.
        window_nr: Number of the window.
        ax: Axes to draw on; by default a new figure.

    Returns:
        The Matplotlib figure. It is not shown.

    Raises:
        ConfigurationError: If the storage has no window with that number.
    """
    counts = class_counts(storage, [window_nr]).loc[window_nr]
    counts = counts[counts > 0]
    fig, ax, own_figure = figure_and_axes(ax, (6, 4))
    ax.bar([str(label) for label in counts.index], counts.to_numpy(), color="steelblue")
    ax.set_xlabel("Class")
    ax.set_ylabel("Count")
    ax.set_title(f"Class Distribution - Window {window_nr}")
    ax.grid(True, alpha=0.3)
    if own_figure:
        fig.tight_layout()
    return fig


def plot_window_prototypes(
    storage: FullWindowStorage,
    window_nr: int,
    class_name: object,
    ax: plt.Axes | None = None,
) -> Figure:
    """Draw every prototype of one class of one window as a line over the features.

    Args:
        storage: Storage with the windows of a stream.
        window_nr: Number of the window.
        class_name: Class whose prototypes are drawn.
        ax: Axes to draw on; by default a new figure.

    Returns:
        The Matplotlib figure. It is not shown.

    Raises:
        ConfigurationError: If the storage has no window with that number.
    """
    class_prototypes = storage.get_window_data(window_nr)[2].get(class_name, [])
    fig, ax, own_figure = figure_and_axes(ax, (10, 4))
    for prototype in class_prototypes:
        items = sorted(prototype.items(), key=lambda item: item[0])
        ax.plot([str(name) for name, _ in items], [value for _, value in items], alpha=0.7)
    ax.set_xlabel("Features")
    ax.set_ylabel("Values")
    ax.set_title(f"All Prototypes for Class {class_name}")
    ax.text(
        0.02,
        0.95,
        f"prototype count={len(class_prototypes)}",
        transform=ax.transAxes,
        fontsize=9,
        verticalalignment="top",
    )
    ax.grid(True, alpha=0.3)
    ax.tick_params(axis="x", labelrotation=45)
    if own_figure:
        fig.tight_layout()
    return fig


def plot_cluster_timeline(
    labels: Sequence[int] | np.ndarray, drift_windows: Sequence[int] | None = None, title: str = "Cluster Timeline"
) -> "go.Figure":
    """Plot cluster timeline showing concept changes over time using Plotly.

    Args:
        labels: Array of cluster labels for each window
        drift_windows: List of window indices where drifts were detected
        title: Plot title
    """
    if go is None:
        raise OptionalDependencyError(package_name="plotly", feature_name="cluster timeline plot", extra_name="vis")

    # Create color mapping for clusters
    unique_labels = sorted([x for x in set(labels) if x != -1])
    colors = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd", "#8c564b", "#e377c2", "#bcbd22", "#17becf"]

    color_map = {-1: "#000000"}  # Black for outliers
    for i, label in enumerate(unique_labels):
        color_map[label] = colors[i % len(colors)]

    # Create figure
    fig = go.Figure()

    # Group consecutive windows with same label for continuous bars
    segments = []
    current_label = labels[0]
    start_idx = 0

    for i in range(1, len(labels)):
        if labels[i] != current_label:
            segments.append({"start": start_idx, "end": i - 1, "label": current_label, "width": i - start_idx})
            current_label = labels[i]
            start_idx = i

    # Add the last segment
    segments.append({"start": start_idx, "end": len(labels) - 1, "label": current_label, "width": len(labels) - start_idx})

    # Add bars for each segment
    shown_labels = set()
    for seg in segments:
        label = seg["label"]
        label_name = "Outlier" if label == -1 else f"Concept {label}"
        show_legend = label not in shown_labels
        shown_labels.add(label)

        # Calculate center position for the bar
        center_x = (seg["start"] + seg["end"]) / 2

        fig.add_trace(
            go.Bar(
                x=[center_x],
                y=[1],
                width=[seg["width"]],
                marker_color=color_map[label],
                name=label_name,
                showlegend=show_legend,
                hovertemplate=f"Windows {seg['start']}-{seg['end']}<br>{label_name}<extra></extra>",
                legendgroup=str(label),
            )
        )

    # Add drift markers as shapes (vertical lines)
    shapes = []
    annotations = []
    if drift_windows:
        for drift_idx in drift_windows:
            # Add vertical line
            shapes.append(
                dict(
                    type="line", x0=drift_idx - 0.5, x1=drift_idx - 0.5, y0=0, y1=1, line=dict(color="red", width=5), yref="y"
                )
            )
            # Add annotation
            annotations.append(
                dict(
                    x=drift_idx - 0.5,
                    y=1.0,
                    text=f"DRIFT at window {drift_idx}",
                    showarrow=False,
                    font=dict(size=20, color="black"),
                    yref="paper",
                    yanchor="bottom",
                )
            )

    fig.update_layout(
        title=title,
        title_font=dict(size=20, color="black"),
        xaxis_title="Window",
        yaxis_title="",
        showlegend=True,
        height=300,
        barmode="overlay",
        bargap=0,
        yaxis=dict(showticklabels=False, range=[0, 1]),
        xaxis=dict(range=[-0.5, len(labels) - 0.5]),
        shapes=shapes,
        annotations=annotations,
        plot_bgcolor="white",
        margin=dict(t=80, b=40, l=40, r=40),
    )

    return fig


def plot_distance_to_all_windows(
    storage: FullWindowStorage,
    window_nr: int,
    drift_windows: Sequence[int] | None = None,
    measure: str = "centroid_displacement",
    k_median: int = 1,
    ax: plt.Axes | None = None,
) -> Figure:
    """Draw the distance from one window to every window of the stream.

    Args:
        storage: Storage with the windows of a stream.
        window_nr: Number of the window that is compared with all others.
        drift_windows: Windows at which the concept changes; each is marked with a line.
        measure: Measure that compares two windows (see `FullWindowStorage.compare_two_windows`).
        k_median: Size of the median filter that smooths the curve; 1 leaves it as it is.
        ax: Axes to draw on; by default a new figure.

    Returns:
        The Matplotlib figure. It is not shown.
    """
    from stride.recurrence.methods import median_mask

    data_to_plot = storage.compare_window_to_all(window_nr, measure=measure)
    data_to_plot = [float(x) for x in data_to_plot]

    if k_median > 1:
        data_to_plot = median_mask(data_to_plot, k_median)

    fig, ax, own_figure = figure_and_axes(ax, (12, 4))
    ax.plot(data_to_plot, linewidth=2)
    ax.axvline(x=window_nr, color="red", linestyle="--", linewidth=2, label="Inspected window")

    # Mark drift locations
    if drift_windows:
        for i, drift in enumerate(drift_windows):
            # Only add label to first drift line for legend
            label = "Detected drifts" if i == 0 else None
            ax.axvline(x=drift - 0.5, color="orange", linestyle=":", alpha=0.7, linewidth=3, label=label)

    ax.set_xticks(range(0, len(data_to_plot), 5))
    ax.set_xlabel("Window")
    ax.set_ylabel("Distance")
    ax.set_title(f"Distance from Window {window_nr} to All Other Windows")
    ax.legend()
    ax.grid(True, alpha=0.3)
    if own_figure:
        fig.tight_layout()
    return fig


def _compute_prototype_feature_statistics(proto_list: Sequence[Mapping[Any, Any]]) -> pd.DataFrame:
    """Compute feature statistics across all prototypes in a class."""
    feature_data: dict[Any, list[float]] = {}
    for prototype in proto_list:
        for feat, val in prototype.items():
            if feat not in feature_data:
                feature_data[feat] = []
            feature_data[feat].append(val)

    stats_rows = []
    for feat in sorted(feature_data.keys()):
        values = feature_data[feat]
        stats_rows.append(
            {"Feature": feat, "Mean": np.mean(values), "Std": np.std(values), "Min": np.min(values), "Max": np.max(values)}
        )

    return pd.DataFrame(stats_rows)


def _describe_class_prototypes(
    class_name: Any, prototypes: Mapping[Any, Any], x_dicts: Sequence[Mapping], y_list: Sequence[Any]
) -> list[str]:
    """Lines that describe the prototypes of one class."""
    proto_list = prototypes[class_name]
    nearest = _nearest_classes(x_dicts, prototypes)
    samples_closest_to_this_class = [index for index, label in enumerate(nearest) if label == class_name]
    lines = [
        f"\n{'-' * 60}",
        f"Class {class_name}",
        f"{'-' * 60}",
        f"Number of prototypes: {len(proto_list)}",
        f"{len(samples_closest_to_this_class)} samples have their closest prototype from class {class_name}\n",
    ]

    for proto_idx, prototype in enumerate(proto_list):
        closest_samples = _samples_nearest_to(prototype, proto_list, x_dicts, samples_closest_to_this_class)

        class_counts: dict[Any, int] = {}
        for sample_idx in closest_samples:
            sample_class = y_list[sample_idx]
            class_counts[sample_class] = class_counts.get(sample_class, 0) + 1

        class_breakdown = ", ".join([f"Class {cls}: {cnt}" for cls, cnt in sorted(class_counts.items())])
        lines.append(f"  • Prototype {proto_idx + 1}: Closest to {len(closest_samples)} samples ({class_breakdown})")

    if len(proto_list) > 0:
        df_stats = _compute_prototype_feature_statistics(proto_list)
        lines.append("\n  Feature Statistics Across Prototypes:")
        lines.append(df_stats.to_string(index=False))
    return lines


def describe_window(storage: FullWindowStorage, window_nr: int) -> str:
    """Describe the prototypes of one window as text.

    For every class: the number of prototypes, the number of samples whose nearest prototype
    belongs to the class, for every prototype the samples nearest to it by class, and the
    minimum, maximum, mean and standard deviation of every feature over the prototypes.

    Args:
        storage: Storage with the windows of a stream.
        window_nr: Number of the window to describe.

    Returns:
        The report; print it to read it.

    Raises:
        ConfigurationError: If the storage has no window with that number.
    """
    x, y, prototypes, _ = storage.get_window_data(window_nr)
    x_dicts = list(x)
    y_list = list(y)

    lines = [
        f"\n{'=' * 60}",
        f"Window {window_nr} - Detailed Analysis",
        f"{'=' * 60}\n",
        f"Total samples: {len(x_dicts)}",
        f"Total prototypes: {sum(len(proto_list) for proto_list in prototypes.values())}",
        f"Classes: {sorted(set(y_list))}\n",
    ]
    for class_name in sorted(set(y_list)):
        lines += _describe_class_prototypes(class_name, prototypes, x_dicts, y_list)
    lines.append(f"\n{'=' * 60}\n")
    return "\n".join(lines)


def plot_distance_matrix(
    matrix: pd.DataFrame,
    drift_windows: Sequence[int] | None = None,
    title: str = "Window Distance Matrix",
    ax: plt.Axes | None = None,
) -> Figure:
    """Draw the distances between the windows of a stream as a heatmap.

    Args:
        matrix: Distance between every pair of windows, as returned by
            `FullWindowStorage.compute_distance_matrix`.
        drift_windows: Windows at which the concept changes; each is marked with a line.
        title: Title of the plot.
        ax: Axes to draw on; by default a new figure.

    Returns:
        The Matplotlib figure. It is not shown.
    """
    fig, ax, own_figure = figure_and_axes(ax, (14, 12))

    # Create heatmap
    sns.heatmap(matrix, cmap="RdYlGn_r", square=True, linewidths=0, cbar_kws={"label": "Distance"}, ax=ax)

    # Mark drift positions if provided
    if drift_windows:
        for drift_iter in drift_windows:
            if drift_iter in matrix.index:
                idx = list(matrix.index).index(drift_iter)
                # Draw lines to mark drifts
                ax.axhline(y=idx, color="blue", linewidth=3, alpha=0.8)
                ax.axvline(x=idx, color="blue", linewidth=3, alpha=0.8)

    ax.set_title(title)
    ax.set_xlabel("Iteration")
    ax.set_ylabel("Iteration")

    if own_figure:
        fig.tight_layout()
    return fig


def plot_threshold_analysis_results(results: Sequence[dict], ax: plt.Axes | None = None) -> Figure:
    """Draw how well every threshold on the distance separates same from different concepts.

    Args:
        results: Result of `threshold_test`: one dictionary per threshold.
        ax: Axes to draw on; by default a new figure.

    Returns:
        The Matplotlib figure with accuracy, precision, recall, F1, false positive rate and false
        negative rate against the threshold. It is not shown.
    """
    thresholds = sorted([x["threshold"] for x in results])

    fig, ax, _ = figure_and_axes(ax, (10, 6))
    ax.plot(thresholds, [r["accuracy"] for r in results], label="Accuracy")
    ax.plot(thresholds, [r["precision"] for r in results], label="Precision")
    ax.plot(thresholds, [r["recall"] for r in results], label="Recall")
    ax.plot(thresholds, [r["f1"] for r in results], label="F1 Score")
    ax.plot(thresholds, [r["fpr"] for r in results], label="FPR")
    ax.plot(thresholds, [r["fnr"] for r in results], label="FNR")

    ax.set_title("Threshold Performance Metrics (Median Distance)")
    ax.set_xlabel("Threshold")
    ax.set_ylabel("Score")
    ax.legend()
    ax.grid(True)
    return fig
