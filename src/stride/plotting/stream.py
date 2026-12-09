"""High-level stream visualisation functions.

Public API:
    - :func:`plot_feature_target_relationship`
    - :func:`plot_class_distribution`
    - :func:`plot_feature_space`
    - :func:`plot_data_stream`
    - :func:`plot_class_share_over_time`
    - :func:`plot_feature_over_time`
"""

from typing import Any, Mapping, Sequence
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA

from stride.exceptions import ConfigurationError, DataValidationError, OptionalDependencyError

try:
    import matplotlib.pyplot as plt
    from matplotlib.axes import Axes
    from matplotlib.figure import Figure

    _HAS_MATPLOTLIB = True
except ImportError:
    plt = None
    Axes = Any  # type: ignore
    Figure = Any  # type: ignore
    _HAS_MATPLOTLIB = False

from ._renderers import _plot_distribution_comparison


__all__ = [
    "plot_class_distribution",
    "plot_class_share_over_time",
    "plot_data_stream",
    "plot_drift_schedule",
    "plot_feature_over_time",
    "plot_feature_space",
    "plot_feature_target_relationship",
]


def _ensure_matplotlib() -> None:
    if not _HAS_MATPLOTLIB:
        raise OptionalDependencyError(
            package_name="matplotlib",
            feature_name="Stream plotting",
            extra_name="vis",
        )


def _default_class_colors(classes: Sequence) -> dict:
    """Default colour per class: the two-class dashboard colours, otherwise the `tab10` cycle."""
    cmap = plt.get_cmap("tab10")
    if len(classes) <= 2:
        base = {0: "#FF6B6B", 1: "#4ECDC4"}
        return {cls: base.get(i, cmap(i % 10)) for i, cls in enumerate(sorted(classes))}
    return {cls: cmap(i % 10) for i, cls in enumerate(sorted(classes))}


def _mark_change_points(
    ax: Axes, n_samples: int, change_points: Sequence[int] | None, segment_labels: Sequence[str] | None = None
) -> None:
    """Draw a vertical rule at every change point and, optionally, segment names above the axes."""
    bounds = [0, *(change_points or []), n_samples]
    for cp in bounds[1:-1]:
        ax.axvline(cp, color="black", linewidth=0.9)
    if segment_labels is not None:
        if len(segment_labels) != len(bounds) - 1:
            raise ConfigurationError(f"Expected {len(bounds) - 1} segment labels, got {len(segment_labels)}.")
        for label, lo, hi in zip(segment_labels, bounds[:-1], bounds[1:]):
            ax.text((lo + hi) / 2, 1.02, label, transform=ax.get_xaxis_transform(), ha="center", fontsize=8, color="dimgray")
    ax.set_xlim(0, n_samples)


def _as_windows(X_before: Any, y_before: Any, X_after: Any, y_after: Any, feature_names: Sequence[str] | None):
    """Arrays of the two windows and the names of their features (those of a data frame, or `x0, x1, ...`)."""
    if feature_names is None:
        columns = getattr(X_before, "columns", None)
        feature_names = [str(c) for c in columns] if columns is not None else None
    X_before, X_after = np.asarray(X_before), np.asarray(X_after)
    if X_before.ndim == 1:
        X_before, X_after = X_before.reshape(-1, 1), X_after.reshape(-1, 1)
    if feature_names is None:
        feature_names = [f"x{i}" for i in range(X_before.shape[1])]
    return X_before, np.asarray(y_before), X_after, np.asarray(y_after), list(feature_names)


def plot_feature_target_relationship(
    X_before: Any,
    y_before: Any,
    X_after: Any,
    y_after: Any,
    feature_names: Sequence[str] | None = None,
    class_colors: Mapping | None = None,
    title: str | None = "Feature vs Target Relationship",
    viz_type: str = "violin",
) -> Figure:
    """Draw the distribution of every feature per class, before and after a change.

    One panel per feature. Within a panel the distributions lie next to each other, one pair
    (before, after) per class.

    Args:
        X_before: Features of the window before the change, a data frame or an array.
        y_before: Labels of the window before the change.
        X_after: Features of the window after the change.
        y_after: Labels of the window after the change.
        feature_names: Names of the features; by default the columns of a data frame, or
            `x0, x1, ...`.
        class_colors: Colour per class; by default the two dashboard colours for two classes and
            the `tab10` cycle for more.
        title: Title of the figure, or None for no title.
        viz_type: Kind of distribution plot: `"violin"`, `"box"` or `"scatter"`.

    Returns:
        The Matplotlib figure. It is not shown.

    Raises:
        OptionalDependencyError: If Matplotlib is not installed.
    """
    _ensure_matplotlib()
    X_before, y_before, X_after, y_after, feature_names = _as_windows(X_before, y_before, X_after, y_after, feature_names)
    unique_classes = sorted(np.unique(np.concatenate([y_before, y_after])))
    if class_colors is None:
        class_colors = _default_class_colors(unique_classes)
    n_classes = len(unique_classes)
    n_features = X_before.shape[1]

    fig, axes = plt.subplots(n_features, 1, figsize=(10, (1.5 * n_classes + 0.5) * n_features), squeeze=False)

    if title:
        fig.suptitle(title, fontsize=16, fontweight="bold", y=0.99)

    for i in range(n_features):
        ax = axes[i, 0]
        feat_name = feature_names[i]

        plot_data = []
        for idx, cls in enumerate(unique_classes):
            color = class_colors[cls]
            base_pos = idx * 2.5

            plot_data.append(
                {
                    "label": f"Class {cls}\n(Before)",
                    "values": X_before[y_before == cls, i],
                    "color": color,
                    "alpha": 0.3,
                    "position": base_pos,
                }
            )
            plot_data.append(
                {
                    "label": f"Class {cls}\n(After)",
                    "values": X_after[y_after == cls, i],
                    "color": color,
                    "alpha": 0.8,
                    "position": base_pos + 1,
                }
            )

        _plot_distribution_comparison(ax, viz_type, plot_data, feat_name)
        ax.set_title(f"{feat_name} Distributions", fontsize=12)

    plt.tight_layout()
    fig.subplots_adjust(top=0.94)
    return fig


def plot_class_distribution(
    y_before: Any, y_after: Any, class_colors: Mapping | None = None, title: str | None = "Class Distribution"
) -> Figure:
    """Draw the share of every class before and after a change.

    Args:
        y_before: Labels of the window before the change.
        y_after: Labels of the window after the change.
        class_colors: Colour per class; by default the two dashboard colours for two classes and
            the `tab10` cycle for more.
        title: Title of the figure, or None for no title.

    Returns:
        The Matplotlib figure with one panel per window. It is not shown.

    Raises:
        OptionalDependencyError: If Matplotlib is not installed.
    """
    _ensure_matplotlib()
    y_before, y_after = np.asarray(y_before), np.asarray(y_after)
    if class_colors is None:
        class_colors = _default_class_colors(np.unique(np.concatenate([y_before, y_after])))

    fig, (ax_before, ax_after) = plt.subplots(1, 2, figsize=(12, 6))
    if title:
        fig.suptitle(title, fontsize=16, fontweight="bold", y=1.0)

    classes = sorted(class_colors.keys())
    labels = [f"Class {c}" for c in classes]
    colors = [class_colors[c] for c in classes]

    # Numeric positions with tick labels: a categorical axis of Matplotlib cannot be pickled on
    # Python 3.14, and Streamlit pickles the figures that it caches.
    positions = np.arange(len(classes))

    for ax, y, name in ((ax_before, y_before, "Before"), (ax_after, y_after, "After")):
        ax.bar(positions, [np.mean(y == c) for c in classes], color=colors, alpha=0.7, edgecolor="black")
        ax.set_xticks(positions, labels)
        ax.set_ylabel("Proportion")
        ax.set_title(name)
        ax.set_ylim([0, 1])
        ax.grid(True, alpha=0.3, axis="y")

    plt.tight_layout()
    fig.subplots_adjust(top=0.88)
    return fig


def plot_feature_space(
    X_before: Any,
    y_before: Any,
    X_after: Any,
    y_after: Any,
    feature_names: Sequence[str] | None = None,
    class_colors: Mapping | None = None,
    title: str | None = "Feature Space",
) -> Figure:
    """Draw the samples of two windows in the feature space, coloured by class.

    One feature is drawn as a histogram, two as a scatter plot, and more are projected onto two
    principal components fitted on both windows together.

    Args:
        X_before: Features of the window before the change, a data frame or an array.
        y_before: Labels of the window before the change.
        X_after: Features of the window after the change.
        y_after: Labels of the window after the change.
        feature_names: Names of the features; by default the columns of a data frame, or
            `x0, x1, ...`.
        class_colors: Colour per class; by default the two dashboard colours for two classes and
            the `tab10` cycle for more.
        title: Title of the figure, or None for no title.

    Returns:
        The Matplotlib figure with one panel per window. It is not shown.

    Raises:
        OptionalDependencyError: If Matplotlib is not installed.
    """
    _ensure_matplotlib()
    X_before, y_before, X_after, y_after, feature_names = _as_windows(X_before, y_before, X_after, y_after, feature_names)
    if class_colors is None:
        class_colors = _default_class_colors(np.unique(np.concatenate([y_before, y_after])))
    n_features = X_before.shape[1]

    fig, (ax_before, ax_after) = plt.subplots(1, 2, figsize=(14, 7))
    fs_title_suffix = ""

    unique_classes = sorted(class_colors.keys())

    if n_features == 1:
        for cls in unique_classes:
            ax_before.hist(X_before[y_before == cls], bins=30, alpha=0.5, label=f"Class {cls}", color=class_colors[cls])
            ax_after.hist(X_after[y_after == cls], bins=30, alpha=0.5, label=f"Class {cls}", color=class_colors[cls])
        for ax in (ax_before, ax_after):
            ax.set_xlabel(feature_names[0])
            ax.set_ylabel("Frequency")
    else:
        if n_features == 2:
            points_before, points_after = X_before, X_after
            axis_labels = (feature_names[0], feature_names[1])
        else:
            projected = PCA(n_components=2, random_state=42).fit_transform(np.concatenate([X_before, X_after]))
            points_before, points_after = projected[: len(X_before)], projected[len(X_before) :]
            axis_labels = ("Principal Component 1", "Principal Component 2")
            fs_title_suffix = " (PCA)"

        for ax, points, y in ((ax_before, points_before, y_before), (ax_after, points_after, y_after)):
            for cls in unique_classes:
                ax.scatter(
                    points[y == cls, 0], points[y == cls, 1], alpha=0.5, s=20, label=f"Class {cls}", color=class_colors[cls]
                )
            ax.set_xlabel(axis_labels[0])
            ax.set_ylabel(axis_labels[1])

    for ax, name in ((ax_before, "Before"), (ax_after, "After")):
        ax.set_title(name)
        ax.legend()
        ax.grid(True, alpha=0.3)

    if title:
        fig.suptitle(title + fs_title_suffix, fontsize=16, fontweight="bold", y=1.0)

    plt.tight_layout()
    fig.subplots_adjust(top=0.88)
    return fig


def plot_data_stream(
    X: Any,
    y: Any,
    window_before_start: int,
    window_after_start: int,
    window_length: int,
    feature_names: Sequence[str] | None = None,
    title_feat_target: str | None = "Feature vs Target Relationship",
    title_class_dist: str | None = "Class Distribution",
    title_feat_space: str | None = "Feature Space",
    viz_type: str = "violin",
) -> list[Figure]:
    """Draw two windows of a stream in three figures.

    1. `plot_feature_target_relationship`: the distribution of every feature per class;
    2. `plot_class_distribution`: the share of every class;
    3. `plot_feature_space`: the samples in the feature space.

    Args:
        X: Features of the whole stream, a data frame or an array.
        y: Labels of the whole stream.
        window_before_start: Position of the first sample of the window before the change.
        window_after_start: Position of the first sample of the window after the change.
        window_length: Number of samples in each window.
        feature_names: Names of the features; by default the columns of a data frame, or
            `x0, x1, ...`.
        title_feat_target: Title of the first figure, or None for no title.
        title_class_dist: Title of the second figure, or None for no title.
        title_feat_space: Title of the third figure, or None for no title.
        viz_type: Kind of distribution plot of the first figure: `"violin"`, `"box"` or `"scatter"`.

    Returns:
        The three Matplotlib figures in the order above. They are not shown.

    Raises:
        OptionalDependencyError: If Matplotlib is not installed.
    """
    _ensure_matplotlib()
    if feature_names is None and hasattr(X, "columns"):
        feature_names = [str(c) for c in X.columns]
    X, y = np.asarray(X), np.asarray(y)

    X_before = X[window_before_start : window_before_start + window_length]
    y_before = y[window_before_start : window_before_start + window_length]
    X_after = X[window_after_start : window_after_start + window_length]
    y_after = y[window_after_start : window_after_start + window_length]

    class_colors = _default_class_colors(np.unique(np.concatenate([y_before, y_after])))
    windows = (X_before, y_before, X_after, y_after)

    return [
        plot_feature_target_relationship(*windows, feature_names, class_colors, title=title_feat_target, viz_type=viz_type),
        plot_class_distribution(y_before, y_after, class_colors, title=title_class_dist),
        plot_feature_space(*windows, feature_names, class_colors, title=title_feat_space),
    ]


def plot_class_share_over_time(
    y: Sequence | np.ndarray | pd.Series,
    change_points: Sequence[int] | None = None,
    n_bins: int = 100,
    class_colors: Mapping | None = None,
    segment_labels: Sequence[str] | None = None,
    title: str | None = "Class share along the stream",
    legend: bool = True,
    ax: Axes | None = None,
) -> Figure:
    """Plot the class proportions along a stream as a stacked area chart.

    The stream is cut into `n_bins` consecutive bins of equal length and the share of
    every class is computed per bin. It shows prior drift $P(Y)$, classes that arrive
    in bursts and periods in which a class is absent.

    Args:
        y: Class labels in stream order.
        change_points: Positions (row indices) of known changes, drawn as vertical rules.
        n_bins: Number of consecutive bins the stream is cut into.
        class_colors: Mapping `{class: color}`; a default palette is used when omitted.
        segment_labels: Names of the segments between the change points, written above
            the axes. Requires one name more than there are change points.
        title: Axes title.
        legend: Whether to draw the class legend below the axes.
        ax: Axes to draw on; a new figure is created when omitted.

    Returns:
        The Matplotlib Figure holding the chart.

    Raises:
        ConfigurationError: If the number of `segment_labels` does not match the number of segments.
    """
    _ensure_matplotlib()
    labels = pd.Series(np.asarray(y))
    classes = sorted(labels.unique())
    colors = class_colors or _default_class_colors(classes)

    edges = np.linspace(0, len(labels), n_bins + 1)
    bins = pd.cut(np.arange(len(labels)), edges, right=False, labels=False)
    share = pd.crosstab(bins, labels.values, normalize="index").reindex(index=range(n_bins), columns=classes, fill_value=0.0)

    if ax is None:
        _, ax = plt.subplots(figsize=(12, 3))
    ax.stackplot(
        (edges[:-1] + edges[1:]) / 2,
        share.T.values,
        colors=[colors[c] for c in classes],
        labels=[str(c) for c in classes],
        edgecolor="white",
        linewidth=0.3,
    )
    _mark_change_points(ax, len(labels), change_points, segment_labels)
    ax.set_ylim(0, 1)
    ax.set_xlabel("Position in the stream")
    ax.set_ylabel("Class share")
    if title:
        ax.set_title(title, pad=16 if segment_labels is not None else None)
    if legend:
        ax.legend(ncol=min(len(classes), 6), loc="upper center", bbox_to_anchor=(0.5, -0.25), fontsize=8, frameon=False)
    return ax.figure


def plot_drift_schedule(
    probabilities: Sequence[float] | np.ndarray,
    change_points: Sequence[int] | None = None,
    transitions: Sequence[tuple[int, int]] | None = None,
    title: str | None = None,
    ax: Axes | None = None,
) -> Figure:
    """Plot the share of the second concept along a stream that blends two concepts.

    Args:
        probabilities: Share of the second concept at every position, for example
            `DriftBlender.schedule_probabilities()` or `probabilities` of a blend result.
        change_points: Positions at which the concept changes, drawn as dashed vertical rules.
        transitions: `(start, end)` of the transition around each change point, drawn as shaded
            bands; a transition without a width is not drawn.
        title: Axes title.
        ax: Axes to draw on; a new figure is created when omitted.

    Returns:
        The Matplotlib Figure holding the chart.
    """
    _ensure_matplotlib()
    values = np.asarray(probabilities, dtype=float)
    if ax is None:
        _, ax = plt.subplots(figsize=(12, 2.8))
    for low, high in transitions or []:
        if low < high:
            ax.axvspan(low, high, color="#FF6B35", alpha=0.15, linewidth=0)
    ax.plot(np.arange(len(values)), values, color="#FF6B35", linewidth=2.5)
    for point in change_points or []:
        ax.axvline(point, color="red", linestyle="--", linewidth=1)
    ax.set_xlim(0, max(len(values) - 1, 1))
    ax.set_ylim(-0.05, 1.05)
    ax.set_xlabel("Position in the stream")
    ax.set_ylabel("Share of concept B")
    ax.grid(True, alpha=0.3)
    if title:
        ax.set_title(title)
    return ax.figure


def plot_feature_over_time(
    values: Sequence | np.ndarray | pd.Series,
    y: Sequence | np.ndarray | pd.Series,
    change_points: Sequence[int] | None = None,
    n_bins: int = 100,
    min_count: int = 15,
    class_colors: Mapping | None = None,
    segment_labels: Sequence[str] | None = None,
    title: str | None = None,
    figsize: tuple[float, float] | None = None,
) -> Figure:
    """Plot the class-wise mean of one feature along a stream, one panel per class.

    The stream is cut into `n_bins` consecutive bins; the coloured line is the mean of
    the feature per bin and class, and the black segments are the class-wise mean of
    every segment between two change points. A level shift at a change point is drift
    of $P(X \\mid Y)$; movement inside a segment is drift that was not annotated.

    Args:
        values: Values of one feature in stream order. The name of a Series is used as the feature name.
        y: Class labels in stream order.
        change_points: Positions (row indices) of known changes, drawn as vertical rules.
        n_bins: Number of consecutive bins the stream is cut into.
        min_count: Bins with fewer samples of a class are left out of the line of that class.
        class_colors: Mapping `{class: color}`; a default palette is used when omitted.
        segment_labels: Names of the segments between the change points, written above the first panel.
        title: Figure title; by default it names the feature.
        figsize: Figure size; by default 12 inches wide and 1.4 inches per class.

    Returns:
        The Matplotlib Figure with one panel per class.

    Raises:
        DataValidationError: If `values` and `y` differ in length.
        ConfigurationError: If the number of `segment_labels` does not match the number of segments.
    """
    _ensure_matplotlib()
    feature = str(getattr(values, "name", None) or "feature")
    if len(values) != len(y):
        raise DataValidationError("`values` and `y` must have the same length.")
    frame = pd.DataFrame({"value": np.asarray(values, dtype=float), "label": np.asarray(y)})
    n = len(frame)
    classes = sorted(frame["label"].unique())
    colors = class_colors or _default_class_colors(classes)

    edges = np.linspace(0, n, n_bins + 1)
    mid = (edges[:-1] + edges[1:]) / 2
    frame["bin"] = pd.cut(np.arange(n), edges, right=False, labels=False)
    bounds = [0, *(change_points or []), n]
    frame["segment"] = np.searchsorted(bounds[1:-1], np.arange(n), side="right")
    binned = frame.groupby(["bin", "label"])["value"].agg(["mean", "count"])
    segment_mean = frame.groupby(["segment", "label"])["value"].mean()

    fig, axes = plt.subplots(len(classes), 1, figsize=figsize or (12, 1.4 * len(classes) + 0.8), sharex=True, squeeze=False)
    for i, (ax, cl) in enumerate(zip(axes[:, 0], classes)):
        stats = binned.xs(cl, level="label").reindex(range(n_bins))
        ax.plot(mid, stats["mean"].where(stats["count"] >= min_count), color=colors[cl], linewidth=1.1)
        for s, (lo, hi) in enumerate(zip(bounds[:-1], bounds[1:])):
            if (s, cl) in segment_mean.index:
                ax.hlines(segment_mean[s, cl], lo, hi, color="black", linewidth=1.5)
        _mark_change_points(ax, n, change_points, segment_labels if i == 0 else None)
        ax.set_ylabel(str(cl), fontsize=8)
        ax.grid(axis="y", alpha=0.3)
    axes[-1, 0].set_xlabel("Position in the stream")
    fig.suptitle(title or f"Class-wise mean of {feature} along the stream (line: bins, black: segment mean)", fontsize=11)
    fig.tight_layout()
    return fig
