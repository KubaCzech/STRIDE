"""Plots that compare the feature distributions of two windows per class, and heatmaps of the detectors' evidence."""

import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

from typing import TYPE_CHECKING, Union, Optional, Sequence, Callable
from enum import Enum
from matplotlib.colors import to_rgb
from matplotlib.patches import Patch
from matplotlib.lines import Line2D
from matplotlib.figure import Figure
from scipy.stats import gaussian_kde

from stride.exceptions import ConfigurationError, DataValidationError

if TYPE_CHECKING:
    from stride.results import DetectionResult

# TODO 2: legendy w histogramie, kde, ecdf
# TODO 4: nazwy osi


__all__ = [
    "PlotOptions",
    "plot_boxplot",
    "plot_ecdf",
    "plot_histogram",
    "plot_kde",
    "plot_qq",
    "plot_statistic_shift_heatmap",
    "plot_test_heatmap",
    "plot_violin",
]


def _class_name(label) -> str:
    """Readable class label: integral numbers without decimals, anything else as text."""
    if isinstance(label, (bool, np.bool_)):
        return str(label)
    if isinstance(label, (int, float, np.integer, np.floating)) and float(label).is_integer():
        return str(int(label))
    return str(label)


class PlotOptions(Enum):
    """Central values that a box plot or a violin plot can mark."""

    Mean = "mean"
    Median = "median"
    Both = "both"


def _plot_grid(
    X_before: pd.DataFrame,
    y_before: Union[pd.Series, np.ndarray],
    X_after: pd.DataFrame,
    y_after: Union[pd.Series, np.ndarray],
    draw: Callable[..., None],
    title: str,
    sharey: bool = True,
    save: Optional[str] = None,
    **options,
) -> Figure:
    """Draw one panel per feature (rows) and class (columns) that compares the two windows.

    Args:
        X_before: Features of the reference window.
        y_before: Labels of the reference window.
        X_after: Features of the detection window.
        y_after: Labels of the detection window.
        draw: Function that draws one panel; called as `draw(ax, old_vals, new_vals, colors, **options)`.
        title: Title of the figure.
        sharey: Whether all panels share the y axis.
        save: Optional file path to save the figure.
        **options: Further arguments of `draw`.

    Returns:
        The figure; the panel of a class that is missing from one of the windows is hidden.
    """
    y_before = np.asarray(y_before)
    y_after = np.asarray(y_after)
    colors = plt.rcParams["axes.prop_cycle"].by_key()["color"]
    features = X_before.columns
    classes = sorted(set(y_before).union(set(y_after)))

    fig, axes = plt.subplots(
        len(features), len(classes), figsize=(6 * len(classes), 5 * len(features)), sharey=sharey, squeeze=False
    )
    for i, feature in enumerate(features):
        for j, cl in enumerate(classes):
            ax = axes[i, j]
            old_vals = X_before.loc[y_before == cl, feature].dropna()
            new_vals = X_after.loc[y_after == cl, feature].dropna()
            if old_vals.empty or new_vals.empty:
                ax.set_visible(False)
                continue

            draw(ax, old_vals, new_vals, colors, **options)
            if i == 0:
                ax.set_title(f"Class {_class_name(cl)}")
            if j == 0:
                ax.set_ylabel(feature)

    fig.suptitle(title, fontsize=14)
    fig.tight_layout()
    if save is not None:
        fig.savefig(save)
    return fig


def _draw_boxplot(ax: plt.Axes, old_vals: pd.Series, new_vals: pd.Series, colors: Sequence[str], show_: PlotOptions) -> None:
    median_color, mean_color = None, None
    legend_elements = []

    if show_ == PlotOptions.Median:
        bp = ax.boxplot([old_vals, new_vals], tick_labels=["Before", "After"])
        median_color = bp["medians"][0].get_color()
    elif show_ == PlotOptions.Mean:
        bp = ax.boxplot(
            [old_vals, new_vals],
            tick_labels=["Before", "After"],
            showmeans=True,
            meanline=True,
            medianprops=dict(visible=False),
        )
        mean_color = bp["means"][0].get_color()
    elif show_ == PlotOptions.Both:
        bp = ax.boxplot([old_vals, new_vals], tick_labels=["Before", "After"], showmeans=True, meanline=True)
        median_color = bp["medians"][0].get_color()
        mean_color = bp["means"][0].get_color()
    else:
        raise ConfigurationError("Unsupported Boxplot option")
    ax.set_ylabel("Value of feature")

    if median_color is not None:
        legend_elements.append(Line2D([0], [0], color=median_color, lw=1, label="Median"))
    if mean_color is not None:
        legend_elements.append(Line2D([0], [0], color=mean_color, lw=1, linestyle="--", label="Mean"))
    ax.legend(handles=legend_elements)


def plot_boxplot(
    X_before: pd.DataFrame,
    y_before: Union[pd.Series, np.ndarray],
    X_after: pd.DataFrame,
    y_after: Union[pd.Series, np.ndarray],
    show_: PlotOptions = PlotOptions.Median,
    sharey: bool = True,
    save: Optional[str] = None,
) -> Figure:
    """Draw box plots of every feature in the two windows, one panel per feature and class.

    Args:
        X_before: Features of the reference window.
        y_before: Labels of the reference window.
        X_after: Features of the detection window.
        y_after: Labels of the detection window.
        show_: Whether to mark the median, the mean or both.
        sharey: Whether all panels share the y axis.
        save: Optional file path to save the figure.

    Returns:
        The figure with one row per feature and one column per class.

    Raises:
        ConfigurationError: If `show_` is not a member of `PlotOptions`.
    """
    return _plot_grid(
        X_before, y_before, X_after, y_after, _draw_boxplot, "Boxplot – Before vs After", sharey, save, show_=show_
    )


def _draw_histogram(ax: plt.Axes, old_vals: pd.Series, new_vals: pd.Series, colors: Sequence[str], bins: int) -> None:
    all_vals = np.concatenate([old_vals, new_vals])
    bin_edges = np.histogram_bin_edges(all_vals, bins=bins)

    ax.hist(old_vals, bins=bin_edges, alpha=0.6, density=False, label="Before", color=colors[0])
    ax.hist(new_vals, bins=bin_edges, alpha=0.6, density=False, label="After", color=colors[1])
    both_color = np.mean([to_rgb(colors[0]), to_rgb(colors[1])], axis=0)

    legend_elements = [
        Patch(facecolor=colors[0], alpha=0.6, label="Before"),
        Patch(facecolor=colors[1], alpha=0.6, label="After"),
        Patch(facecolor=both_color, alpha=0.6, label="Both"),
    ]
    ax.set_xlabel("Value of feature")
    ax.set_ylabel("Number of appearences")
    ax.legend(handles=legend_elements)


def plot_histogram(
    X_before: pd.DataFrame,
    y_before: Union[pd.Series, np.ndarray],
    X_after: pd.DataFrame,
    y_after: Union[pd.Series, np.ndarray],
    bins: int = 30,
    sharey: bool = True,
    save: Optional[str] = None,
) -> Figure:
    """Draw overlapping histograms of every feature in the two windows, one panel per feature and class.

    Args:
        X_before: Features of the reference window.
        y_before: Labels of the reference window.
        X_after: Features of the detection window.
        y_after: Labels of the detection window.
        bins: Number of bins; both windows use the same bin edges.
        sharey: Whether all panels share the y axis.
        save: Optional file path to save the figure.

    Returns:
        The figure with one row per feature and one column per class.
    """
    return _plot_grid(
        X_before, y_before, X_after, y_after, _draw_histogram, "Histogram - Before vs After", sharey, save, bins=bins
    )


def _draw_violin(ax: plt.Axes, old_vals: pd.Series, new_vals: pd.Series, colors: Sequence[str], show_: PlotOptions) -> None:
    if show_ not in (PlotOptions.Median, PlotOptions.Mean, PlotOptions.Both):
        raise ConfigurationError("Unsupported Violin plot option")
    ax.violinplot(
        [old_vals, new_vals],
        positions=[1, 2],
        showmeans=show_ in (PlotOptions.Mean, PlotOptions.Both),
        showmedians=show_ in (PlotOptions.Median, PlotOptions.Both),
    )
    ax.set_xticks([1, 2])
    ax.set_xticklabels(["Before", "After"])


def plot_violin(
    X_before: pd.DataFrame,
    y_before: Union[pd.Series, np.ndarray],
    X_after: pd.DataFrame,
    y_after: Union[pd.Series, np.ndarray],
    show_: PlotOptions = PlotOptions.Median,
    sharey: bool = True,
    save: Optional[str] = None,
) -> Figure:
    """Draw violin plots of every feature in the two windows, one panel per feature and class.

    Args:
        X_before: Features of the reference window.
        y_before: Labels of the reference window.
        X_after: Features of the detection window.
        y_after: Labels of the detection window.
        show_: Whether to mark the median, the mean or both.
        sharey: Whether all panels share the y axis.
        save: Optional file path to save the figure.

    Returns:
        The figure with one row per feature and one column per class.

    Raises:
        ConfigurationError: If `show_` is not a member of `PlotOptions`.
    """
    return _plot_grid(
        X_before, y_before, X_after, y_after, _draw_violin, "Violin Plot – Before vs After", sharey, save, show_=show_
    )


def _draw_qq(ax: plt.Axes, old_vals: pd.Series, new_vals: pd.Series, colors: Sequence[str]) -> None:
    levels = np.linspace(0.01, 0.99, 99)
    q_old = np.quantile(old_vals, levels)
    q_new = np.quantile(new_vals, levels)
    low, high = min(q_old.min(), q_new.min()), max(q_old.max(), q_new.max())

    ax.plot([low, high], [low, high], color="grey", linestyle="--", lw=1, label="No change")
    ax.scatter(q_old, q_new, s=12, color=colors[1], label="Quantiles")
    ax.set_xlabel("Before")
    ax.set_ylabel("After")
    ax.legend()


def plot_qq(
    X_before: pd.DataFrame,
    y_before: Union[pd.Series, np.ndarray],
    X_after: pd.DataFrame,
    y_after: Union[pd.Series, np.ndarray],
    sharey: bool = True,
    save: Optional[str] = None,
) -> Figure:
    """Draw two-sample quantile-quantile plots of every feature, one panel per feature and class.

    Each point pairs the same quantile (1%, 2%, ..., 99%) of the reference window (x) and the
    detection window (y). Points on the diagonal mean equal distributions; a parallel offset
    is a location shift and a different slope a change of spread.

    Args:
        X_before: Features of the reference window.
        y_before: Labels of the reference window.
        X_after: Features of the detection window.
        y_after: Labels of the detection window.
        sharey: Whether all panels share the y axis.
        save: Optional file path to save the figure.

    Returns:
        The figure with one row per feature and one column per class.
    """
    return _plot_grid(X_before, y_before, X_after, y_after, _draw_qq, "QQ Plot – Before vs After", sharey, save)


def _draw_kde(ax: plt.Axes, old_vals: pd.Series, new_vals: pd.Series, colors: Sequence[str]) -> None:
    x_min = min(min(old_vals), min(new_vals))
    x_max = max(max(old_vals), max(new_vals))
    x_range = np.linspace(x_min, x_max, 1000)

    for vals, label, color in ((old_vals, "Before", colors[0]), (new_vals, "After", colors[1])):
        if np.ptp(vals) == 0:
            # A constant sample has no density; mark its value instead.
            ax.axvline(float(np.asarray(vals)[0]), label=f"{label} (constant)", color=color)
        else:
            ax.plot(x_range, gaussian_kde(vals)(x_range), label=label, color=color)
    ax.legend()


def plot_kde(
    X_before: pd.DataFrame,
    y_before: Union[pd.Series, np.ndarray],
    X_after: pd.DataFrame,
    y_after: Union[pd.Series, np.ndarray],
    sharey: bool = True,
    save: Optional[str] = None,
) -> Figure:
    """Draw kernel density estimates of every feature in the two windows, one panel per feature and class.

    Args:
        X_before: Features of the reference window.
        y_before: Labels of the reference window.
        X_after: Features of the detection window.
        y_after: Labels of the detection window.
        sharey: Whether all panels share the y axis.
        save: Optional file path to save the figure.

    Returns:
        The figure with one row per feature and one column per class. A constant sample is marked
        with a vertical line at its value.
    """
    return _plot_grid(X_before, y_before, X_after, y_after, _draw_kde, "KDE Plot – Before vs After", sharey, save)


def _draw_ecdf(ax: plt.Axes, old_vals: pd.Series, new_vals: pd.Series, colors: Sequence[str]) -> None:
    def ecdf(x):
        x = np.sort(x)
        y = np.arange(1, len(x) + 1) / len(x)
        return x, y

    ax.plot(*ecdf(old_vals), label="Before", color=colors[0])
    ax.plot(*ecdf(new_vals), label="After", color=colors[1])
    ax.legend()


def plot_ecdf(
    X_before: pd.DataFrame,
    y_before: Union[pd.Series, np.ndarray],
    X_after: pd.DataFrame,
    y_after: Union[pd.Series, np.ndarray],
    sharey: bool = True,
    save: Optional[str] = None,
) -> Figure:
    """Draw empirical distribution functions of every feature in the two windows, one panel per feature and class.

    Args:
        X_before: Features of the reference window.
        y_before: Labels of the reference window.
        X_after: Features of the detection window.
        y_after: Labels of the detection window.
        sharey: Whether all panels share the y axis.
        save: Optional file path to save the figure.

    Returns:
        The figure with one row per feature and one column per class.
    """
    return _plot_grid(X_before, y_before, X_after, y_after, _draw_ecdf, "ECDF – Before vs After", sharey, save)


def _class_feature_frame(result: "DetectionResult | pd.DataFrame", measure: str, column: str) -> pd.DataFrame:
    """Turn the evidence of one measure into a frame with one row per class and one column per feature.

    Measurements without a feature (the imbalance ratio) are left out; pairs that could not be
    compared stay `NaN`.

    Raises:
        DataValidationError: If the evidence has no measurement of that measure for any feature.
    """
    evidence = result if isinstance(result, pd.DataFrame) else result.evidence
    rows = evidence[(evidence["measure"] == measure) & evidence["feature"].notna()]
    if rows.empty or column not in rows.columns or rows[column].isna().all():
        available = ", ".join(repr(m) for m in evidence.loc[evidence["feature"].notna(), "measure"].unique())
        raise DataValidationError(f"The result has no {column!r} of the measure {measure!r}; measures available: {available}.")
    frame = rows.pivot(index="class", columns="feature", values=column)
    frame = frame.reindex(index=list(dict.fromkeys(rows["class"])), columns=list(dict.fromkeys(rows["feature"])))
    frame.index = [_class_name(label) for label in frame.index]
    frame.columns = [str(feature) for feature in frame.columns]
    return frame.astype(float)


def _draw_class_feature_heatmap(
    values: pd.DataFrame, ax: plt.Axes | None, annotate: bool | None, fmt: str, title: str, **heatmap_kwargs
) -> Figure:
    """Draw a class x feature heatmap; cells are annotated by default when there are at most 60 of them."""
    if ax is None:
        _, ax = plt.subplots(figsize=(max(6.0, 0.4 * values.shape[1] + 2.5), max(2.5, 0.45 * values.shape[0] + 1.8)))
    annotate = values.size <= 60 if annotate is None else annotate
    annotations = values.map(lambda v: "" if np.isnan(v) else fmt.format(v).replace("-", "−")) if annotate else None
    sns.heatmap(values, annot=annotations, fmt="", linewidths=0.5, linecolor="white", ax=ax, **heatmap_kwargs)
    ax.set_xlabel("Feature")
    ax.set_ylabel("Class")
    ax.set_title(title)
    ax.tick_params(axis="y", rotation=0)
    return ax.figure


def plot_statistic_shift_heatmap(
    result: "DetectionResult | pd.DataFrame",
    statistic: str = "mean",
    limit: float = 1.0,
    annotate: bool | None = None,
    cbar: bool = True,
    title: str | None = None,
    ax: plt.Axes | None = None,
    save: str | None = None,
) -> Figure:
    """Plot the relative change of one descriptive statistic for every class (rows) and feature (columns).

    Args:
        result: Result of `DescriptiveStatisticsDetector.detect`, or its evidence table.
        statistic: Statistic to show, e.g. `"mean"`, `"median"` or `"std"`.
        limit: Relative change at which the colour scale saturates (1.0 is a change of 100%).
        annotate: Whether to write the change in every cell; by default only for at most 60 cells.
        cbar: Whether to draw the colour bar.
        title: Axes title; by default it names the statistic.
        ax: Axes to draw on; a new figure is created when omitted.
        save: Optional file path to save the generated figure.

    Returns:
        Diverging heatmap centred at 0 (red: the statistic increased, blue: it decreased).

    Raises:
        DataValidationError: If `statistic` was not evaluated in `result`.
    """
    values = _class_feature_frame(result, statistic, "value")
    fig = _draw_class_feature_heatmap(
        values,
        ax,
        annotate,
        "{:+.0%}",
        title or f"Relative change of the class-wise {statistic}",
        cmap="RdBu_r",
        vmin=-limit,
        vmax=limit,
        center=0,
        cbar=cbar,
        cbar_kws={"label": f"Relative change (clipped at ±{limit:.0%})", "format": "{x:+.0%}"},
    )
    if save is not None:
        fig.savefig(save)
    return fig


def plot_test_heatmap(
    result: "DetectionResult | pd.DataFrame",
    test: str = "kolmogorov_smirnov",
    value: str = "value",
    vmax: float | None = None,
    mark_drift: bool = True,
    annotate: bool | None = None,
    cbar: bool = True,
    title: str | None = None,
    ax: plt.Axes | None = None,
    save: str | None = None,
) -> Figure:
    """Plot the result of one statistical test for every class (rows) and feature (columns).

    Args:
        result: Result of `StatisticalTestsDetector.detect`, or its evidence table.
        test: Measure to show, as the text value of a `StatisticalTestType`, e.g.
            `"kolmogorov_smirnov"`, `"wasserstein"` or `"jensen_shannon"`.
        value: Column of the evidence to show: `"value"` (the test statistic or the distance) or
            `"p_value"` (hypothesis tests only).
        vmax: Upper end of the colour scale; by default the largest value.
        mark_drift: Whether to mark the cells in which the test flags the pair with a dot.
        annotate: Whether to write the value in every cell; by default only for at most 60 cells.
        cbar: Whether to draw the colour bar.
        title: Axes title; by default it names the test and the value.
        ax: Axes to draw on; a new figure is created when omitted.
        save: Optional file path to save the generated figure.

    Returns:
        Sequential heatmap; classes missing from one of the windows are left blank.

    Raises:
        DataValidationError: If `test` was not evaluated in `result`, or has no such `value`.
    """
    test = getattr(test, "value", test)
    values = _class_feature_frame(result, test, value)
    label = "p-value" if value == "p_value" else "statistic" if test in ("kolmogorov_smirnov", "anderson_darling") else "value"
    fig = _draw_class_feature_heatmap(
        values,
        ax,
        annotate,
        "{:.2f}",
        title or f"{test.replace('_', ' ').capitalize()}: {label}",
        cmap="Blues",
        vmin=0,
        vmax=vmax,
        cbar=cbar,
        cbar_kws={"label": label},
    )
    if mark_drift:
        drift = _class_feature_frame(result, test, "flagged").to_numpy() == 1
        rows, cols = np.nonzero(drift)
        fig_ax = ax if ax is not None else fig.axes[0]
        fig_ax.scatter(cols + 0.5, rows + 0.82, s=6, color="black", marker="o", linewidths=0)
    if save is not None:
        fig.savefig(save)
    return fig
