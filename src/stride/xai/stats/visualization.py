import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

from typing import Mapping, Union, Optional, Sequence, Callable
from enum import Enum
from functools import wraps
from matplotlib.colors import to_rgb
from matplotlib.patches import Patch
from matplotlib.lines import Line2D
from matplotlib.figure import Figure
from scipy.stats import gaussian_kde

# TODO 2: legendy w histogramie, kde, ecdf
# TODO 3: wspólna oś y, jesli nie to zrobic sharey
# TODO 4: nazwy osi


def _class_name(label) -> str:
    """Readable class label: integral numbers without decimals, anything else as text."""
    if isinstance(label, (bool, np.bool_)):
        return str(label)
    if isinstance(label, (int, float, np.integer, np.floating)) and float(label).is_integer():
        return str(int(label))
    return str(label)


class PlotOptions(Enum):
    Mean = "mean"
    Median = "median"
    Both = "both"


def plot(title: str, sharey: bool = True, palette: Optional[Sequence[str]] = None) -> Callable:
    """Decorator that wraps a plotting function into a grid of subplots over features and class labels.

    The decorated function is called once per subplot and must accept
    the following keyword arguments:
    - ax : matplotlib.axes.Axes
    - old_vals : pd.Series
    - new_vals : pd.Series
    - feature : str
    - cl : list
    - colors : sequence of str

    Args:
        title: Title of the entire figure.
        sharey: Whether all subplots share the Y axis. Defaults to True.
        palette: Color palette used for plots. If None, Matplotlib default colors are used.

    Returns:
        A decorator that converts a single-axes plotting function
        into a grid-based plot returning a matplotlib Figure.
    """

    def decorator(plot_func):
        @wraps(plot_func)
        def wrapper(
            X_before: pd.DataFrame,
            y_before: Union[pd.Series, np.ndarray],
            X_after: pd.DataFrame,
            y_after: Union[pd.Series, np.ndarray],
            *args,
            save=None,
            **kwargs,
        ) -> Figure:
            if hasattr(y_before, "values"):
                y_before = y_before.values
            if hasattr(y_after, "values"):
                y_after = y_after.values

            if palette is None:
                default_colors = plt.rcParams["axes.prop_cycle"].by_key()["color"]
            else:
                default_colors = palette
            kwargs["default_colors"] = default_colors

            features = X_before.columns
            classes = sorted(set(y_before).union(set(y_after)))

            fig, axes = plt.subplots(len(features), len(classes), figsize=(6 * len(classes), 5 * len(features)), sharey=sharey)

            # normalize axes shape
            if len(features) == 1:
                axes = axes[None, :]
            if len(classes) == 1:
                axes = axes[:, None]

            for i, feature in enumerate(features):
                for j, cl in enumerate(classes):
                    ax = axes[i, j]

                    old_vals = X_before.loc[y_before == cl, feature].dropna()
                    new_vals = X_after.loc[y_after == cl, feature].dropna()

                    if old_vals.empty or new_vals.empty:
                        ax.set_visible(False)
                        continue

                    plot_func(
                        ax=ax,
                        old_vals=old_vals,
                        new_vals=new_vals,
                        feature=feature,
                        cl=cl,
                        colors=default_colors,
                        *args,
                        **kwargs,
                    )

                    if i == 0:
                        ax.set_title(f"Class {_class_name(cl)}")
                    if j == 0:
                        ax.set_ylabel(feature)

            fig.suptitle(title, fontsize=14)
            plt.tight_layout()
            if save is not None and isinstance(save, str):
                plt.savefig(save)
            return fig

        return wrapper

    return decorator


# 1. Boxplot
@plot("Boxplot – Before vs After")
def plot_boxplot(
    ax: plt.Axes,
    old_vals: pd.Series,
    new_vals: pd.Series,
    feature: str,
    show_: PlotOptions = PlotOptions.Median,
    save=None,
    **_,
) -> None:
    """Draw a boxplot comparing distributions of two data blocks.

    Args:
        X_before: Feature data from first data block.
        y_before: Class labels from first data block.
        X_after: Feature data from second data block.
        y_after: Class labels from second data block.
        show_: Option to show Mean, Median or Both in the boxplot. Defaults to PlotOptions.Median.
        save: Optional file path to save the generated figure.

    Returns:
        The matplotlib Figure object with subplots across features and classes.
    """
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
        raise ValueError("Unsupported Boxplot option")
    ax.set_ylabel("Value of feature")

    if median_color is not None:
        legend_elements.append(Line2D([0], [0], color=median_color, lw=1, label="Median"))
    if mean_color is not None:
        legend_elements.append(Line2D([0], [0], color=mean_color, lw=1, linestyle="--", label="Mean"))
    ax.legend(handles=legend_elements)


# 2. Histogram
@plot("Histogram - Before vs After")
def plot_histogram(
    ax: plt.Axes, old_vals: pd.Series, new_vals: pd.Series, colors: Sequence[str], bins: int = 30, save=None, **_
) -> None:
    """Draw overlapping histograms for distributions of two data blocks.

    Args:
        X_before: Feature data from first data block.
        y_before: Class labels from first data block.
        X_after: Feature data from second data block.
        y_after: Class labels from second data block.
        bins: Number of histogram bins. Defaults to 30.
        save: Optional file path to save the generated figure.

    Returns:
        The matplotlib Figure object with subplots across features and classes.
    """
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


# 3. Violin Plot
@plot("Violin Plot – Before vs After")
def plot_violin(ax: plt.Axes, old_vals: pd.Series, new_vals: pd.Series, show_: PlotOptions, **_) -> None:
    """Draw a violin plot comparing distributions of two data blocks.

    Args:
        X_before: Feature data from first data block.
        y_before: Class labels from first data block.
        X_after: Feature data from second data block.
        y_after: Class labels from second data block.
        show_: Option to show Mean, Median or Both. Defaults to PlotOptions.Median.

    Returns:
        The matplotlib Figure object with subplots across features and classes.
    """
    data = [old_vals, new_vals]
    if show_ == PlotOptions.Median:
        ax.violinplot(data, positions=[1, 2], showmeans=False, showmedians=True)
    elif show_ == PlotOptions.Mean:
        ax.violinplot(data, positions=[1, 2], showmeans=True, showmedians=False)
    else:
        raise ValueError("Unsupported Violin plot option")
    ax.set_xticks([1, 2])
    ax.set_xticklabels(["Before", "After"])


# 4. QQ Plot
@plot("QQ Plot – Before vs After")
def plot_qq(ax: plt.Axes, old_vals: pd.Series, new_vals: pd.Series, colors: Sequence[str], **_) -> None:
    """Draw a two-sample quantile-quantile plot of two data blocks.

    Each point pairs the same quantile (1%, 2%, ..., 99%) of the first block (x) and the
    second block (y). Points on the diagonal mean equal distributions; a parallel offset
    is a location shift and a different slope a change of spread.

    Args:
        X_before: Feature data from first data block.
        y_before: Class labels from first data block.
        X_after: Feature data from second data block.
        y_after: Class labels from second data block.

    Returns:
        The matplotlib Figure object with subplots across features and classes.
    """
    levels = np.linspace(0.01, 0.99, 99)
    q_old = np.quantile(old_vals, levels)
    q_new = np.quantile(new_vals, levels)
    low, high = min(q_old.min(), q_new.min()), max(q_old.max(), q_new.max())

    ax.plot([low, high], [low, high], color="grey", linestyle="--", lw=1, label="No change")
    ax.scatter(q_old, q_new, s=12, color=colors[1], label="Quantiles")
    ax.set_xlabel("Before")
    ax.set_ylabel("After")
    ax.legend()


# 5. KDE Plot
@plot("KDE Plot – Before vs After")
def plot_kde(ax: plt.Axes, old_vals: pd.Series, new_vals: pd.Series, colors: Sequence[str], **_) -> None:
    """Draw a Kernel Density Estimation plot comparing distributions of two data blocks.

    Args:
        X_before: Feature data from first data block.
        y_before: Class labels from first data block.
        X_after: Feature data from second data block.
        y_after: Class labels from second data block.

    Returns:
        The matplotlib Figure object with subplots across features and classes.
    """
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


# 6. ECDF Plot
@plot("ECDF – Before vs After")
def plot_ecdf(ax: plt.Axes, old_vals: pd.Series, new_vals: pd.Series, colors: Sequence[str], **_) -> None:
    """Draw an Empirical CDF plot comparing distributions of two data blocks.

    Args:
        X_before: Feature data from first data block.
        y_before: Class labels from first data block.
        X_after: Feature data from second data block.
        y_after: Class labels from second data block.

    Returns:
        The matplotlib Figure object with subplots across features and classes.
    """

    def ecdf(x):
        x = np.sort(x)
        y = np.arange(1, len(x) + 1) / len(x)
        return x, y

    ax.plot(*ecdf(old_vals), label="Before", color=colors[0])
    ax.plot(*ecdf(new_vals), label="After", color=colors[1])
    ax.legend()


def _class_feature_frame(details: Mapping, key: str) -> pd.DataFrame:
    """Turn `{class: {feature: {key: value}}}` into a frame with one row per class and one column per feature.

    Pseudo-features such as `__class_ratio__` are left out; missing values become `NaN`.
    """
    features = list(dict.fromkeys(f for per_class in details.values() for f in per_class if not str(f).startswith("__")))
    values = [[(details[cl].get(f) or {}).get(key) for f in features] for cl in details]
    frame = pd.DataFrame(values, index=[_class_name(cl) for cl in details], columns=[str(f) for f in features])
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
    stat_shifts: Mapping,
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
        stat_shifts: `{class: {feature: {statistic: relative change}}}`, e.g.
            `DescriptiveStatisticsDriftDetector.stat_shifts` after `detect`.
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
        ValueError: If `statistic` is not available in `stat_shifts`.
    """
    values = _class_feature_frame(stat_shifts, statistic)
    if values.isna().all().all():
        raise ValueError(f"Statistic {statistic!r} is not available in `stat_shifts`.")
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
    test_details: Mapping,
    value: str = "stat",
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
        test_details: `{class: {feature: {...}}}` of one test, e.g.
            `StatisticalTestsDriftDetector.drift_details["kolmogorov_smirnov"]` after `detect`.
        value: Entry to show, e.g. `"stat"` or `"p_value"` (KS, AD), `"js_div"`, `"kl_div"` or `"wd"`.
        vmax: Upper end of the colour scale; by default the largest value.
        mark_drift: Whether to mark the cells in which the test signals drift with a dot.
        annotate: Whether to write the value in every cell; by default only for at most 60 cells.
        cbar: Whether to draw the colour bar.
        title: Axes title; by default it names `value`.
        ax: Axes to draw on; a new figure is created when omitted.
        save: Optional file path to save the generated figure.

    Returns:
        Sequential heatmap; classes missing from one of the blocks are left blank.

    Raises:
        ValueError: If `value` is not available in `test_details`.
    """
    values = _class_feature_frame(test_details, value)
    if values.isna().all().all():
        raise ValueError(f"Value {value!r} is not available in `test_details`.")
    fig = _draw_class_feature_heatmap(
        values,
        ax,
        annotate,
        "{:.2f}",
        title or f"Test result: {value}",
        cmap="Blues",
        vmin=0,
        vmax=vmax,
        cbar=cbar,
        cbar_kws={"label": value},
    )
    if mark_drift:
        drift = _class_feature_frame(test_details, "drift").to_numpy() == 1
        rows, cols = np.nonzero(drift)
        fig_ax = ax if ax is not None else fig.axes[0]
        fig_ax.scatter(cols + 0.5, rows + 0.82, s=6, color="black", marker="o", linewidths=0)
    if save is not None:
        fig.savefig(save)
    return fig
