"""Figures of the decision boundary analysis: the two decision maps and the map of disagreement."""

import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.figure import Figure

from stride.plotting._axes import figure_and_axes
from stride.results import Explanation

__all__ = ["plot_categorical_drift_map", "plot_decision_boundary"]


def plot_decision_boundary(explanation: Explanation, title: str = "Decision Boundary Analysis") -> Figure:
    """Draw the decision maps of the two windows side by side.

    The hue of a point of the map is the predicted class and its brightness the confidence of the
    classifier, so the boundary shows as a dark band. The samples of each window lie on top.

    Args:
        explanation: Result of `DecisionBoundaryExplainer.explain`.
        title: Title of the figure.

    Returns:
        The Matplotlib figure with one panel per window.
    """
    details = explanation.details
    maps = {"Before drift": details["map_before"], "After drift": details["map_after"]}
    x_label, y_label = details["axis_labels"]

    classes = np.unique(np.concatenate([window.y for window in maps.values()]))
    n_classes = len(classes)
    cmap = plt.get_cmap("tab10" if n_classes <= 10 else "tab20")
    position = {label: i / max(1, n_classes - 1) if n_classes > 1 else 0.0 for i, label in enumerate(classes)}

    fig, axes = plt.subplots(1, 2, figsize=(16, 8))
    fig.suptitle(title, fontsize=16)

    for ax, (name, window) in zip(axes, maps.items()):
        shade = np.zeros(window.labels.shape, dtype=float)
        for label, value in position.items():
            shade[window.labels == label] = value
        hsv = mcolors.rgb_to_hsv(cmap(shade)[..., :3])
        hsv[..., 2] = window.confidence
        ax.imshow(mcolors.hsv_to_rgb(hsv), extent=window.bounds, origin="lower", aspect="auto")

        for label in classes:
            mask = window.y == label
            if not np.any(mask):
                continue
            ax.scatter(
                window.X_2d[mask, 0],
                window.X_2d[mask, 1],
                c=[cmap(position[label])],
                label=f"Class {label}",
                edgecolor="white",
                s=30,
                alpha=0.9,
                linewidth=0.5,
            )
        ax.set_title(name)
        ax.set_xlabel(x_label)
        ax.set_ylabel(y_label)

    handles, labels = axes[0].get_legend_handles_labels()
    seen = dict(zip(labels, handles))
    for handle, label in zip(*axes[1].get_legend_handles_labels()):
        seen.setdefault(label, handle)
    fig.legend(seen.values(), seen.keys(), loc="lower center", ncol=min(n_classes, 5), bbox_to_anchor=(0.5, 0.0))

    fig.tight_layout(rect=[0, 0.05, 1, 0.95])
    return fig


def plot_categorical_drift_map(explanation: Explanation, ax: plt.Axes | None = None) -> Figure:
    """Draw the regions in which the two classifiers disagree, one colour per rule.

    The map covers the grid of the detection window; the colours follow the order of the table
    `rules` of the explanation.

    Args:
        explanation: Result of `DecisionBoundaryExplainer.explain`.
        ax: Axes to draw on; by default a new figure.

    Returns:
        The Matplotlib figure. Without any rule it holds a note instead of a map.
    """
    details = explanation.details
    rule_map = details["rule_map"]
    x_min, x_max, y_min, y_max = details["map_after"].bounds
    x_label, y_label = details["axis_labels"]
    n_rules = len(explanation.tables["rules"])

    fig, ax, _ = figure_and_axes(ax, (8, 8))
    if n_rules > 0:
        base = plt.get_cmap("tab10" if n_rules <= 10 else "tab20", n_rules)
        cmap = mcolors.ListedColormap(["#f0f0f0"] + [mcolors.rgb2hex(base(i)) for i in range(n_rules)])
        norm = mcolors.BoundaryNorm(np.arange(-0.5, n_rules + 1.5, 1), cmap.N)
        image = ax.imshow(
            rule_map,
            cmap=cmap,
            norm=norm,
            extent=[x_min, x_max, y_min, y_max],
            origin="lower",
            aspect="auto",
            interpolation="nearest",
        )
        colorbar = fig.colorbar(image, ax=ax, ticks=np.arange(0, n_rules + 1), fraction=0.046, pad=0.04)
        colorbar.ax.set_yticklabels(["Stable", *explanation.tables["rules"]["rule"]])
    else:
        ax.text(0.5, 0.5, "No Drift / Disagreement Detected", ha="center", va="center", transform=ax.transAxes)
        ax.set_xlim(x_min, x_max)
        ax.set_ylim(y_min, y_max)

    ax.set_title("Categorical Drift Map (Disagreement)")
    ax.set_xlabel(x_label)
    ax.set_ylabel(y_label)
    return fig
