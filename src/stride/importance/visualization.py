"""Figures of the feature importance analysis."""

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.axes import Axes
from matplotlib.figure import Figure

from stride.exceptions import ConfigurationError
from stride.plotting._axes import figure_and_axes
from stride.results import Explanation
from stride.validation import check_option

from .methods import ImportanceScores

__all__ = ["plot_drift_importance", "plot_predictive_importance_shift"]

_PLOT_TYPES = ("bar", "box")
_DRIFT_COLOR = "#e74c3c"
_BEFORE_COLOR = "#1abc9c"
_AFTER_COLOR = "#f39c12"


def _scores_of(explanation: Explanation, key: str, analysis: str) -> ImportanceScores:
    if key not in explanation.details:
        raise ConfigurationError(f"This explanation holds no {analysis} analysis; run the explainer with it.")
    return explanation.details[key]


def _has_scores_per_feature(scores: ImportanceScores) -> bool:
    return scores.scores.ndim == 2 and scores.scores.shape[0] == len(scores.feature_names)


def _note_instead_of_boxes(ax: Axes) -> None:
    ax.text(
        0.5,
        0.5,
        "Boxplot not available (SHAP/LIME 1D result)",
        horizontalalignment="center",
        verticalalignment="center",
        transform=ax.transAxes,
    )
    ax.set_axis_off()


def plot_drift_importance(explanation: Explanation, plot_type: str = "bar", ax: Axes | None = None) -> Figure:
    """Draw the importance of the features for telling the two windows apart.

    Args:
        explanation: Result of `FeatureImportanceExplainer.explain` with the analysis `"drift"`.
        plot_type: `"bar"` for the mean with its standard deviation, `"box"` for the distribution of
            the single scores.
        ax: Axes to draw on; by default a new figure. The title of the figure, which names the
            importance method, is drawn only on a new figure.

    Returns:
        The Matplotlib figure.

    Raises:
        ConfigurationError: If the explanation holds no drift analysis, or `plot_type` is unknown.
    """
    check_option(plot_type, _PLOT_TYPES, "plot_type")
    scores = _scores_of(explanation, "drift_scores", "drift")
    names = scores.feature_names
    drift_type = "Concept Drift (X+Y)" if explanation.details["include_target"] else "Data Drift (X-only)"

    fig, ax, own_figure = figure_and_axes(ax, (10, 6))
    title = f"Feature Importance for {drift_type} Analysis - {scores.method}"
    if own_figure:
        fig.suptitle(title, fontsize=14, fontweight="bold")

    if plot_type == "bar":
        positions = np.arange(len(names))
        ax.bar(positions, scores.mean, yerr=scores.std, color=_DRIFT_COLOR, alpha=0.8, edgecolor="black", capsize=5)
        ax.set_ylabel(f"Importance Score ({scores.method})")
        ax.set_title(f"Feature Importance for Detecting Time-Period ({drift_type})")
        ax.set_xticks(positions)
        ax.set_xticklabels(names, rotation=45, ha="right")
        ax.grid(True, alpha=0.3, axis="y")
    elif _has_scores_per_feature(scores):
        boxes = ax.boxplot(list(scores.scores), tick_labels=names, patch_artist=True, notch=True, showmeans=True)
        plt.setp(ax.get_xticklabels(), rotation=45, ha="right")
        for patch in boxes["boxes"]:
            patch.set_facecolor(_DRIFT_COLOR)
            patch.set_alpha(0.7)
        ax.set_ylabel(f"{scores.method} Score")
        ax.set_xlabel("Features")
        ax.set_title(f"Distribution of {scores.method} Scores")
        ax.grid(True, alpha=0.3, axis="y")
    else:
        _note_instead_of_boxes(ax)

    if own_figure:
        fig.tight_layout()
    return fig


def plot_predictive_importance_shift(explanation: Explanation, plot_type: str = "bar", ax: Axes | None = None) -> Figure:
    """Draw the importance of the features for predicting the label, before and after the drift.

    Args:
        explanation: Result of `FeatureImportanceExplainer.explain` with the analysis `"predictive"`.
        plot_type: `"bar"` for the means with their standard deviations, `"box"` for the
            distributions of the single scores.
        ax: Axes to draw on; by default a new figure. The title of the figure, which names the
            importance method, is drawn only on a new figure.

    Returns:
        The Matplotlib figure.

    Raises:
        ConfigurationError: If the explanation holds no predictive analysis, or `plot_type` is unknown.
    """
    check_option(plot_type, _PLOT_TYPES, "plot_type")
    before = _scores_of(explanation, "scores_before", "predictive")
    after = _scores_of(explanation, "scores_after", "predictive")
    names = before.feature_names
    n_features = len(names)

    fig, ax, own_figure = figure_and_axes(ax, (10, 6))
    title = f"Predictive Feature Importance (Model Before vs After Drift) - {before.method}"
    if own_figure:
        fig.suptitle(title, fontsize=14, fontweight="bold")

    if plot_type == "bar":
        positions = np.arange(n_features)
        width = 0.35
        for offset, scores, label, color in (
            (-width / 2, before, "Model trained before the drift", _BEFORE_COLOR),
            (width / 2, after, "Model trained after the drift", _AFTER_COLOR),
        ):
            ax.bar(
                positions + offset,
                scores.mean,
                width,
                yerr=scores.std,
                label=label,
                color=color,
                alpha=0.8,
                edgecolor="black",
                capsize=5,
            )
        ax.set_ylabel(f"Importance Score ({before.method})")
        ax.set_title("Feature Importance for Predicting Target Class")
        ax.set_xticks(positions)
        ax.set_xticklabels(names)
        ax.legend()
        ax.grid(True, alpha=0.3, axis="y")
    elif _has_scores_per_feature(before) and _has_scores_per_feature(after):
        drawn = []
        for offset, scores, color in ((-0.2, before, _BEFORE_COLOR), (0.2, after, _AFTER_COLOR)):
            boxes = ax.boxplot(
                list(scores.scores),
                positions=np.arange(n_features) * 2 + offset,
                widths=0.3,
                patch_artist=True,
                showmeans=True,
                notch=True,
            )
            for patch in boxes["boxes"]:
                patch.set_facecolor(color)
                patch.set_alpha(0.7)
            drawn.append(boxes["boxes"][0])
        ax.set_ylabel(f"{before.method} Score")
        ax.set_xlabel("Features")
        ax.set_title(f"Distribution of {before.method} Scores")
        ax.set_xticks(np.arange(n_features) * 2)
        ax.set_xticklabels(names)
        ax.legend(drawn, ["Before Drift", "After Drift"], loc="upper right")
        ax.grid(True, alpha=0.3, axis="y")
    else:
        _note_instead_of_boxes(ax)

    if own_figure:
        fig.tight_layout()
    return fig
