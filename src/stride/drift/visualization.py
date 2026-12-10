"""Table and figure of the drifts detected in the errors of a model."""

from collections.abc import Sequence
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd
from numpy.typing import ArrayLike

from stride.exceptions import OptionalDependencyError
from stride.results import DriftDescription
from stride.validation import check_option

if TYPE_CHECKING:
    import plotly.graph_objects as go

__all__ = [
    "DRIFT_SUMMARY_COLUMNS",
    "GROUND_TRUTH_COLUMNS",
    "PLOT_STYLES",
    "compare_with_ground_truth",
    "plot_drift_detection",
    "summarize_drifts",
]

DRIFT_SUMMARY_COLUMNS: tuple[str, ...] = (
    "start",
    "end",
    "duration",
    "detected_at",
    "start_error_rate",
    "end_error_rate",
    "error_rate_increase",
)
"""Columns of the table of `summarize_drifts`, in this order."""

GROUND_TRUTH_COLUMNS: tuple[str, ...] = (
    "start",
    "nearest_point",
    "delay",
    "transition_start",
    "transition_end",
    "delay_from_transition_start",
)
"""Columns of the table of `compare_with_ground_truth`, in this order."""

PLOT_STYLES: tuple[str, ...] = ("paper", "plain")
"""Styles of `plot_drift_detection`."""


def summarize_drifts(
    drift_descriptions: Sequence[DriftDescription],
    error_rate: ArrayLike,
    rate_calculation_sample_size: int,
    take_max_for_end: bool = True,
) -> pd.DataFrame:
    """Place the detected drifts on the curve of the error rate.

    The error rate is a moving average over `rate_calculation_sample_size` errors, so its first
    value belongs to the position `rate_calculation_sample_size` of the stream. The positions of
    the table are counted on that axis: the start and the end of a description are moved by the
    sample size, which puts them at the end of the averaging window that begins there.

    Args:
        drift_descriptions: Descriptions from `ErrorRateDriftDescriptor.describe_all` or
            `run_drift_detection`. They are not changed.
        error_rate: Moving average of the errors, one value per position from
            `rate_calculation_sample_size` on.
        rate_calculation_sample_size: Number of errors behind every value of `error_rate`.
        take_max_for_end: Whether the end of a drift is moved to the highest error rate between its
            start and its estimated end.

    Returns:
        One row per drift with the columns of `DRIFT_SUMMARY_COLUMNS`: `start`, `end` and
        `duration` on the axis of the curve (the position in the stream plus the sample size),
        `detected_at` as reported by the detector (a position in the stream, not moved), the error
        rates at the start and at the end, and their difference.
    """
    error_rate = np.asarray(error_rate, dtype=float)
    size = rate_calculation_sample_size
    last = len(error_rate) - 1

    def clip(position: int) -> int:
        return max(0, min(position - size, last))

    rows = []
    for drift in drift_descriptions:
        if drift.drift_start_index is not None:
            start = drift.drift_start_index
        else:
            start = max(0, (drift.detected_at or 0) - (drift.drift_duration or 0))
        end = drift.drift_end_index if drift.drift_end_index is not None else (drift.detected_at or 0)
        start += size
        end += size

        start_idx, end_idx = clip(start), clip(end)
        if start_idx <= end_idx:
            if take_max_for_end:
                end = start_idx + int(np.argmax(error_rate[start_idx : end_idx + 1])) + size
            else:
                end = end_idx + size

        start_plot = max(size, min(start, size + last))
        end_plot = max(size, min(end, size + last))
        start_idx, end_idx = clip(start), clip(end)
        rows.append(
            {
                "start": start_plot,
                "end": end_plot,
                "duration": end_plot - start_plot,
                "detected_at": drift.detected_at,
                "start_error_rate": float(error_rate[start_idx]),
                "end_error_rate": float(error_rate[end_idx]),
                "error_rate_increase": float(error_rate[end_idx] - error_rate[start_idx]),
            }
        )
    return pd.DataFrame(rows, columns=list(DRIFT_SUMMARY_COLUMNS))


def compare_with_ground_truth(
    drift_summary: pd.DataFrame,
    ground_truth_points: Sequence[int],
    ground_truth_intervals: Sequence[tuple[int, int]] | None = None,
) -> pd.DataFrame:
    """Measure how far the detected drifts start from the known change points of a stream.

    Args:
        drift_summary: Table of `summarize_drifts`.
        ground_truth_points: Positions at which the concept of the stream changes, for example
            `ground_truth_drift_points` of a semi-synthetic dataset.
        ground_truth_intervals: `(start, end)` of the transitions around those points, for a
            gradual drift.

    Returns:
        One row per drift, in the order of `drift_summary`, with the columns of
        `GROUND_TRUTH_COLUMNS`: `start` of the drift as in the summary, `nearest_point` (the change
        point closest to it), `delay` (`start - nearest_point`; negative when the drift starts
        before the point), and, when a transition contains that point, `transition_start`,
        `transition_end` and `delay_from_transition_start`; these three are missing otherwise.
        Empty when there are no change points.

        `start` lies on the axis of the error-rate curve, which `summarize_drifts` moves by the
        sample size of the rate; the change points are taken as they are given.
    """
    points = [int(point) for point in ground_truth_points]
    intervals = [(int(low), int(high)) for low, high in (ground_truth_intervals or [])]
    rows = []
    for start in drift_summary["start"] if points else []:
        start = int(start)
        nearest = min(points, key=lambda point: abs(start - point))
        transition = next((interval for interval in intervals if interval[0] <= nearest <= interval[1]), None)
        rows.append(
            {
                "start": start,
                "nearest_point": nearest,
                "delay": start - nearest,
                "transition_start": transition[0] if transition else pd.NA,
                "transition_end": transition[1] if transition else pd.NA,
                "delay_from_transition_start": start - transition[0] if transition else pd.NA,
            }
        )
    table = pd.DataFrame(rows, columns=list(GROUND_TRUTH_COLUMNS))
    return table.astype({name: "Int64" for name in GROUND_TRUTH_COLUMNS})


def plot_drift_detection(
    drift_descriptions: Sequence[DriftDescription],
    error_rate: ArrayLike,
    rate_calculation_sample_size: int,
    take_max_for_end: bool = True,
    start_index: int | None = None,
    end_index: int | None = None,
    ground_truth_points: Sequence[int] | None = None,
    ground_truth_intervals: Sequence[tuple[int, int]] | None = None,
    shade_drifts: bool = False,
    title: str | None = "Drift Detection",
    style: str = "paper",
) -> "go.Figure":
    """Draw the error rate of a model with the detected drifts marked on it.

    Every drift is a dashed line from its start to its end on the curve of the error rate, as
    placed by `summarize_drifts`.

    Args:
        drift_descriptions: Descriptions from `ErrorRateDriftDescriptor.describe_all` or
            `run_drift_detection`. They are not changed.
        error_rate: Moving average of the errors, one value per position from
            `rate_calculation_sample_size` on.
        rate_calculation_sample_size: Number of errors behind every value of `error_rate`.
        take_max_for_end: Whether the end of a drift is moved to the highest error rate between its
            start and its estimated end.
        start_index: First position of the stream to draw; by default the first with an error rate.
        end_index: Position of the stream at which the drawing stops; by default the end.
        ground_truth_points: Known positions at which the concept changes; each is a dashed
            vertical line.
        ground_truth_intervals: `(start, end)` of the known transitions; each is a shaded band.
        shade_drifts: Whether the stretch from the start to the end of every detected drift is
            shaded.
        title: Title of the figure; None for no title.
        style: `"paper"` gives a white figure of a fixed size with black Arial text, ready to
            export; `"plain"` leaves size, colors and fonts to the Plotly template, for a figure
            that is embedded in an application.

    Returns:
        The Plotly figure. It is not shown.

    Raises:
        ConfigurationError: If `style` is not one of `PLOT_STYLES`.
        OptionalDependencyError: If `plotly` is not installed.
    """
    check_option(style, PLOT_STYLES, "style")
    try:
        import plotly.graph_objects as go
    except ImportError as err:
        raise OptionalDependencyError(package_name="plotly", feature_name="drift visualization", extra_name="vis") from err

    error_rate = np.asarray(error_rate, dtype=float)
    size = rate_calculation_sample_size
    first = size if start_index is None else max(size, start_index)
    stop = size + len(error_rate) if end_index is None else min(size + len(error_rate), end_index)
    shown = error_rate[first - size : stop - size]

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=list(range(first, first + len(shown))),
            y=shown,
            mode="lines",
            name="Error Rate",
            line={"color": "royalblue", "width": 2},
            hovertemplate="Index: %{x}<br>Error Rate: %{y:.3f}<extra></extra>",
        )
    )

    summary = summarize_drifts(drift_descriptions, error_rate, size, take_max_for_end)
    for number, drift in enumerate(summary.itertuples(index=False), start=1):
        if drift.end < first or drift.start > stop:
            continue
        if shade_drifts:
            fig.add_vrect(
                x0=max(drift.start, first),
                x1=min(drift.end, stop),
                fillcolor="rgba(255, 107, 53, 0.2)",
                layer="below",
                line_width=0,
            )
        fig.add_trace(
            go.Scatter(
                x=[max(drift.start, first), min(drift.end, stop)],
                y=[drift.start_error_rate, drift.end_error_rate],
                mode="lines+markers",
                name="Drift" if len(summary) == 1 else f"Drift {number}",
                line={"color": "#FF6B35", "width": 3, "dash": "dash"},
                marker={"size": 10, "color": "#FF6B35", "symbol": ["circle", "x"]},
                hovertemplate=(
                    f"<b>Drift {number}</b><br>"
                    f"Start Index: {drift.start}<br>"
                    f"Peak/End Index: {drift.end}<br>"
                    f"Duration: {drift.duration}<br>"
                    f"Error Rate at Start: {drift.start_error_rate:.3f}<br>"
                    f"Error Rate at Peak: {drift.end_error_rate:.3f}<br>"
                    "<extra></extra>"
                ),
            )
        )

    for number, point in enumerate(ground_truth_points or [], start=1):
        fig.add_vline(
            x=point,
            line_width=2.5,
            line_dash="dash",
            line_color="crimson",
            annotation_text=f"Ground Truth #{number} (t={point})",
            annotation_position="top left",
        )
    for low, high in ground_truth_intervals or []:
        if low < high:
            fig.add_vrect(
                x0=low,
                x1=high,
                fillcolor="rgba(220, 20, 60, 0.12)",
                layer="below",
                line_width=1,
                line_dash="dot",
                line_color="rgba(220, 20, 60, 0.45)",
                annotation_text="Transition Window",
                annotation_position="bottom right",
            )

    fig.update_layout(
        title=title,
        xaxis_title="Data Point Index",
        yaxis_title="Error Rate",
        hovermode="closest",
        height=600,
        showlegend=True,
        legend={"yanchor": "top", "y": 0.99, "xanchor": "left", "x": 0.01},
    )
    if style == "paper":
        axis = {
            "showgrid": True,
            "gridcolor": "lightgray",
            "title": {"font": {"size": 14, "color": "black", "family": "Arial, sans-serif"}},
            "tickfont": {"size": 12, "color": "black", "family": "Arial, sans-serif"},
        }
        fig.update_layout(
            width=1000,
            plot_bgcolor="white",
            paper_bgcolor="white",
            xaxis=axis,
            yaxis=axis,
            font={"size": 12, "color": "black", "family": "Arial, sans-serif"},
        )
    return fig
