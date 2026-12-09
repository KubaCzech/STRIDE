"""Prototype Analysis tab: the concepts of the stream, found by the prototypes of its windows."""

import traceback
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
from matplotlib.figure import Figure

from stride.plotting import format_class_label
from stride.recurrence import (
    FullWindowStorage,
    RecurringConceptAnalyzer,
    class_counts,
    nearest_prototype_class,
    plot_class_shares,
    plot_cluster_timeline,
    plot_distance_matrix,
    plot_distance_to_all_windows,
    plot_prototype_comparison,
    plot_prototype_counts,
    plot_window_class_counts,
    plot_window_prototypes,
    prototype_counts,
    prototype_coverage,
    prototype_feature_statistics,
    summarize_windows,
)
from stride.results import Explanation

# The measures offered in the tab; the analyzer accepts more.
MEASURES = ["centroid_displacement", "prototype_reassignment_impact"]
MEASURE_HELP = (
    "Metric used to compare windows:\n"
    "- centroid_displacement: Recommended\n"
    "- prototype_reassignment_impact: Better, but slower"
)
NOT_PROCESSED = "⚠️ Please process data in the 'Data Processing' tab first."


def _show(fig: Figure) -> None:
    """Render a matplotlib figure and release it."""
    st.pyplot(fig)
    plt.close(fig)


def _n_concepts(labels: np.ndarray) -> int:
    labels = np.asarray(labels)
    return len(set(labels[labels != -1]))


def _explanation() -> Explanation | None:
    """The explanation of the processed stream, or None before the stream is processed."""
    if not st.session_state.get("prototype_processing_complete"):
        return None
    return st.session_state.get("prototype_explanation")


def _render_processing(X: pd.DataFrame, y: pd.Series, window_length: int) -> None:
    """Render the settings and the buttons that find the concepts or cluster the windows again."""
    st.header("Data Processing Configuration")
    col1, col2 = st.columns(2)

    with col1:
        st.subheader("Stream Configuration")
        st.info(f"Using dataset from dashboard: {len(X)} samples")
        num_windows = len(X) // window_length
        st.metric("Number of Windows", num_windows)
        st.metric("Samples per Window", window_length)
        if num_windows < 10:
            st.warning(
                "Warning: Number of windows is low. Consider increasing the number of windows. "
                "Low number of windows might result in bad results during clustering."
            )

    with col2:
        st.subheader("Distance Calculation")
        measure = st.selectbox("Distance Measure", options=MEASURES, index=0, help=MEASURE_HELP, key="prototype_measure")
        st.markdown("---")
        st.subheader("Clustering Configuration")
        median_filter_width = st.number_input(
            "Median Filter Width",
            min_value=1,
            max_value=15,
            value=3,
            step=2,
            help="Width of median filter for smoothing distance matrix before clustering (use odd numbers)",
            key="prototype_median_filter",
        )
        fix_outliers = st.checkbox(
            "Fix Outlier Labels",
            value=True,
            help="Smooth outlier detections by filling gaps between same labels",
            key="prototype_fix_outliers",
        )

    analyzer = RecurringConceptAnalyzer(
        window_size=window_length,
        measure=measure,
        fix_outliers=fix_outliers,
        median_filter_width=int(median_filter_width),
    )

    st.markdown("---")
    if st.button("Process Data", type="primary", key="prototype_process"):
        try:
            status_text = st.empty()
            status_text.text(f"Creating prototypes for {num_windows} windows and clustering them...")
            explanation = analyzer.explain(X, y)
            st.session_state.prototype_explanation = explanation
            st.session_state.prototype_processing_complete = True
            status_text.text("✅ Processing complete!")

            drift_windows = explanation.details["drift_windows"]
            st.success(f"""
            Processing Complete!
            - Stored {len(explanation.to_frame("windows"))} windows
            - Detected {len(drift_windows)} drifts at windows: {drift_windows}
            - Found {_n_concepts(explanation.details["labels"])} distinct concepts
            """)
        except Exception as e:
            st.error(f"Error during processing: {str(e)}")
            st.code(traceback.format_exc())

    if _explanation() is None:
        return
    st.info("✓ Data processed and ready for analysis. Navigate to other tabs to explore!")

    st.markdown("---")
    st.subheader("Recompute Distance Matrix and Clustering")
    st.write(
        "Use the parameters above to recompute the distance matrix and re-cluster",
        "windows without retraining the model on the same data.",
    )
    if st.button("Recompute", type="secondary", key="prototype_recompute"):
        try:
            status_text = st.empty()
            status_text.text("Recomputing distance matrix and re-clustering windows...")
            explanation = analyzer.recluster(st.session_state.prototype_explanation)
            st.session_state.prototype_explanation = explanation
            status_text.text("✅ Recomputation complete!")

            drift_windows = explanation.details["drift_windows"]
            st.success(f"""
            Recomputation Complete!
            - Used measure: {measure}
            - Detected {len(drift_windows)} drifts at windows: {drift_windows}
            - Found {_n_concepts(explanation.details["labels"])} distinct concepts
            """)
        except Exception as e:
            st.error(f"Error during recomputation: {str(e)}")
            st.code(traceback.format_exc())


def _render_global_view(explanation: Explanation) -> None:
    """Render the statistics of the whole stream and its concepts over time."""
    storage = explanation.details["storage"]
    labels = np.asarray(explanation.details["labels"])
    drift_windows = explanation.details["drift_windows"]
    windows = summarize_windows(storage)

    st.subheader("Global Statistics")
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Total Windows", len(windows))
    col2.metric("Detected Drifts", len(drift_windows))
    col3.metric("Distinct Concepts", _n_concepts(labels))
    col4.metric("Outlier Windows", int((labels == -1).sum()))

    if drift_windows:
        st.info(f"🔄 **Detected drift locations (windows):** {', '.join(map(str, drift_windows))}")
    else:
        st.success("✓ No drifts detected - stream appears stable")

    st.subheader("Stream Statistics")
    total_samples, total_prototypes = int(windows["n_samples"].sum()), int(windows["n_prototypes"].sum())
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Total Samples", f"{total_samples:,}")
    col2.metric("Total Prototypes", f"{total_prototypes:,}")
    col3.metric("Avg Prototypes/Window", f"{windows['n_prototypes'].mean():.1f}")
    col4.metric("Number of Classes", len(class_counts(storage).columns))

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Compression Ratio", f"{total_prototypes / total_samples * 100:.2f}%")
    col2.metric("Min Prototypes/Window", int(windows["n_prototypes"].min()))
    col3.metric("Max Prototypes/Window", int(windows["n_prototypes"].max()))
    col4.metric("Std Prototypes/Window", f"{windows['n_prototypes'].std(ddof=0):.2f}")

    st.markdown("---")
    st.subheader("Class Distribution Over Time")
    _show(plot_class_shares(storage, drift_windows))
    st.subheader("Prototype Counts Over Time")
    _show(plot_prototype_counts(storage, drift_windows))
    st.plotly_chart(plot_cluster_timeline(labels, drift_windows, title="Concept Timeline"), width="stretch")


def _window_statistics(storage: FullWindowStorage, selected_windows: list[int]) -> pd.DataFrame:
    """The table below the comparison: size, prototypes and class shares of the selected windows."""
    windows = summarize_windows(storage, selected_windows)
    prototypes = prototype_counts(storage, selected_windows)
    samples = class_counts(storage, selected_windows)
    table = pd.DataFrame(
        {
            "Window": windows["window"],
            "Samples": windows["n_samples"],
            "Total Prototypes": windows["n_prototypes"],
        }
    )
    for label in prototypes.columns:
        table[f"Class {format_class_label(label)} Prototypes"] = prototypes[label].to_numpy()
    for label in prototypes.columns:
        count = samples[label].to_numpy() if label in samples.columns else 0
        table[f"Class {format_class_label(label)} %"] = [f"{share:.1f}%" for share in count / windows["n_samples"] * 100]
    return table


def _render_window_comparison(explanation: Explanation) -> None:
    """Render the prototypes of several windows side by side."""
    storage = explanation.details["storage"]
    drift_windows = explanation.details["drift_windows"]
    all_windows = storage.get_all_iterations()

    st.write("Select multiple windows to compare their prototypes:")
    default_windows = [0, *drift_windows] if drift_windows else all_windows[: min(4, len(all_windows))]
    selected_windows = st.multiselect(
        "Select Windows to Compare",
        options=all_windows,
        default=[window for window in default_windows if window in all_windows],
        help="Choose 2-6 windows for comparison",
    )

    if len(selected_windows) < 2:
        st.info("Please select at least 2 windows to compare.")
        return
    if len(selected_windows) > 6:
        st.warning("Comparing more than 6 windows may result in cluttered visualization.")
        return

    st.subheader("Prototype Comparison")
    max_displayed_prototypes = st.slider(
        "Maximum number of displayed prototypes",
        min_value=1,
        max_value=30,
        value=10,
        key="max_displayed_prototypes",
    )
    _show(plot_prototype_comparison(storage, selected_windows, max_prototypes=max_displayed_prototypes))

    st.subheader("Window Statistics")
    st.dataframe(_window_statistics(storage, selected_windows), width="stretch")


def _render_class_prototypes(
    storage: FullWindowStorage,
    window: int,
    label: Any,
    n_prototypes: int,
    nearest: pd.Series,
    coverage: pd.DataFrame,
    statistics: pd.DataFrame,
) -> None:
    """Render the prototypes of one class of a window, the samples they stand for and their features."""
    with st.expander(f"📌 Class {label} - {n_prototypes} prototypes"):
        _show(plot_window_prototypes(storage, window, label))

        st.write("**Prototype Coverage:**")
        st.write(f"*{int((nearest == label).sum())} samples have their closest prototype from class {label}*")
        for number, rows in coverage[coverage["class"] == label].groupby("prototype"):
            covered = rows[rows["n_samples"] > 0]
            breakdown = ", ".join(f"Class {c}: {n}" for c, n in zip(covered["sample_class"], covered["n_samples"]))
            st.write(f"• **Prototype {number}**: Closest to {int(rows['n_samples'].sum())} samples ({breakdown})")

        class_statistics = statistics[statistics["class"] == label].drop(columns="class")
        if not class_statistics.empty:
            st.write("**Feature Statistics Across Prototypes:**")
            class_statistics.columns = ["Feature", "Mean", "Std", "Min", "Max"]
            st.dataframe(class_statistics.reset_index(drop=True), width="stretch")


def _render_local_analysis(explanation: Explanation) -> None:
    """Render one window: its concept, its classes, its prototypes and its distance to the other windows."""
    storage = explanation.details["storage"]
    labels = np.asarray(explanation.details["labels"])
    drift_windows = explanation.details["drift_windows"]
    all_windows = storage.get_all_iterations()

    window = st.selectbox("Select Window for Detailed Analysis", options=all_windows, index=len(all_windows) // 2)
    summary = summarize_windows(storage, [window]).iloc[0]

    if labels[window] == -1:
        concept_info = "⚠️ This window is classified as an **outlier**"
    else:
        concept_info = f"✓ This window belongs to **Cluster {labels[window]}**"
    st.info(concept_info + (" 🔄 **DRIFT DETECTED AT THIS WINDOW**" if window in drift_windows else ""))

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Window ID", window)
    col2.metric("Total Samples", int(summary["n_samples"]))
    col3.metric("Total Prototypes", int(summary["n_prototypes"]))
    col4.metric("Number of Classes", int(summary["n_classes_with_prototypes"]))

    col1, col2, col3, _ = st.columns(4)
    col1.metric("Window Compression", f"{summary['compression'] * 100:.2f}%")
    col2.metric("Class Entropy", f"{summary['class_entropy']:.3f}")
    imbalance = summary["class_imbalance"]
    col3.metric("Class Imbalance Ratio", "N/A" if pd.isna(imbalance) else f"{imbalance:.2f}")

    st.markdown("---")
    st.subheader("Class Distribution in Window")
    col1, col2 = st.columns(2)
    with col1:
        _show(plot_window_class_counts(storage, window))
    with col2:
        st.write("**Class Statistics:**")
        counts = class_counts(storage, [window]).loc[window]
        for label, count in counts[counts > 0].items():
            st.write(f"• Class {label}: {count} samples ({count / summary['n_samples'] * 100:.1f}%)")

    st.subheader("Prototype Analysis")
    nearest = nearest_prototype_class(storage, window)
    coverage = prototype_coverage(storage, window)
    statistics = prototype_feature_statistics(storage, window)
    for label, n_prototypes in prototype_counts(storage, [window]).loc[window].items():
        _render_class_prototypes(storage, window, label, int(n_prototypes), nearest, coverage, statistics)

    st.subheader("Distance to All Windows")
    measure = st.selectbox("Distance Measure", options=MEASURES, index=0, help=MEASURE_HELP, key="prototype_measure_local")
    k_median = st.slider("Median Filter Width", 1, 11, 1, 2, key="local_median_filter")
    _show(plot_distance_to_all_windows(storage, window, drift_windows, measure=measure, k_median=k_median))


def _render_distance_matrix(explanation: Explanation) -> None:
    """Render the distances between all pairs of windows."""
    matrix = explanation.to_frame("distances")
    st.write(f"Matrix shape: {matrix.shape}")
    show_drift_markers = st.checkbox("Show Drift Markers", value=True)
    _show(plot_distance_matrix(matrix, explanation.details["drift_windows"] if show_drift_markers else None))

    st.subheader("Matrix Statistics")
    col1, col2, col3 = st.columns(3)
    col1.metric("Mean Distance", f"{matrix.values.mean():.4f}")
    col2.metric("Std Distance", f"{matrix.values.std():.4f}")
    col3.metric("Max Distance", f"{matrix.values.max():.4f}")


def render_prototype_analysis_tab(X: pd.DataFrame, y: pd.Series, window_length: int) -> None:
    """Main entry point for Prototype Analysis tab in the dashboard.

    Args:
        X: Features of the whole stream.
        y: Labels of the whole stream.
        window_length: Number of samples per window.
    """
    processing, global_view, comparison, local, distances = st.tabs(
        ["Data Processing", "Global View", "Window Comparison", "Local Analysis", "Distance Matrix"]
    )
    with processing:
        _render_processing(X, y, window_length)

    explanation = _explanation()
    views = (
        (global_view, "Global Stream Analysis", _render_global_view),
        (comparison, "Window Comparison", _render_window_comparison),
        (local, "Local Window Analysis", _render_local_analysis),
        (distances, "Distance Matrix Visualization", _render_distance_matrix),
    )
    for container, header, render in views:
        with container:
            st.header(header)
            if explanation is None:
                st.warning(NOT_PROCESSED)
            else:
                render(explanation)
