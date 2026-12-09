"""Drift Detection tab: detectors on the errors of an online model."""

import traceback
from typing import Any

import numpy as np
import pandas as pd
import streamlit as st

from stride.datasets import BaseDataset
from stride.drift import (
    compare_with_ground_truth,
    generate_error_stream,
    plot_drift_detection,
    rolling_error_rate,
    run_drift_detection,
    summarize_drifts,
)
from stride.models import MODELS, BaseModel, build_online_estimator

_STATE_KEYS = (
    "ddm_error_stream",
    "ddm_predictions",
    "ddm_error_rate",
    "ddm_sample_size_at_rate_creation",
    "ddm_drift_descriptions",
    "ddm_processing_complete",
)


def _render_model_note(model_class: type[BaseModel], model_params: dict[str, Any] | None) -> None:
    """Say which model learns the stream, and stop when it cannot learn one sample at a time."""
    model_name = model_class(**(model_params or {})).display_name
    estimator, scaling_left_out = build_online_estimator(model_class, model_params)
    if estimator is None:
        st.warning(
            f"⚠️ **{model_name}** does not support online learning (partial_fit). "
            "This tab requires models that can learn incrementally. "
            "Please select MLP Classifier for drift detection analysis."
        )
        st.stop()
    elif scaling_left_out:
        st.info(
            f"Using **{model_name}** for drift detection analysis. "
            "Features are not standardized here, because the model learns one sample at a time."
        )
    else:
        st.info(f"Using **{model_name}** for drift detection analysis.")


def _render_settings() -> dict:
    """Render the settings of the detector and of the drift description and return them."""
    confidence_level = None
    adwin_params = None
    col1, col2 = st.columns(2)

    with col1:
        st.markdown("**Detector Configuration**")
        detector_type = st.selectbox(
            "Detector Type",
            ["DDM", "ADWIN", "EDDM", "FHDDM", "HDDM_A", "HDDM_W"],
            help="Type of drift detector to use",
            key="ddm_detector_type",
        )

        # Detector-specific parameters
        if detector_type == "FHDDM":
            confidence_level = st.select_slider(
                "Confidence Level",
                options=[0.0001, 0.001, 0.01, 0.05, 0.1],
                value=0.001,
                help="Confidence level for FHDDM detector",
                key="ddm_confidence",
            )
        elif detector_type == "ADWIN":
            adwin_delta = st.select_slider(
                "Confidence Level (delta)",
                options=[0.0001, 0.001, 0.002, 0.01, 0.05],
                value=0.002,
                help="Confidence level (delta) for ADWIN detector",
                key="adwin_delta",
            )
            adwin_clock = st.number_input(
                "Clock Rate",
                min_value=1,
                max_value=100,
                value=32,
                help="Evaluates change every N samples",
                key="adwin_clock",
            )
            adwin_min_window_length = st.slider(
                "Min Window Length",
                min_value=1,
                max_value=100,
                value=5,
                help="Minimum subwindow length",
                key="adwin_min_window",
            )
            adwin_grace_period = st.slider(
                "Grace Period",
                min_value=1,
                max_value=100,
                value=10,
                help="Minimum warm-up samples before testing",
                key="adwin_grace",
            )
            adwin_params = {
                "delta": adwin_delta,
                "clock": adwin_clock,
                "min_window_length": adwin_min_window_length,
                "grace_period": adwin_grace_period,
            }

    with col2:
        st.markdown("**Descriptor Parameters**")
        rate_calculation_sample_size = st.slider(
            "Rate Calculation Sample Size",
            min_value=50,
            max_value=500,
            value=100,
            step=50,
            help="Window size for calculating error rates",
            key="ddm_rate_size",
        )

        lookback_method = st.selectbox(
            "Drift Start Detection Method",
            ["cusum", "threshold", "gradient", "none"],
            help="Method for detecting actual drift start point:\n"
            "- CUSUM: Cumulative sum change detection\n"
            "- Threshold: Sustained error rate increase\n"
            "- Gradient: Error rate slope analysis\n"
            "- None: Use warning point as start",
            key="ddm_lookback_method",
        )

        lookforward_method = st.selectbox(
            "Drift End Detection Method",
            ["peak", "recovery", "none"],
            help="Method for detecting actual drift end point:\n"
            "- Peak: Find maximum error rate after detection\n"
            "- Recovery: Detect when error rate starts decreasing\n"
            "- None: Use detection point as end",
            key="ddm_lookforward_method",
        )

        take_max_for_end = st.checkbox(
            "Get max value sample as peak",
            value=True,
            help="Take the sample with the maximum error rate as our peak, instead of the last sample",
            key="ddm_take_max_for_end",
        )

        burn_in_samples = st.slider(
            "Warm-up / Burn-in (Samples)",
            min_value=0,
            max_value=500,
            value=0,
            step=50,
            help=(
                "Number of initial samples to skip before evaluating drift. "
                "Helps avoid false alarms during online model initialization."
            ),
            key="ddm_burn_in",
        )

    return {
        "detector_type": detector_type,
        "confidence_level": confidence_level,
        "adwin_params": adwin_params,
        "rate_calculation_sample_size": rate_calculation_sample_size,
        "lookback_method": lookback_method,
        "lookforward_method": lookforward_method,
        "take_max_for_end": take_max_for_end,
        "burn_in": burn_in_samples,
    }


def _clear_results() -> None:
    for key in _STATE_KEYS:
        st.session_state.pop(key, None)


def _render_error_stream_controls(
    X: pd.DataFrame, y: pd.Series, model_class: type[BaseModel], model_params: dict[str, Any] | None, sample_size: int
) -> None:
    """Render the button that runs the model over the stream once, or the one that discards its errors."""
    if "ddm_error_stream" in st.session_state:
        st.info("✓ Error stream already generated. You can now run drift detection with different parameters.")
        if st.button("Regenerate Error Stream", key="ddm_regenerate"):
            _clear_results()
            st.rerun()
        return

    if not st.button("Generate Error Stream", type="primary", key="ddm_generate"):
        return
    try:
        status_text = st.empty()
        status_text.text("Training model and generating error stream...")
        model, _ = build_online_estimator(model_class, model_params)
        progress_bar = st.progress(0)
        error_stream, predictions = generate_error_stream(X, y, model, progress=progress_bar.progress)

        st.session_state.ddm_error_stream = error_stream
        st.session_state.ddm_predictions = predictions
        st.session_state.ddm_error_rate = rolling_error_rate(error_stream, sample_size)
        st.session_state.ddm_sample_size_at_rate_creation = sample_size

        status_text.text("✅ Error stream generated!")
        st.success("Error stream generated! Now you can run drift detection with different detectors.")
        st.rerun()
    except Exception as e:
        st.error(f"Error generating error stream: {str(e)}")
        st.code(traceback.format_exc())


def _render_detection_button(settings: dict) -> None:
    """Render the button that runs the detector on the stored errors."""
    st.markdown("---")
    if not st.button("Run Drift Detection", type="primary", key="ddm_run"):
        return
    try:
        status_text = st.empty()
        status_text.text("Running drift detection...")
        drift_descriptions = run_drift_detection(
            st.session_state.ddm_error_stream,
            settings["detector_type"],
            # The warning grace period is not offered as a setting.
            1,
            settings["rate_calculation_sample_size"],
            lookback_method=settings["lookback_method"],
            lookforward_method=settings["lookforward_method"],
            confidence_level=settings["confidence_level"],
            adwin_params=settings["adwin_params"],
            degradation_only=True,
            burn_in=settings["burn_in"],
        )
        st.session_state.ddm_drift_descriptions = drift_descriptions
        st.session_state.ddm_processing_complete = True

        status_text.text("✅ Drift detection complete!")
        st.success(f"Detected {len(drift_descriptions)} drift(s) using {settings['detector_type']}!")
    except Exception as e:
        st.error(f"Error during drift detection: {str(e)}")
        st.code(traceback.format_exc())


def _render_statistics(error_stream: np.ndarray, drift_summary: pd.DataFrame) -> None:
    st.markdown("---")
    st.subheader("Detection Statistics")
    col1, col2, col3 = st.columns(3)
    with col1:
        st.metric("Total Data Points", len(error_stream))
        st.metric("Overall Accuracy", f"{1 - np.mean(error_stream):.3f}")
    with col2:
        st.metric("Drifts Detected", len(drift_summary))
        if not drift_summary.empty:
            st.metric("Average Drift Duration", f"{drift_summary['duration'].mean():.1f}")
        else:
            st.metric("Average Drift Duration", "N/A")
    with col3:
        if not drift_summary.empty:
            st.metric("Avg Error Rate Change", f"{drift_summary['error_rate_increase'].mean():.3f}")
            st.metric("Min/Max Duration", f"{drift_summary['duration'].min()} / {drift_summary['duration'].max()}")
        else:
            st.metric("Avg Error Rate Change", "N/A")
            st.metric("Min/Max Duration", "N/A")


def _render_drift_details(drift_summary: pd.DataFrame, ground_truth: pd.DataFrame) -> None:
    """Render one expander per drift, with its distance from the known change points when there are any."""
    if drift_summary.empty:
        st.info("No drifts detected with current configuration. Try adjusting the parameters.")
        return

    st.markdown("---")
    st.subheader("Detailed Drift Information")
    for idx, drift in enumerate(drift_summary.itertuples(index=False)):
        with st.expander(f"Drift {idx + 1} - Detected at index {int(drift.start)}"):
            col1, col2, col3 = st.columns(3)
            with col1:
                st.metric("Duration", int(drift.duration))
                st.metric("Start Index", int(drift.start))
                st.metric("Peak/End Index", int(drift.end))
            with col2:
                st.metric("Error Rate at Start", f"{drift.start_error_rate:.3f}")
                st.metric("Error Rate at Peak", f"{drift.end_error_rate:.3f}")
            with col3:
                st.metric("Total Error Rate Change", f"{drift.error_rate_increase:.3f}")
                change_pct = drift.error_rate_increase / drift.start_error_rate * 100 if drift.start_error_rate > 0 else 0
                st.metric("Change Percentage", f"{change_pct:.1f}%")

            if not ground_truth.empty:
                match = ground_truth.iloc[idx]
                transition_text = (
                    f" | From Transition Start (t={match['transition_start']}): "
                    f"{int(match['delay_from_transition_start']):+d} samples"
                    if match.notna()["transition_start"]
                    else ""
                )
                st.info(
                    f"🎯 **Ground Truth Latency**: Nearest Inflection Point $t_0={match['nearest_point']}$ | "
                    f"Delay relative to midpoint: **{int(match['delay']):+d} samples**{transition_text}"
                )


def _render_results(settings: dict, dataset: BaseDataset | None) -> None:
    st.markdown("---")
    error_rate = st.session_state.ddm_error_rate
    drift_descriptions = st.session_state.ddm_drift_descriptions
    sample_size = st.session_state.ddm_sample_size_at_rate_creation
    # Change points of a stitched stream: of the dataset object, or as stored by the stitcher.
    gt_points = getattr(dataset, "ground_truth_drift_points", None) or st.session_state.get("ground_truth_drift_points", [])
    gt_intervals = getattr(dataset, "drift_intervals", None) or st.session_state.get("drift_intervals", [])

    st.subheader("Error Rate Over Time")
    fig = plot_drift_detection(
        drift_descriptions,
        error_rate,
        sample_size,
        take_max_for_end=settings["take_max_for_end"],
        ground_truth_points=gt_points,
        ground_truth_intervals=gt_intervals,
        shade_drifts=True,
        title=f"Drift Detection using {settings['detector_type']}",
        style="plain",
    )
    st.plotly_chart(fig, width="stretch")

    # The drifts on the axis of the error rate; the descriptions in the session state stay as detected.
    drift_summary = summarize_drifts(
        drift_descriptions, error_rate, sample_size, take_max_for_end=settings["take_max_for_end"]
    )
    _render_statistics(st.session_state.ddm_error_stream, drift_summary)
    _render_drift_details(drift_summary, compare_with_ground_truth(drift_summary, gt_points, gt_intervals))


def render_drift_detection_tab(
    X: pd.DataFrame,
    y: pd.Series,
    window_length: int,
    model_class: type[BaseModel] | None = None,
    model_params: dict[str, Any] | None = None,
    dataset: BaseDataset | None = None,
) -> None:
    """Main entry point for DDM (Drift Detection Method) Analysis tab.

    Uses online learning with the selected model to track prediction errors
    and detect concept drift using binary drift detectors.

    Args:
        X: Feature data for the entire dataset.
        y: Target labels for the entire dataset.
        window_length: Number of samples per window.
        model_class: The model class to use for drift detection (must support partial_fit); by
            default the MLP.
        model_params: Parameters to initialize the model with.
        dataset: Optional dataset object.
    """
    st.header("Performance-Based Drift Detection (DDM & ADWIN)")
    st.markdown("Binary Error Drift Detection using Online Learning")

    if model_class is None:
        model_class, model_params = MODELS["mlp"], None
    _render_model_note(model_class, model_params)
    settings = _render_settings()
    st.markdown("---")

    _render_error_stream_controls(X, y, model_class, model_params, settings["rate_calculation_sample_size"])
    if "ddm_error_stream" in st.session_state:
        _render_detection_button(settings)
    if st.session_state.get("ddm_processing_complete"):
        _render_results(settings, dataset)
