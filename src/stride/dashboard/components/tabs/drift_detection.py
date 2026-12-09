import streamlit as st
import numpy as np
import plotly.graph_objects as go
from river import drift as river_drift
from sklearn.neural_network import MLPClassifier
from stride.drift import run_drift_detection, summarize_drifts


def build_online_estimator(model_class, model_params=None):
    """Build the estimator that learns one sample at a time.

    A scikit-learn pipeline has no `partial_fit`, so a model that standardizes its features
    (the default of `MLPModel`) is built without the scaling step.

    Args:
        model_class: Model wrapper class chosen in the sidebar.
        model_params: Parameters of the wrapper.

    Returns:
        Tuple of the estimator, or None when the model cannot learn incrementally, and a flag
        saying whether the scaling step was left out.
    """
    params = dict(model_params or {})
    wrapper = model_class(**params)
    estimator = wrapper.get_model()
    if hasattr(estimator, "partial_fit"):
        return estimator, False
    if getattr(wrapper, "scale_features", False):
        estimator = model_class(**{**params, "scale_features": False}).get_model()
        if hasattr(estimator, "partial_fit"):
            return estimator, True
    return None, False


def generate_error_stream(X_np, y_np, model):
    """
    Runs test-then-train once and returns the error stream and predictions.
    """
    classes = np.unique(y_np)

    error_stream = []
    predictions = []

    progress_bar = st.progress(0)

    # Initialize model
    model.partial_fit(X_np[0].reshape(1, -1), [y_np[0]], classes=classes)
    error_stream.append(1)  # Add the first sample as if it was an error

    for i in range(1, len(X_np)):
        x_i = X_np[i].reshape(1, -1)
        y_true = y_np[i]

        # Predict
        y_pred = model.predict(x_i)[0]
        predictions.append(y_pred)

        # Binary error
        error_stream.append(int(y_pred != y_true))

        # Learn
        model.partial_fit(x_i, [y_true])

        if i % 100 == 0:
            progress_bar.progress(i / len(X_np))

    progress_bar.progress(1.0)

    return error_stream, predictions


def render_drift_detection_tab(X, y, window_length, model_class=None, model_params=None, dataset=None):  # noqa: C901
    """Main entry point for DDM (Drift Detection Method) Analysis tab.

    Uses online learning with the selected model to track prediction errors
    and detect concept drift using binary drift detectors.

    Args:
        X: Feature data for the entire dataset.
        y: Target labels for the entire dataset.
        window_length: Number of samples per window.
        model_class: The model class to use for drift detection (must support partial_fit).
        model_params: Parameters to initialize the model with.
        dataset: Optional dataset object.
    """

    st.header("Performance-Based Drift Detection (DDM & ADWIN)")
    st.markdown("Binary Error Drift Detection using Online Learning")

    # Show which model is being used
    if model_class is not None:
        model_wrapper = model_class(**(model_params or {}))
        model_name = model_wrapper.display_name

        # Check if model supports partial_fit
        test_model, scaling_left_out = build_online_estimator(model_class, model_params)
        if test_model is None:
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
    else:
        st.info("Using **MLP Classifier (default)** for drift detection analysis.")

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

    with col2:
        st.markdown("**Descriptor Parameters**")
        # warning grace period has been turned off.
        warning_grace_period = 1
        # warning_grace_period = st.slider(
        #     "Warning Grace Period",
        #     min_value=1,
        #     max_value=10,
        #     value=3,
        #     step=1,
        #     help="Number of non-warning iterations allowed in warning chain",
        #     key="ddm_grace"
        # )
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
            key="prototype_fix_outliers",
        )

        burn_in_samples = st.slider(
            "Warm-up / Burn-in (Samples)",
            min_value=0,
            max_value=500,
            value=0,
            step=50,
            help="Number of initial samples to skip before evaluating drift. Helps avoid false alarms during online model initialization.",
            key="ddm_burn_in",
        )

    st.markdown("---")

    # Convert data to numpy once
    X_np = X.to_numpy() if hasattr(X, "to_numpy") else X
    y_np = y.to_numpy() if hasattr(y, "to_numpy") else y

    # Check if error stream needs to be generated
    need_error_stream = "ddm_error_stream" not in st.session_state

    # Button to generate error stream (only if not already done)
    if need_error_stream:
        if st.button("Generate Error Stream", type="primary", key="ddm_generate"):
            try:
                status_text = st.empty()
                status_text.text("Training model and generating error stream...")

                # Initialize model - use selected model or default to MLP
                if model_class is not None:
                    # A fresh estimator with the provided parameters, able to learn online
                    model, _ = build_online_estimator(model_class, model_params)
                else:
                    # Fallback to default MLP
                    model = MLPClassifier(hidden_layer_sizes=(10,), max_iter=1, random_state=42)

                # Verify model supports partial_fit
                if model is None:
                    st.error(
                        "Selected model does not support online learning (partial_fit). "
                        "Please select a different model or use the default MLP."
                    )
                    st.stop()

                # Generate error stream using helper function
                error_stream, predictions = generate_error_stream(X_np, y_np, model)

                # Calculate sliding window error rate
                error_array = np.array(error_stream)
                error_rate = [
                    np.mean(error_array[i : i + rate_calculation_sample_size])
                    for i in range(len(error_stream) - rate_calculation_sample_size + 1)
                ]

                # Store in session state
                st.session_state.ddm_error_stream = error_stream
                st.session_state.ddm_predictions = predictions
                st.session_state.ddm_error_rate = error_rate
                st.session_state.ddm_sample_size_at_rate_creation = rate_calculation_sample_size

                status_text.text("✅ Error stream generated!")
                st.success("Error stream generated! Now you can run drift detection with different detectors.")
                st.rerun()

            except Exception as e:
                st.error(f"Error generating error stream: {str(e)}")
                import traceback

                st.code(traceback.format_exc())
    else:
        st.info("✓ Error stream already generated. You can now run drift detection with different parameters.")

        if st.button("Regenerate Error Stream", key="ddm_regenerate"):
            # Clear the cached error stream
            del st.session_state.ddm_error_stream
            del st.session_state.ddm_predictions
            del st.session_state.ddm_error_rate
            del st.session_state.ddm_sample_size_at_rate_creation
            if "ddm_drift_descriptions" in st.session_state:
                del st.session_state.ddm_drift_descriptions
            if "ddm_processing_complete" in st.session_state:
                del st.session_state.ddm_processing_complete
            st.rerun()

    # Run drift detection button (only if error stream exists)
    if not need_error_stream:
        st.markdown("---")
        if st.button("Run Drift Detection", type="primary", key="ddm_run"):
            try:
                status_text = st.empty()
                status_text.text("Running drift detection...")

                # Get error stream from session state
                error_stream = st.session_state.ddm_error_stream

                # Run drift detection with current parameters using helper function
                confidence = confidence_level if detector_type == "FHDDM" else None
                adwin_params = None
                if detector_type == "ADWIN":
                    adwin_params = {
                        "delta": adwin_delta,
                        "clock": adwin_clock,
                        "min_window_length": adwin_min_window_length,
                        "grace_period": adwin_grace_period,
                    }

                drift_descriptions = run_drift_detection(
                    error_stream,
                    detector_type,
                    warning_grace_period,
                    rate_calculation_sample_size,
                    lookback_method=lookback_method,
                    lookforward_method=lookforward_method,
                    confidence_level=confidence,
                    adwin_params=adwin_params,
                    degradation_only=True,
                    burn_in=burn_in_samples,
                )

                # Store results in session state
                st.session_state.ddm_drift_descriptions = drift_descriptions
                st.session_state.ddm_processing_complete = True

                status_text.text("✅ Drift detection complete!")
                st.success(f"Detected {len(drift_descriptions)} drift(s) using {detector_type}!")

            except Exception as e:
                st.error(f"Error during drift detection: {str(e)}")
                import traceback

                st.code(traceback.format_exc())

    # Display results if processing is complete
    if "ddm_processing_complete" in st.session_state and st.session_state.ddm_processing_complete:
        st.markdown("---")

        error_rate = st.session_state.ddm_error_rate
        drift_descriptions = st.session_state.ddm_drift_descriptions
        error_stream = st.session_state.ddm_error_stream
        predictions = st.session_state.ddm_predictions

        # Create interactive plot with Plotly
        st.subheader("Error Rate Over Time")

        fig = go.Figure()

        # Add error rate line
        fig.add_trace(
            go.Scatter(
                x=list(
                    range(
                        st.session_state.ddm_sample_size_at_rate_creation,
                        st.session_state.ddm_sample_size_at_rate_creation + len(error_rate),
                    )
                ),
                y=error_rate,
                mode="lines",
                name="Error Rate",
                line=dict(color="royalblue", width=2),
                hovertemplate="Index: %{x}<br>Error Rate: %{y:.3f}<extra></extra>",
            )
        )

        # The drifts on the axis of the error rate; the descriptions in the session state stay as detected.
        drift_summary = summarize_drifts(
            drift_descriptions,
            error_rate,
            st.session_state.ddm_sample_size_at_rate_creation,
            take_max_for_end=take_max_for_end,
        )

        for idx, drift in enumerate(drift_summary.itertuples(index=False)):
            # Add drift region as shaded area (from start to end)
            fig.add_vrect(
                x0=drift.start,
                x1=drift.end,
                fillcolor="rgba(255, 107, 53, 0.2)",
                layer="below",
                line_width=0,
            )

            # Add drift line from start to end
            fig.add_trace(
                go.Scatter(
                    x=[drift.start, drift.end],
                    y=[drift.start_error_rate, drift.end_error_rate],
                    mode="lines+markers",
                    name=f"Drift {idx + 1}",
                    line=dict(color="#FF6B35", width=3, dash="dash"),
                    marker=dict(size=10, color="#FF6B35", symbol=["circle", "x"]),
                    hovertemplate=(
                        f"<b>Drift {idx + 1}</b><br>"
                        f"Start Index: {drift.start}<br>"
                        f"Peak/End Index: {drift.end}<br>"
                        f"Duration: {drift.duration}<br>"
                        f"Error Rate at Start: {drift.start_error_rate:.3f}<br>"
                        f"Error Rate at Peak: {drift.end_error_rate:.3f}<br>"
                        f"<extra></extra>"
                    ),
                )
            )

        # Add ground-truth change-point markers and transition windows if present
        gt_points = getattr(dataset, "ground_truth_drift_points", None) or st.session_state.get(
            "ground_truth_drift_points", []
        )
        gt_intervals = getattr(dataset, "drift_intervals", None) or st.session_state.get("drift_intervals", [])

        if gt_points:
            for gt_idx, gt_t0 in enumerate(gt_points):
                fig.add_vline(
                    x=gt_t0,
                    line_width=2.5,
                    line_dash="dash",
                    line_color="crimson",
                    annotation_text=f"Ground Truth #{gt_idx + 1} (t={gt_t0})",
                    annotation_position="top left",
                )

        if gt_intervals:
            for start_int, end_int in gt_intervals:
                if start_int < end_int:
                    fig.add_vrect(
                        x0=start_int,
                        x1=end_int,
                        fillcolor="rgba(220, 20, 60, 0.12)",
                        layer="below",
                        line_width=1,
                        line_dash="dot",
                        line_color="rgba(220, 20, 60, 0.45)",
                        annotation_text="Transition Window",
                        annotation_position="bottom right",
                    )

        # Update layout
        fig.update_layout(
            title=f"Drift Detection using {detector_type}",
            xaxis_title="Data Point Index",
            yaxis_title="Error Rate",
            hovermode="closest",
            height=600,
            showlegend=True,
            legend=dict(yanchor="top", y=0.99, xanchor="left", x=0.01),
        )

        # Display plot
        st.plotly_chart(fig, width="stretch")

        # Display statistics
        st.markdown("---")
        st.subheader("Detection Statistics")

        col1, col2, col3 = st.columns(3)

        with col1:
            st.metric("Total Data Points", len(error_stream))
            overall_accuracy = 1 - np.mean(error_stream)
            st.metric("Overall Accuracy", f"{overall_accuracy:.3f}")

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

        # Detailed drift information
        if not drift_summary.empty:
            st.markdown("---")
            st.subheader("Detailed Drift Information")

            for idx, drift in enumerate(drift_summary.itertuples(index=False)):
                actual_start = int(drift.start)
                actual_end = int(drift.end)

                with st.expander(f"Drift {idx + 1} - Detected at index {actual_start}"):
                    col1, col2, col3 = st.columns(3)

                    with col1:
                        st.metric("Duration", int(drift.duration))
                        st.metric("Start Index", actual_start)
                        st.metric("Peak/End Index", actual_end)

                    with col2:
                        st.metric("Error Rate at Start", f"{drift.start_error_rate:.3f}")
                        st.metric("Error Rate at Peak", f"{drift.end_error_rate:.3f}")

                    with col3:
                        # Calculate change from start to peak/end
                        st.metric("Total Error Rate Change", f"{drift.error_rate_increase:.3f}")
                        change_pct = (
                            drift.error_rate_increase / drift.start_error_rate * 100 if drift.start_error_rate > 0 else 0
                        )
                        st.metric("Change Percentage", f"{change_pct:.1f}%")

                    if gt_points:
                        closest_gt = min(gt_points, key=lambda p: abs(actual_start - p))
                        latency_mid = actual_start - closest_gt
                        matching_inv = next((inv for inv in gt_intervals if inv[0] <= closest_gt <= inv[1]), None)
                        inv_text = (
                            f" | From Transition Start (t={matching_inv[0]}): {actual_start - matching_inv[0]:+d} samples"
                            if matching_inv
                            else ""
                        )
                        st.info(
                            f"🎯 **Ground Truth Latency**: Nearest Inflection Point $t_0={closest_gt}$ | "
                            f"Delay relative to midpoint: **{latency_mid:+d} samples**{inv_text}"
                        )
        else:
            st.info("No drifts detected with current configuration. Try adjusting the parameters.")
