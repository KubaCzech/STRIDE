"""Decision Boundary tab: the boundaries of the classifiers of the two windows."""

import hashlib
import traceback
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

from stride.boundary import DecisionBoundaryExplainer
from stride.models import BaseModel
from stride.results import Explanation


def data_fingerprint(*windows: Any) -> str:
    """Return a digest of the given windows, to tell whether the analysed data have changed."""
    digest = hashlib.sha256()
    for window in windows:
        values = np.asarray(window)
        digest.update(str(values.shape).encode())
        digest.update(pd.util.hash_pandas_object(pd.DataFrame(values), index=False).to_numpy().tobytes())
    return digest.hexdigest()


def _new_model(model_class: type[BaseModel] | None, model_params: dict[str, Any] | None) -> BaseModel | None:
    """Build the classifier the tab was configured with; None lets the library use its default."""
    if model_class is None:
        return None
    return model_class(**(model_params or {}))


def _named_windows(
    X_before: Any, y_before: Any, X_after: Any, y_after: Any, feature_names: list[str] | None
) -> tuple[Any, Any, Any, Any]:
    """Give the windows the feature names shown in the rules when they are plain arrays."""
    if feature_names is None or hasattr(X_before, "columns"):
        return X_before, y_before, X_after, y_after
    names = list(feature_names)
    return (
        pd.DataFrame(np.asarray(X_before), columns=names),
        y_before,
        pd.DataFrame(np.asarray(X_after), columns=names),
        y_after,
    )


def _render_ssnp_config(X_before: pd.DataFrame) -> tuple[int, int]:
    is_2d = X_before.shape[1] == 2 if hasattr(X_before, "shape") and len(X_before.shape) > 1 else False
    with st.expander("SSNP Configuration", expanded=False):
        col1, col2 = st.columns(2)
        with col1:
            ssnp_epochs = st.number_input(
                "SSNP Epochs",
                min_value=1,
                max_value=200,
                value=10,
                step=5,
                help="Number of epochs for training the SSNP projector.",
                disabled=is_2d,
            )
            if is_2d:
                st.caption("Data is 2D. SSNP bypassed.")
        with col2:
            grid_size = st.number_input(
                "Grid Resolution",
                min_value=50,
                max_value=500,
                value=200,
                step=50,
                help="Resolution of the grid for visualizing probabilities.",
            )
    return ssnp_epochs, grid_size


def _run_analysis_if_needed(
    X_before: pd.DataFrame,
    y_before: pd.Series,
    X_after: pd.DataFrame,
    y_after: pd.Series,
    model_class: type[BaseModel] | None,
    model_params: dict[str, Any] | None,
    ssnp_epochs: int,
    grid_size: int,
    feature_names: list[str] | None = None,
) -> None:
    # Initialize session state for results if not exists
    if "decision_boundary_results" not in st.session_state:
        st.session_state.decision_boundary_results = None

    # Define current run parameters to detect changes
    current_run_params = {
        "ssnp_epochs": ssnp_epochs,
        "grid_size": grid_size,
        "model_class": getattr(model_class, "__name__", str(model_class)),
        "model_params": str(model_params),
        # The windows themselves: their shape alone stays the same when another window is selected.
        "data": data_fingerprint(X_before, y_before, X_after, y_after),
        "feature_names": list(feature_names) if feature_names is not None else None,
    }

    # Determine if analysis needs to be run
    should_run = False
    if (
        st.session_state.decision_boundary_results is None
        or "decision_boundary_last_params" not in st.session_state
        or st.session_state.decision_boundary_last_params != current_run_params
    ):
        should_run = True

    if should_run:
        with st.spinner("Running Analysis (Auto-refresh)..."):
            try:
                explainer = DecisionBoundaryExplainer(
                    model=_new_model(model_class, model_params), ssnp_epochs=ssnp_epochs, grid_size=grid_size
                )
                results = explainer.explain(*_named_windows(X_before, y_before, X_after, y_after, feature_names))
                # Store results and params in session state
                st.session_state.decision_boundary_results = results
                st.session_state.decision_boundary_last_params = current_run_params

            except Exception as e:
                st.error(f"An error occurred during analysis: {e}")
                # Optional: print stack trace for debugging
                st.text(traceback.format_exc())
                st.session_state.decision_boundary_results = None


def _rules_dataframe(explanation: Explanation) -> pd.DataFrame:
    """Format the rules of an explanation for display: shares as percentages, readable headers."""
    rules = explanation.to_frame("rules")
    table = pd.DataFrame(
        {
            "Rule Label": rules["rule"],
            "Rule": rules["region"],
            "Drift Conf.": rules["confidence"].map("{:.1%}".format),
            "Samples": rules["samples"].astype(int),
            "Coverage": rules["coverage"].map("{:.1%}".format),
            "Visual Area": rules["area"].map("{:.1%}".format),
            "Leaf_ID": rules["leaf"].astype(int),
        }
    )
    table.index = table.index + 1
    return table


def _display_results() -> None:
    if st.session_state.decision_boundary_results is not None:
        try:
            st.markdown("### Decision Boundaries (Pre vs Post)")

            explanation = st.session_state.decision_boundary_results

            fig = explanation.plot("boundaries")
            st.pyplot(fig)
            plt.close(fig)

            disagreement_rate = explanation.details["disagreement_rate"]
            if disagreement_rate > 0:
                st.markdown("### Categorical Drift Map (Disagreement)")
                st.info(f"Drift Rate (Disagreement): {disagreement_rate:.1%}")

                col_map, col_table = st.columns([1, 1])

                with col_map:
                    fig_map = explanation.plot("drift_map")
                    st.pyplot(fig_map)
                    plt.close(fig_map)

                with col_table:
                    st.markdown("#### Disagreement Rules")
                    if explanation.tables["rules"].empty:
                        st.dataframe(pd.DataFrame(columns=["No Drift Regions Found"]), width="stretch")
                    else:
                        st.dataframe(_rules_dataframe(explanation), width="stretch")
            else:
                st.success("No significant disagreement (drift) detected between pre-drift and post-drift models.")

        except Exception as e:
            st.error(f"Error displaying visualization: {e}")
            if st.button("Clear Results"):
                st.session_state.decision_boundary_results = None
                st.rerun()


def _render_decision_boundary_tab_content(
    X_before: pd.DataFrame,
    y_before: pd.Series,
    X_after: pd.DataFrame,
    y_after: pd.Series,
    model_class: type[BaseModel] | None,
    model_params: dict[str, Any] | None,
    feature_names: list[str] | None = None,
) -> None:
    ssnp_epochs, grid_size = _render_ssnp_config(X_before)
    _run_analysis_if_needed(
        X_before, y_before, X_after, y_after, model_class, model_params, ssnp_epochs, grid_size, feature_names
    )
    _display_results()


def render_decision_boundary_tab(
    X_before: pd.DataFrame,
    y_before: pd.Series,
    X_after: pd.DataFrame,
    y_after: pd.Series,
    model_class: type[BaseModel] | None = None,
    model_params: dict[str, Any] | None = None,
    feature_names: list[str] | None = None,
) -> None:
    """Renders the Decision Boundary Analysis tab.

    Args:
        X_before: Feature matrix for 'before' window.
        y_before: Target variable for 'before' window.
        X_after: Feature matrix for 'after' window.
        y_after: Target variable for 'after' window.
        model_class: Classifier class.
        model_params: Parameters for the classifier.
        feature_names: List of feature names.
    """
    st.header("Decision Boundary Analysis")
    st.markdown("""
    This tab visualizes the decision boundary of a classifier trained on the pre-drift and post-drift data.
    It uses **SSNP (Semi-Supervised Neural Projection)** to project the high-dimensional data into 2D while
    preserving the separation between classes.
    """)

    ssnp_epochs, grid_size = _render_ssnp_config(X_before)
    _run_analysis_if_needed(
        X_before, y_before, X_after, y_after, model_class, model_params, ssnp_epochs, grid_size, feature_names
    )
    _display_results()
