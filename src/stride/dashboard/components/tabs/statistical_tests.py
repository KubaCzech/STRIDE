"""Statistical Tests tab: tests of the feature distributions of the two windows."""

import traceback
from typing import Any

import pandas as pd
import streamlit as st

from stride.exceptions import DriftDetectionError
from stride.plotting import format_class_label
from stride.results import DetectionResult
from stride.stats import StatisticalTestsDetector

DRIFT_STYLE = "background-color: rgba(231, 76, 60, 0.25)"

# Tests offered in the dashboard. Kullback-Leibler divergence is left out: it is not symmetric and
# tells the same story as the Jensen-Shannon divergence.
TESTS: dict[str, dict[str, Any]] = {
    "kolmogorov_smirnov": {
        "name": "Kolmogorov–Smirnov",
        "short": "KS p-value",
        "column": "p_value",
        "hypothesis": True,
        "description": "Largest vertical distance between the empirical CDFs; sensitive to any change of the distribution.",
    },
    "anderson_darling": {
        "name": "Anderson–Darling",
        "short": "AD p-value",
        "column": "p_value",
        "hypothesis": True,
        "description": "Weighted CDF distance, more sensitive to the tails than KS. SciPy clips its p-value to [0.001, 0.25].",
    },
    "wasserstein": {
        "name": "Wasserstein distance",
        "short": "Wasserstein",
        "column": "value",
        "hypothesis": False,
        "threshold_attr": "wasserstein_thr",
        "description": "Earth mover's distance between the distributions of min-max scaled features.",
    },
    "jensen_shannon": {
        "name": "Jensen–Shannon divergence",
        "short": "JS divergence",
        "column": "value",
        "hypothesis": False,
        "threshold_attr": "js_thr",
        "description": (
            "Symmetric divergence between histograms of the feature (0 = identical), corrected for the sample size."
        ),
    },
}


def _display_intro() -> None:
    st.header("Statistical Tests")
    st.markdown(
        """
    This tab shows **which features** changed between the **Before** and **After** windows;
    whether and when drift occurs is the job of the drift detectors (see the
    *Drift Detection* tab).

    Two-sample tests and distribution distances compare the distribution of every feature
    between the two windows, separately within each class ($P(X_j \\mid Y = y)$).
    Hypothesis tests (Kolmogorov–Smirnov, Anderson–Darling) flag a feature when
    $p < \\alpha$; distances (Wasserstein, Jensen–Shannon) flag it when they exceed a threshold.
    """
    )


def _render_config() -> dict:
    """Renders the test settings and returns them as keyword arguments."""
    with st.expander("Test Configuration", expanded=False):
        tests = st.multiselect(
            "Tests",
            options=list(TESTS),
            default=list(TESTS),
            format_func=lambda t: TESTS[t]["name"],
            help="Tests and distances to compute.",
        )
        col1, col2, col3 = st.columns(3)
        with col1:
            alpha = st.select_slider(
                "Significance level (α)",
                options=[0.001, 0.01, 0.05, 0.1],
                value=0.05,
                help="A hypothesis test flags a feature when its p-value is below α.",
            )
        with col2:
            wasserstein_thr = st.number_input(
                "Wasserstein threshold", min_value=0.0, max_value=1.0, value=0.1, step=0.01, format="%.2f"
            )
        with col3:
            js_thr = st.number_input(
                "Jensen–Shannon threshold", min_value=0.0, max_value=1.0, value=0.05, step=0.01, format="%.2f"
            )
    return {
        "tests": tests,
        "alpha": float(alpha),
        "wasserstein_thr": float(wasserstein_thr),
        "js_thr": float(js_thr),
    }


@st.cache_data(show_spinner=False)
def _run_tests(
    X_before: pd.DataFrame, y_before: pd.Series, X_after: pd.DataFrame, y_after: pd.Series, settings: dict
) -> tuple[DetectionResult, dict]:
    """Run the selected tests once per pair of windows and settings.

    Returns the result and the parameters of the detector, from which the criteria are shown.
    """
    detector = StatisticalTestsDetector(**settings)
    return detector.detect(X_before, y_before, X_after, y_after), detector.get_params()


def _tests_summary_dataframe(result: DetectionResult, params: dict) -> pd.DataFrame:
    """One row per test: criterion and flagged feature–class pairs."""
    rows = []
    for measure in result.details["measures"].itertuples(index=False):
        info = TESTS[measure.measure]
        criterion = f"p < {params['alpha']:g}" if info["hypothesis"] else f"> {params[info['threshold_attr']]:g}"
        rows.append(
            {
                "Test": info["name"],
                "Criterion": criterion,
                "Flagged Pairs": f"{measure.n_flagged}/{measure.n_evaluated}",
                "Share": measure.flagged_share if measure.n_evaluated else 0.0,
            }
        )
    return pd.DataFrame(rows)


def _feature_results(result: DetectionResult) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Values and drift flags per (feature, class) pair and test."""
    evidence = result.evidence.assign(
        Feature=result.evidence["feature"].astype(str), Class=result.evidence["class"].map(format_class_label)
    )
    index = pd.MultiIndex.from_frame(evidence[["Feature", "Class"]].drop_duplicates())
    values, flags = pd.DataFrame(index=index), pd.DataFrame(index=index)
    computed = set(evidence["measure"])
    for test in (t for t in TESTS if t in computed):
        info = TESTS[test]
        rows = evidence[evidence["measure"] == test].set_index(["Feature", "Class"])
        values[info["short"]] = rows[info["column"]]
        flags[info["short"]] = rows["flagged"]
        if test == "kolmogorov_smirnov":
            values["KS statistic"] = rows["value"]
            flags["KS statistic"] = False
    return values.astype(float), flags.astype(bool)


def _format_p(v: float) -> str:
    if pd.isna(v):
        return "–"
    return "< 0.001" if v < 0.001 else f"{v:.3f}"


def _display_tests_table(result: DetectionResult, params: dict) -> None:
    st.subheader("Results by Test")
    st.dataframe(
        _tests_summary_dataframe(result, params),
        column_config={
            "Test": st.column_config.TextColumn("Test"),
            "Criterion": st.column_config.TextColumn("Criterion", help="Condition under which a pair is flagged"),
            "Flagged Pairs": st.column_config.TextColumn("Flagged Pairs", help="Flagged / evaluated feature–class pairs"),
            "Share": st.column_config.ProgressColumn(
                "Share",
                help="Share of the evaluated feature–class pairs flagged by the test.",
                min_value=0.0,
                max_value=1.0,
                format="percent",
            ),
        },
        width="stretch",
        hide_index=True,
    )
    st.caption(
        "Every feature–class pair is tested separately, so even without any change a hypothesis test flags about "
        "a share α of the pairs by chance."
    )


def _display_feature_table(result: DetectionResult) -> None:
    st.subheader("Results by Feature and Class")
    values, flags = _feature_results(result)

    only_flagged = st.checkbox("Show only flagged features", value=False)
    if only_flagged:
        keep = flags.any(axis=1)
        values, flags = values[keep], flags[keep]
        if values.empty:
            st.info("No feature–class pair is flagged by any test.")
            return

    p_columns = [c for c in values.columns if c.endswith("p-value")]
    other_columns = [c for c in values.columns if c not in p_columns]
    styled = (
        values.style.apply(lambda _: flags.map(lambda f: DRIFT_STYLE if f else ""), axis=None)
        .format(_format_p, subset=p_columns)
        .format("{:.3f}", subset=other_columns, na_rep="–")
    )
    st.dataframe(styled, width="stretch")
    st.caption(
        "Highlighted: the pair is flagged by that test. The KS statistic (0–1) measures the size of the change and "
        "stays comparable when p-values are all close to zero."
    )

    with st.expander("About the tests"):
        for test in result.details["measures"]["measure"]:
            st.markdown(f"**{TESTS[test]['name']}**: {TESTS[test]['description']}")


def render_statistical_tests_tab(
    X_before: pd.DataFrame, y_before: pd.Series, X_after: pd.DataFrame, y_after: pd.Series, feature_names: list[str]
) -> None:
    """Renders the Statistical Tests tab.

    Args:
        X_before: Feature matrix for 'before' window.
        y_before: Target variable for 'before' window.
        X_after: Feature matrix for 'after' window.
        y_after: Target variable for 'after' window.
        feature_names: Selected feature names.
    """
    _display_intro()
    settings = _render_config()
    if not settings["tests"]:
        st.warning("Select at least one test in the Test Configuration.")
        return

    with st.spinner("Running statistical tests..."):
        try:
            result, params = _run_tests(X_before, y_before, X_after, y_after, settings)
            _display_tests_table(result, params)
            _display_feature_table(result)
            skipped = result.details["skipped_classes"]
            if skipped:
                st.caption(
                    "Not compared, because the class has no samples in one of the windows: "
                    + ", ".join(format_class_label(label) for label in skipped)
                    + "."
                )
        except DriftDetectionError as e:
            # No class has samples in both windows, so there is nothing to compare.
            st.warning(str(e))
        except Exception as e:
            st.error(f"An error occurred while running the statistical tests: {e}")
            st.text(traceback.format_exc())
