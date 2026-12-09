"""Clustering tab: what changed between the clusters of the two windows."""

import traceback

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
from matplotlib.figure import Figure

from stride.clustering import (
    STATISTICS,
    ClusterDriftDetector,
    applied_threshold,
    plot_centers_shift,
    plot_clusters_by_class,
    plot_drift_clustered,
    plot_feature_shift_heatmap,
    plot_permutation_histogram,
    statistic_shifts,
    summarize_cluster_changes,
)
from stride.plotting import format_class_label
from stride.results import DetectionResult

DRIFT_STYLE = "background-color: rgba(231, 76, 60, 0.25)"
CHANGE_STYLES = {
    "disappeared": DRIFT_STYLE,
    "appeared": "background-color: rgba(52, 152, 219, 0.25)",
    "changed": "background-color: rgba(243, 156, 18, 0.25)",
}

# A tracked cluster "grew" / "shrank" when its share of the class at least doubles / halves
# and changes by at least this many percentage points.
SHARE_CHANGE_MIN = 0.05
CLUSTER_NUMBER_HELP = (
    "Clusters of the Before window are numbered first (0 … n-1); clusters that appear only in the After window follow"
)
# Number of features listed per cluster in the findings table.
TOP_FEATURES = 3
# The permutation check (whether the changes exceed sampling noise) is hidden for now;
# set to True to show its settings, the verdict below the table and its histogram again.
SHOW_PERMUTATION_CHECK = False


def _display_intro() -> None:
    """Renders the introductory text for the Clustering Analysis tab."""
    st.header("Clustering Analysis")
    st.markdown(
        """
    This tab explains **what** changed between the **Before Drift** and **After Drift**
    windows; whether and when drift occurs is the job of the drift detectors
    (see the *Drift Detection* tab).

    Within each class, X-Means finds the clusters of the *Before* window, and the
    *After* window is assigned to the nearest of those clusters, so both windows are
    described by the same clusters. The table below lists, per cluster, whether it
    disappeared, appeared, moved, changed its spread or its share of the class, and
    which features changed the most.
    """
    )


def _render_detector_config() -> dict:
    """Renders the detector settings and returns them as keyword arguments of the detector."""
    with st.expander("Clustering Configuration", expanded=False):
        col1, col2, col3 = st.columns(3)
        with col1:
            k_init = st.number_input(
                "Initial clusters per class (k_init)",
                min_value=1,
                max_value=10,
                value=2,
                help="Number of clusters X-Means starts from in every class.",
            )
            k_max = st.number_input(
                "Maximum clusters per class (k_max)",
                min_value=int(k_init),
                max_value=30,
                value=max(10, int(k_init)),
                help="Upper limit of the number of clusters X-Means may find in every class.",
            )
        n_permutations, permutation_alpha = 0, 0.05
        with col2:
            if SHOW_PERMUTATION_CHECK:
                n_permutations = st.number_input(
                    "Permutations",
                    min_value=0,
                    max_value=500,
                    value=50,
                    step=10,
                    help=(
                        "Random re-splits of the pooled windows, used to check whether the changes found are larger "
                        "than sampling noise. More permutations give a finer p-value (the smallest attainable is "
                        "1 / (permutations + 1)) but take proportionally longer. 0 disables the check."
                    ),
                )
                permutation_alpha = st.select_slider(
                    "Significance level",
                    options=[0.01, 0.05, 0.1],
                    value=0.05,
                    help="The changes count as larger than sampling noise when the permutation p-value is below this level.",
                    disabled=n_permutations == 0,
                )
            use_alpha = st.checkbox(
                "Require significant per-cluster changes",
                value=False,
                help=(
                    "Additionally require a two-sample test (α = 0.01) that accounts for the cluster size before a "
                    "centroid, statistic or spread change counts. Removes spurious flags in small clusters at the "
                    "cost of some sensitivity."
                ),
            )
        with col3:
            matching = st.radio(
                "Cluster matching",
                options=["reference", "independent"],
                format_func=lambda m: {
                    "reference": "Assign to reference clusters",
                    "independent": "Independent clusterings (legacy)",
                }[m],
                help=(
                    "Reference: the After window is assigned to the clusters of the Before window. "
                    "Independent: both windows are clustered separately and centroids are paired "
                    "with the Hungarian algorithm."
                ),
            )
    return {
        "k_init": int(k_init),
        "k_max": int(k_max),
        "matching": matching,
        "n_permutations": int(n_permutations),
        "permutation_alpha": float(permutation_alpha),
        "alpha": 0.01 if use_alpha else None,
    }


def _display_noise_check(result: DetectionResult, permutation_alpha: float) -> None:
    """States whether the changes found exceed what random re-splits of the windows produce.

    Args:
        result: Result of the cluster detector.
        permutation_alpha: Significance level of the permutation test.
    """
    null_strengths = result.details["null_strengths"]
    if null_strengths is None or result.strength is None or result.p_value is None:
        st.caption("The permutation check is disabled, so the changes are not compared with sampling noise.")
        return

    n_total = len(null_strengths)
    n_as_large = int(np.sum(null_strengths >= result.strength - 1e-12))
    as_large = "none" if n_as_large == 0 else f"only {n_as_large}"
    if result.p_value < permutation_alpha:
        st.caption(
            f"✅ These changes are larger than sampling noise: {as_large} of {n_total} random re-splits of the pooled "
            f"windows produced changes as extensive (permutation p = {result.p_value:.3f})."
        )
    else:
        st.warning(
            f"Changes as extensive also appear in {n_as_large} of {n_total} random re-splits of the pooled windows "
            f"(permutation p = {result.p_value:.3f}), so the findings above may be sampling noise rather than drift."
        )


def _findings_dataframe(result: DetectionResult) -> pd.DataFrame:
    """The table of `summarize_cluster_changes` with the headings and texts shown in the tab.

    Args:
        result: Result of the cluster detector.

    Returns:
        One row per cluster: class, cluster, the changes found, the cluster size and its share of
        the class in both windows as text, the centroid shift, the spread change in percent, and
        the key features.
    """
    summary = summarize_cluster_changes(result, top_features=TOP_FEATURES, min_share_change=SHARE_CHANGE_MIN)
    return pd.DataFrame(
        {
            "Class": summary["class"].map(format_class_label),
            "Cluster": summary["cluster"],
            "Changes": summary["changes"],
            "Size": [f"{before} → {after}" for before, after in zip(summary["n_before"], summary["n_after"])],
            "Share of Class": [
                f"{before:.0%} → {after:.0%}" for before, after in zip(summary["share_before"], summary["share_after"])
            ],
            "Centroid Shift": summary["centroid_shift"],
            "Spread Change": summary["spread_change"] * 100,
            "Key Features": summary["key_features"],
        }
    )


def _stats_shift_dataframe(result: DetectionResult) -> pd.DataFrame:
    """The table of `statistic_shifts` with the headings shown in the tab."""
    return statistic_shifts(result).rename(columns={"cluster": "Cluster", "feature": "Feature"})


def _changes_style(changes: str) -> str:
    """Background of the ``Changes`` cell: structural changes, other changes, or none."""
    if changes in CHANGE_STYLES:
        return CHANGE_STYLES[changes]
    return "" if changes == "unchanged" else CHANGE_STYLES["changed"]


def _display_findings(result: DetectionResult, permutation_alpha: float) -> None:
    """Displays the summary counts and the table of changes per cluster.

    Args:
        result: Result of the cluster detector.
        permutation_alpha: Significance level of the permutation test.
    """
    st.subheader("What Changed")
    df = _findings_dataframe(result)
    thr_centroid_shift = applied_threshold(result, "centroid_shift")
    thr_desc_stats, thr_spread = applied_threshold(result, "mean"), applied_threshold(result, "spread")

    statuses = df["Changes"]
    col_ref, col_disappeared, col_appeared, col_changed = st.columns(4)
    col_ref.metric("Clusters Before", int((result.details["clusters"]["n_before"] > 0).sum()))
    col_disappeared.metric("Disappeared", int((statuses == "disappeared").sum()))
    col_appeared.metric("Appeared", int((statuses == "appeared").sum()))
    col_changed.metric(
        "Changed",
        int((~statuses.isin(["appeared", "disappeared", "unchanged"])).sum()),
        help="Clusters present in both windows that moved, changed their statistics, spread or share of the class.",
    )

    st.dataframe(
        df.style.map(_changes_style, subset=["Changes"]),
        column_config={
            "Class": st.column_config.TextColumn("Class"),
            "Cluster": st.column_config.NumberColumn(
                "Cluster",
                help=CLUSTER_NUMBER_HELP,
            ),
            "Changes": st.column_config.TextColumn(
                "Changes",
                help=(
                    "disappeared: receives significantly fewer After samples than expected; "
                    "appeared: a region of the After window not explained by the Before clusters; "
                    f"moved: centroid shift above {thr_centroid_shift:.2f}; "
                    f"statistics changed: a mean, median or standard deviation changed by more than "
                    f"{thr_desc_stats:g} σ; "
                    f"wider / narrower: spread changed by more than {thr_spread:.0%}; "
                    f"grew / shrank: share of the class at least doubled / halved (by ≥ {SHARE_CHANGE_MIN:.0%} points)"
                ),
                width="medium",
            ),
            "Size": st.column_config.TextColumn("Size", help="Samples in the Before → After window"),
            "Share of Class": st.column_config.TextColumn(
                "Share of Class", help="Share of the samples of the class in the Before → After window"
            ),
            "Centroid Shift": st.column_config.NumberColumn(
                "Centroid Shift",
                help=(f"Distance between the centroids in standardised features; threshold {thr_centroid_shift:.2f}"),
                format="%.2f",
            ),
            "Spread Change": st.column_config.NumberColumn(
                "Spread Change",
                help="Relative change of the mean distance of the samples to their centroid",
                format="%+.0f%%",
            ),
            "Key Features": st.column_config.TextColumn(
                "Key Features",
                help=(
                    "Tracked clusters: the features whose statistics changed most (mean unless stated, in standard "
                    "deviations σ). Appeared / disappeared clusters: where the cluster lies relative to the mean of "
                    "its class in the Before window."
                ),
                width="large",
            ),
        },
        width="stretch",
        hide_index=True,
    )
    if SHOW_PERMUTATION_CHECK:
        _display_noise_check(result, permutation_alpha)


def _cluster_overview_dataframe(result: DetectionResult) -> pd.DataFrame:
    """One row per cluster: class, size in both windows, status, centroid shift and spread.

    Args:
        result: Result of the cluster detector.
    """
    clusters = result.details["clusters"]
    return pd.DataFrame(
        {
            "Cluster": clusters["cluster"].astype(int),
            "Class": clusters["class"].map(format_class_label),
            "Status": clusters["status"],
            "Samples Before": clusters["n_before"].astype(int),
            "Samples After": clusters["n_after"].astype(int),
            "Centroid Shift": clusters["centroid_shift"],
            "Centroid Drift": clusters["centroid_flagged"].astype(bool),
            "Spread Before": clusters["spread_before"],
            "Spread After": clusters["spread_after"],
            "Spread Change": clusters["spread_change"] * 100,
            "Spread Drift": clusters["spread_flagged"].astype(bool),
        }
    )


def _display_cluster_overview_table(result: DetectionResult) -> None:
    """Displays the status, size, centroid shift and spread of every cluster.

    Args:
        result: Result of the cluster detector.
    """
    df = _cluster_overview_dataframe(result)
    styled = df.style.map(
        lambda s: DRIFT_STYLE if s in ("appeared", "disappeared") else "",
        subset=["Status"],
    )
    st.dataframe(
        styled,
        column_config={
            "Cluster": st.column_config.NumberColumn(
                "Cluster",
                help=CLUSTER_NUMBER_HELP,
            ),
            "Class": st.column_config.TextColumn("Class"),
            "Status": st.column_config.TextColumn(
                "Status",
                help=(
                    "tracked: present in both windows; appeared: a region of the After window not explained by the "
                    "Before clusters; disappeared: receives significantly fewer After samples than expected"
                ),
            ),
            "Samples Before": st.column_config.NumberColumn("Samples Before"),
            "Samples After": st.column_config.NumberColumn("Samples After"),
            "Centroid Shift": st.column_config.NumberColumn(
                "Centroid Shift",
                help=(
                    "Euclidean distance between the centroids (standardised features); "
                    f"threshold {applied_threshold(result, 'centroid_shift'):.3f}"
                ),
                format="%.3f",
            ),
            "Centroid Drift": st.column_config.CheckboxColumn("Centroid Drift"),
            "Spread Before": st.column_config.NumberColumn(
                "Spread Before", help="Mean distance of the samples to their centroid", format="%.3f"
            ),
            "Spread After": st.column_config.NumberColumn("Spread After", format="%.3f"),
            "Spread Change": st.column_config.NumberColumn(
                "Spread Change",
                help=f"Relative change of the spread; threshold ±{applied_threshold(result, 'spread'):.0%}",
                format="%+.1f%%",
            ),
            "Spread Drift": st.column_config.CheckboxColumn("Spread Drift"),
        },
        width="stretch",
        hide_index=True,
    )


def _display_stats_shift_table(result: DetectionResult) -> None:
    """Displays the change of the per-cluster mean, median and standard deviation.

    Shifts are absolute changes of standardised features, i.e. expressed in
    standard deviations (σ) of each feature.

    Args:
        result: Result of the cluster detector.
    """
    df = _stats_shift_dataframe(result)
    if df.empty:
        st.info("No cluster is present in both windows, so per-cluster statistics are not compared.")
        return

    thr = applied_threshold(result, "mean")
    st.caption(
        f"Change of each statistic between the windows for clusters present in both, in standard deviations (σ) "
        f"of the feature. Highlighted: |change| > {thr:g} σ."
    )
    styled = df.style.map(lambda v: DRIFT_STYLE if pd.notna(v) and abs(v) > thr else "", subset=list(STATISTICS))
    st.dataframe(
        styled,
        column_config={
            "Cluster": st.column_config.NumberColumn("Cluster"),
            "Feature": st.column_config.TextColumn("Feature"),
            **{s: st.column_config.NumberColumn(f"Δ {s}", format="%+.3f σ") for s in STATISTICS},
        },
        width="stretch",
        hide_index=True,
    )


def _display_centroids_table(result: DetectionResult) -> None:
    """Displays the centroids of every cluster in both windows (standardised features).

    Args:
        result: Result of the cluster detector.
    """
    centroids = result.details["centroids"]
    columns = [str(c) for c in centroids.columns]
    rows = [
        {
            "Cluster": int(cluster),
            "Window": window.capitalize(),
            **{c: (None if pd.isna(v) else float(v)) for c, v in zip(columns, values)},
        }
        for (cluster, window), values in zip(centroids.index, centroids.to_numpy())
    ]

    st.caption("Centroids in standardised feature space (mean 0, standard deviation 1 in the Before window).")
    st.dataframe(
        pd.DataFrame(rows),
        column_config={
            "Cluster": st.column_config.NumberColumn("Cluster"),
            "Window": st.column_config.TextColumn("Window"),
            **{c: st.column_config.NumberColumn(c, format="%.3f") for c in columns},
        },
        width="stretch",
        hide_index=True,
    )


def _show(fig: Figure) -> None:
    """Render a matplotlib figure and release it."""
    st.pyplot(fig)
    plt.close(fig)


def _display_visualizations(
    X_before: pd.DataFrame,
    X_after: pd.DataFrame,
    y_before: np.ndarray,
    y_after: np.ndarray,
    result: DetectionResult,
) -> None:
    """Displays the clusters of every class in both windows, the centroid shifts and the feature shift heatmap.

    Args:
        X_before: Feature matrix for 'before' window
        X_after: Feature matrix for 'after' window
        y_before: Target variable for 'before' window
        y_after: Target variable for 'after' window
        result: Result of the cluster detector.
    """
    labels_old, labels_new = result.details["cluster_labels_before"], result.details["cluster_labels_after"]

    st.subheader("Clusters Before and After")
    if X_before.shape[1] > 2:
        st.caption("More than two features: the plots show the first two principal components (PCA).")
    _show(plot_clusters_by_class(X_before, y_before, X_after, y_after, labels_old, labels_new))

    col_centroids, col_heatmap = st.columns(2)
    with col_centroids:
        st.subheader("Centroid Shifts")
        st.caption("× centroid in the Before window, ● in the After window; a dashed line joins the two.")
        _show(plot_centers_shift(X_before, X_after, labels_old, labels_new))
    with col_heatmap:
        st.subheader("Feature Changes per Cluster")
        clusters = result.details["clusters"]
        tracked = clusters[clusters["status"] == "tracked"]
        if tracked.empty:
            st.info("No cluster is present in both windows, so there are no per-cluster feature changes to show.")
            return
        statistic = st.radio("Statistic", list(STATISTICS), horizontal=True, key="cluster_heatmap_statistic")
        names = {int(k): f"{int(k)}\n(class {format_class_label(cl)})" for k, cl in zip(tracked["cluster"], tracked["class"])}
        _show(plot_feature_shift_heatmap(result, statistic=statistic, cluster_names=names))


def _display_details(
    X_before: pd.DataFrame,
    X_after: pd.DataFrame,
    y_before: np.ndarray,
    y_after: np.ndarray,
    result: DetectionResult,
) -> None:
    """Displays the detailed tables and plots behind the findings in expanders.

    Args:
        X_before: Feature matrix for 'before' window
        X_after: Feature matrix for 'after' window
        y_before: Target variable for 'before' window
        y_after: Target variable for 'after' window
        result: Result of the cluster detector.
    """
    st.subheader("Details")
    with st.expander("Cluster sizes, centroid shifts and spread"):
        _display_cluster_overview_table(result)
    with st.expander("Statistics of every feature per cluster"):
        _display_stats_shift_table(result)
    with st.expander("Centroids"):
        _display_centroids_table(result)
    with st.expander("All clusters of both windows together"):
        labels_old, labels_new = result.details["cluster_labels_before"], result.details["cluster_labels_after"]
        _show(plot_drift_clustered(X_before, X_after, labels_old, labels_new))
    if SHOW_PERMUTATION_CHECK and result.details["null_strengths"] is not None:
        with st.expander("Permutation check"):
            _show(plot_permutation_histogram(result))


@st.cache_data(show_spinner=False)
def _run_detector(
    X_before: pd.DataFrame, y_before: pd.Series, X_after: pd.DataFrame, y_after: pd.Series, settings: dict
) -> DetectionResult:
    """Run the detector once per pair of windows and settings; switching views reuses the result."""
    # Fixed random_state: identical windows always give identical clusters and p-value.
    # Permutations run sequentially: worker processes would each re-import stride (and
    # TensorFlow), which slows down and eventually stalls a long-running dashboard session.
    return ClusterDriftDetector(random_state=42, **settings).detect(X_before, y_before, X_after, y_after)


def render_clustering_analysis_tab(
    X_before: pd.DataFrame, y_before: np.ndarray, X_after: pd.DataFrame, y_after: np.ndarray
) -> None:
    """Renders the Clustering Analysis tab.

    Args:
        X_before: Feature matrix for 'before' window
        y_before: Target variable for 'before' window
        X_after: Feature matrix for 'after' window
        y_after: Target variable for 'after' window
    """
    _display_intro()
    settings = _render_detector_config()

    with st.spinner("Clustering both windows and comparing the clusters..."):
        try:
            result = _run_detector(X_before, y_before, X_after, y_after, settings)

            _display_findings(result, settings["permutation_alpha"])
            _display_visualizations(X_before, X_after, y_before, y_after, result)
            _display_details(X_before, X_after, y_before, y_after, result)

        except Exception as e:
            st.error(f"An error occurred during drift detection: {e}")
            st.text(traceback.format_exc())
