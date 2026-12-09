import traceback
import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt

from stride.results import DetectionResult
from stride.xai.clustering import (
    ClusterDriftDetector,
    plot_centers_shift,
    plot_clusters_by_class,
    plot_drift_clustered,
    plot_feature_shift_heatmap,
)

STATISTICS = ("mean", "median", "std")

DRIFT_STYLE = "background-color: rgba(231, 76, 60, 0.25)"
CHANGE_STYLES = {
    "disappeared": DRIFT_STYLE,
    "appeared": "background-color: rgba(52, 152, 219, 0.25)",
    "changed": "background-color: rgba(243, 156, 18, 0.25)",
}

# A tracked cluster "grew" / "shrank" when its share of the class at least doubles / halves
# and changes by at least this many percentage points.
SHARE_CHANGE_MIN = 0.05
# Number of features listed per cluster in the findings table.
TOP_FEATURES = 3
# The permutation check (whether the changes exceed sampling noise) is hidden for now;
# set to True to show its settings, the verdict below the table and its histogram again.
SHOW_PERMUTATION_CHECK = False


def _display_intro():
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


def _threshold(result: DetectionResult, measure: str) -> float:
    """Threshold the detector applied to a measure, as recorded in the evidence."""
    return float(result.evidence.loc[result.evidence["measure"] == measure, "threshold"].iloc[0])


def _display_noise_check(result: DetectionResult, permutation_alpha: float):
    """States whether the changes found exceed what random re-splits of the windows produce.

    Args:
        result: Result of the cluster detector.
        permutation_alpha: Significance level of the permutation test.
    """
    null_strengths = result.details["null_strengths"]
    if null_strengths is None:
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


def _class_name(label) -> str:
    """Readable class label: integral numbers without decimals, anything else as text."""
    if isinstance(label, (bool, np.bool_)):
        return str(label)
    if isinstance(label, (int, float, np.integer, np.floating)) and float(label).is_integer():
        return str(int(label))
    return str(label)


def _format_shift(feature, value: float, statistic: str | None = None) -> str:
    """``"X1 +0.92σ"``, optionally with the statistic: ``"X1 std −0.31σ"``."""
    name = f"{feature} {statistic}" if statistic and statistic != "mean" else f"{feature}"
    return f"{name} {value:+.2f}σ".replace("-", "−")


def _changed_features(result: DetectionResult, k: int) -> str:
    """Features of a tracked cluster whose statistics changed beyond the threshold, largest change first.

    The change of the mean is reported when it exceeds the threshold; otherwise the largest
    flagged change of another statistic (the median is the noisiest of them).
    """
    evidence = result.evidence
    flagged = evidence[(evidence["cluster"] == k) & evidence["measure"].isin(STATISTICS) & evidence["flagged"]]
    changes = []
    for feature, rows in flagged.groupby("feature", sort=False):
        shifts = dict(zip(rows["measure"], rows["value"]))
        stat = "mean" if "mean" in shifts else max(shifts, key=lambda s: abs(shifts[s]))
        changes.append((feature, stat, shifts[stat]))
    changes.sort(key=lambda c: abs(c[2]), reverse=True)
    return ", ".join(_format_shift(f, v, s) for f, s, v in changes[:TOP_FEATURES])


def _cluster_location(result: DetectionResult, k: int) -> str:
    """Features in which a cluster lies furthest from the mean of its class in the Before window (beyond the threshold)."""
    clusters, centroids = result.details["clusters"], result.details["centroids"]
    cluster = clusters.set_index("cluster").loc[k]
    in_class = clusters[(clusters["class"] == cluster["class"]) & (clusters["n_before"] > 0)]
    if in_class.empty:
        return ""
    before = centroids.xs("before", level="window")
    sizes = in_class["n_before"].to_numpy(dtype=float)
    class_mean = (before.loc[in_class["cluster"]].to_numpy() * sizes[:, None]).sum(axis=0) / sizes.sum()
    center = centroids.loc[(k, "before" if cluster["n_before"] > 0 else "after")].to_numpy()
    offset = center - class_mean
    threshold = _threshold(result, "mean")
    order = [i for i in np.argsort(-np.abs(offset))[:TOP_FEATURES] if abs(offset[i]) > threshold]
    return ", ".join(_format_shift(centroids.columns[i], offset[i]) for i in order)


def _findings_dataframe(result: DetectionResult) -> pd.DataFrame:
    """One row per cluster describing what changed between the windows.

    Args:
        result: Result of the cluster detector.

    Returns:
        Class, cluster, the changes found (``Changes``), the cluster size and its share of the
        class in both windows, the centroid shift, the spread change, and the key features: for
        tracked clusters the features that changed most, for appeared and disappeared clusters the
        features in which the cluster lies furthest from its class. Rows are grouped by class;
        within a class, appeared and disappeared clusters come first, then the clusters with the
        most changes.
    """
    evidence = result.evidence
    class_order = {cl: i for i, cl in enumerate(evidence.loc[evidence["measure"] == "cluster_count", "class"])}
    rows = []
    for cluster in result.details["clusters"].to_dict("records"):
        k = int(cluster["cluster"])
        share_old, share_new = cluster["share_before"], cluster["share_after"]
        row = {
            "Class": _class_name(cluster["class"]),
            "Cluster": k,
            "Size": f"{cluster['n_before']} → {cluster['n_after']}",
            "Share of Class": f"{share_old:.0%} → {share_new:.0%}",
            "Centroid Shift": None,
            "Spread Change": None,
        }
        if cluster["status"] != "tracked":
            changes = [cluster["status"]]
            row["Key Features"] = _cluster_location(result, k)
            severity = 1e6 + cluster["n_before"] + cluster["n_after"]
        else:
            changes = []
            if cluster["centroid_flagged"]:
                changes.append("moved")
            if not changes and cluster["statistics_flagged"] > 0:
                changes.append("statistics changed")
            if cluster["spread_flagged"]:
                changes.append("wider" if cluster["spread_change"] > 0 else "narrower")
            if abs(share_new - share_old) >= SHARE_CHANGE_MIN:
                if share_new >= 2 * share_old:
                    changes.append("grew")
                elif share_new <= share_old / 2:
                    changes.append("shrank")
            row["Centroid Shift"] = cluster["centroid_shift"]
            row["Spread Change"] = cluster["spread_change"] * 100
            row["Key Features"] = _changed_features(result, k)
            severity = len(changes) * 1e3 + cluster["centroid_shift"]
        row["Changes"] = ", ".join(changes) or "unchanged"
        row["_class_order"] = class_order[cluster["class"]]
        row["_severity"] = severity
        rows.append(row)

    columns = ["Class", "Cluster", "Changes", "Size", "Share of Class", "Centroid Shift", "Spread Change", "Key Features"]
    df = pd.DataFrame(rows, columns=columns + ["_class_order", "_severity"])
    df = df.sort_values(["_class_order", "_severity", "Cluster"], ascending=[True, False, True])
    return df[columns].reset_index(drop=True)


def _changes_style(changes: str) -> str:
    """Background of the ``Changes`` cell: structural changes, other changes, or none."""
    if changes in CHANGE_STYLES:
        return CHANGE_STYLES[changes]
    return "" if changes == "unchanged" else CHANGE_STYLES["changed"]


def _display_findings(result: DetectionResult, permutation_alpha: float):
    """Displays the summary counts and the table of changes per cluster.

    Args:
        result: Result of the cluster detector.
        permutation_alpha: Significance level of the permutation test.
    """
    st.subheader("What Changed")
    df = _findings_dataframe(result)
    thr_centroid_shift = _threshold(result, "centroid_shift")
    thr_desc_stats, thr_spread = _threshold(result, "mean"), _threshold(result, "spread")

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
                help="Clusters of the Before window are numbered first (0 … n-1); clusters that appear only in the After window follow",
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
            "Class": clusters["class"].map(_class_name),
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


def _display_cluster_overview_table(result: DetectionResult):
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
                help="Clusters of the Before window are numbered first (0 … n-1); clusters that appear only in the After window follow",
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
                    f"threshold {_threshold(result, 'centroid_shift'):.3f}"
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
                help=f"Relative change of the spread; threshold ±{_threshold(result, 'spread'):.0%}",
                format="%+.1f%%",
            ),
            "Spread Drift": st.column_config.CheckboxColumn("Spread Drift"),
        },
        width="stretch",
        hide_index=True,
    )


def _stats_shift_dataframe(result: DetectionResult) -> pd.DataFrame:
    """Change of the per-cluster statistics of clusters present in both windows, in σ."""
    clusters = result.details["clusters"]
    tracked = clusters.loc[clusters["status"] == "tracked", "cluster"]
    evidence = result.evidence
    rows = evidence[evidence["cluster"].isin(tracked) & evidence["measure"].isin(STATISTICS)]
    columns = ["Cluster", "Feature", *STATISTICS]
    if rows.empty:
        return pd.DataFrame(columns=columns)
    table = rows.pivot(index=["cluster", "feature"], columns="measure", values="value")
    table = table.loc[list(dict.fromkeys(zip(rows["cluster"], rows["feature"]))), list(STATISTICS)].reset_index()
    table.columns = columns
    return table.astype({"Cluster": int, "Feature": str})


def _display_stats_shift_table(result: DetectionResult):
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

    thr = _threshold(result, "mean")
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


def _display_centroids_table(result: DetectionResult):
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


def _plot_permutation_test(result: DetectionResult):
    """Histogram of the drift strength of random re-splits of the windows with the observed strength."""
    fig, ax = plt.subplots(figsize=(8, 3.5))
    ax.hist(
        result.details["null_strengths"],
        bins=15,
        color="#95a5a6",
        edgecolor="white",
        label="Random re-splits (sampling noise)",
    )
    ax.axvline(
        result.strength,
        color="#c0392b",
        linewidth=2,
        label=f"Observed strength (p = {result.p_value:.3f})",
    )
    ax.set_xlabel("Drift strength")
    ax.set_ylabel("Number of re-splits")
    ax.set_title("Permutation test")
    ax.legend()
    fig.tight_layout()
    return fig


def _show(fig):
    """Render a matplotlib figure and release it."""
    st.pyplot(fig)
    plt.close(fig)


def _display_visualizations(
    X_before: pd.DataFrame,
    X_after: pd.DataFrame,
    y_before: np.ndarray,
    y_after: np.ndarray,
    result: DetectionResult,
):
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
    _show(plot_clusters_by_class(X_before, X_after, y_before, y_after, labels_old, labels_new))

    col_centroids, col_heatmap = st.columns(2)
    with col_centroids:
        st.subheader("Centroid Shifts")
        st.caption("× centroid in the Before window, ● in the After window; a dashed line joins the two.")
        _show(plot_centers_shift(X_before, X_after, y_before, y_after, labels_old, labels_new))
    with col_heatmap:
        st.subheader("Feature Changes per Cluster")
        clusters = result.details["clusters"]
        tracked = clusters[clusters["status"] == "tracked"]
        if tracked.empty:
            st.info("No cluster is present in both windows, so there are no per-cluster feature changes to show.")
            return
        statistic = st.radio("Statistic", list(STATISTICS), horizontal=True, key="cluster_heatmap_statistic")
        names = {int(k): f"{int(k)}\n(class {_class_name(cl)})" for k, cl in zip(tracked["cluster"], tracked["class"])}
        _show(plot_feature_shift_heatmap(result, statistic=statistic, cluster_names=names))


def _display_details(
    X_before: pd.DataFrame,
    X_after: pd.DataFrame,
    y_before: np.ndarray,
    y_after: np.ndarray,
    result: DetectionResult,
):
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
        _show(plot_drift_clustered(X_before, X_after, y_before, y_after, labels_old, labels_new))
    if SHOW_PERMUTATION_CHECK and result.details["null_strengths"] is not None:
        with st.expander("Permutation check"):
            _show(_plot_permutation_test(result))


@st.cache_data(show_spinner=False)
def _run_detector(X_before, y_before, X_after, y_after, settings: dict) -> DetectionResult:
    """Run the detector once per pair of windows and settings; switching views reuses the result."""
    # Fixed random_state: identical windows always give identical clusters and p-value.
    # Permutations run sequentially: worker processes would each re-import stride (and
    # TensorFlow), which slows down and eventually stalls a long-running dashboard session.
    return ClusterDriftDetector(random_state=42, **settings).detect(X_before, y_before, X_after, y_after)


def render_clustering_analysis_tab(X_before: pd.DataFrame, y_before: np.ndarray, X_after: pd.DataFrame, y_after: np.ndarray):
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
