# Interactive Streamlit Dashboard

STRIDE includes a reactive [Streamlit](https://streamlit.io/) application designed for interactive stream forensics, parameter experimentation, and research demonstrations.

![The decision boundary tab: the boundary of the classifier before and after the drift](../assets/dashboard/decision-boundary.png)

The sidebar selects the stream, the classifier and the two windows that are compared; every tab then analyses the same two windows. The pictures on this page show the default stream (SEA, with a change of the concept at sample 10 000) and the windows on both sides of the change.

| Statistical tests | Clusters before and after | Feature importance |
| :---: | :---: | :---: |
| [![The statistical tests tab](../assets/dashboard/statistical-tests.png)](../assets/dashboard/statistical-tests.png) | [![The clustering tab](../assets/dashboard/clustering.png)](../assets/dashboard/clustering.png) | [![The feature importance tab](../assets/dashboard/feature-importance.png)](../assets/dashboard/feature-importance.png) |

---

## Architectural Principles

The dashboard is structured around strict separation of concerns:

* **Decoupled Architecture**: All analytical algorithms and estimators reside under `src/stride/` without any Streamlit dependencies. The dashboard code under `src/stride/dashboard/` (the subpackage `stride.dashboard`) handles exclusively UI layout, widget configuration, and state synchronization.
* **Session State Isolation**: All stream datasets, model instances, and analytical outputs are isolated per execution context in `st.session_state`.
* **Computation Gating**: Heavy computations (such as SSNP neural autoencoder training, SHAP value calculations, and distance matrix computations) are gated behind explicit calculation triggers (`st.form` and `st.fragment`) to prevent unnecessary full-page reruns on widget adjustments.

---

## The Dashboard and the Library

The dashboard is a client of the public API: a tab reads the settings, calls `stride` and renders the result. Everything it shows can be reproduced in a script or a notebook with the calls below, and no figure is drawn by the dashboard itself.

| Tab | Analysis | Tables | Figures |
| :--- | :--- | :--- | :--- |
| Drift Detection | `stride.models.build_online_estimator`, `stride.drift.generate_error_stream`, `rolling_error_rate`, `run_drift_detection` | `summarize_drifts`, `compare_with_ground_truth` | `plot_drift_detection` |
| Prototype Analysis | `stride.recurrence.RecurringConceptAnalyzer` (`explain`, `recluster`) | `summarize_windows`, `class_counts`, `prototype_counts`, `prototype_coverage`, `prototype_feature_statistics` | `plot_class_shares`, `plot_prototype_counts`, `plot_cluster_timeline`, `plot_prototype_comparison`, `plot_window_prototypes`, `plot_distance_to_all_windows`, `plot_distance_matrix` |
| Data Comparison | | | `stride.plotting.plot_data_stream` |
| Statistical Tests | `stride.stats.StatisticalTestsDetector`, `class_statistics` | the evidence of the result | |
| Clustering | `stride.clustering.ClusterDriftDetector` | `summarize_cluster_changes`, `statistic_shifts` | `plot_clusters_by_class`, `plot_centers_shift`, `plot_feature_shift_heatmap`, `plot_drift_clustered` |
| Feature Importance | `stride.importance.FeatureImportanceExplainer` | | `explanation.plot("drift_importance")`, `explanation.plot("predictive_importance")` |
| Decision Boundary | `stride.boundary.DecisionBoundaryExplainer` | `explanation.to_frame("rules")` | `explanation.plot("boundaries")`, `explanation.plot("drift_map")` |
| Dataset stitcher | `stride.datasets.FeatureMatcher`, `DriftBlender` | | `stride.plotting.plot_drift_schedule` |

Three tests keep it that way (`tests/test_dashboard_package.py`): the dashboard imports only names that `stride` and its subpackages export, it imports no plotting library except to release figures, and no module outside `stride.dashboard` imports Streamlit.

---

## Launching the Application

### 1. Installation

Ensure that the dashboard extra is installed in your virtual environment:

```bash
pip install "stride-xai[dashboard]"
```

### 2. Local Execution

The dashboard is part of the package (`stride.dashboard`) and starts with one command, from any directory:

```bash
stride-dashboard
```

The application opens by default at `http://localhost:8501`. Options of `streamlit run` are passed on, for example `stride-dashboard --server.port 8502`; `python -m stride.dashboard` does the same as the command.

Datasets that are uploaded or stitched in the dashboard are saved in the data directory of the user (`~/Library/Application Support/stride/datasets` on macOS, `%LOCALAPPDATA%\stride\datasets` on Windows, `~/.local/share/stride/datasets` elsewhere). Set the environment variable `STRIDE_DATA_DIR` to keep them somewhere else:

```bash
STRIDE_DATA_DIR=./my-datasets stride-dashboard
```

### 3. Hosted Online Demonstration

For quick evaluation without local installation, a public deployment is hosted on Streamlit Community Cloud:

**[stream-insight-and-drift-explanation.streamlit.app](https://stream-insight-and-drift-explanation.streamlit.app/)**

---

## Dashboard Workflow & Multi-Tab Layout

The dashboard organizes stream forensics into eight analytical tabs:

```mermaid
flowchart TD
    Config["Sidebar Controls\n(Dataset, Windows, Model, Drift)"] --> App["STRIDE Dashboard"]
    App --> Tab1["1. Dataset Overview"]
    App --> Tab2["2. Drift Detection"]
    App --> Tab3["3. Prototype Analysis"]
    App --> Tab4["4. Data Comparison"]
    App --> Tab5["5. Statistical Tests"]
    App --> Tab6["6. Clustering"]
    App --> Tab7["7. Feature Importance"]
    App --> Tab8["8. Decision Boundary"]
    App -.-> Stitcher["Dataset Stitcher Modal\n(Shaker Semi-Synthetic Protocol)"]
```

### Tab 1: Dataset Overview
* **Stream Summary**: Number of samples, features and windows, class balance, and ground-truth drift metadata of synthetic datasets (drift points, intervals, drifting features).
* **Data Preview**: The first samples of the stream and descriptive statistics of the full stream.

### Tab 2: Drift Detection
* **Online Error Trajectory**: Real-time error rate curves plotted alongside cumulative accuracy.
* **Sequential Drift Detectors**: Selectable streaming detectors including DDM, DualADWIN, EDDM, FHDDM, and HDDM with configurable confidence thresholds.
* **Statistical Warning & Drift Bands**: Displays detector thresholds, including River's DDM bounds ($p_{\min} + 2s$ warning threshold and $p_{\min} + 3s$ drift alarm threshold) and ADWIN adaptive Hoeffding bounds.
* **Onset & Duration Localization**: Renders CUSUM lookback change-point markers identifying where error acceleration initiated (`drift_start_index`) versus where the alarm was raised, with adaptive lookback window calibration bounded by detector width.

### Tab 3: Prototype Analysis
* **Window Memory Timeline**: Displays archived window representations throughout the stream lifetime.
* **Pairwise Distance Heatmaps**: Visualizes similarity matrices across all historical windows using minimal prototype distance, mean distance, or explainer tree distance.
* **HDBSCAN Regime Clustering**: Color-coded concept regime timeline grouping re-emerging historical distributions under consistent cluster identifiers.

### Tab 4: Data Comparison
* **Window Comparison**: Feature-versus-target plots (violin, box or scatter) of the Before and After windows, sample counts and class balance of both windows.
* **Descriptive Statistics**: Class-wise mean, median and standard deviation of every feature in both windows.

### Tab 5: Statistical Tests
* **Two-Sample Tests and Distances**: Kolmogorov-Smirnov and Anderson-Darling tests and Wasserstein and Jensen-Shannon distances for every feature within every class, with configurable significance level $\alpha$ and thresholds.
* **Results by Test**: Criterion and share of flagged feature-class pairs per test. Detecting drift is left to the Drift Detection tab.
* **Feature Table**: p-values, KS statistic and distances per feature and class, with flagged pairs highlighted.

### Tab 6: Clustering
Explains *what* changed between the windows; detecting *whether* and *when* drift occurs is left to the Drift Detection tab.

* **What Changed**: One row per cluster, grouped by class: whether it disappeared, appeared, moved, changed its statistics, spread or share of the class; its size and share of the class in both windows; and the key features (the largest changes in standard deviations for tracked clusters, the position relative to the class for appeared and disappeared ones).
* **Clusters Before and After**: Clusters of every class in both windows (2D, or the first two principal components).
* **Centroid Shifts and Feature Changes**: Centroid displacement paths next to a feature × cluster heatmap of the change of the mean, median or standard deviation.
* **Details**: Cluster sizes and spread, the statistics of every feature per cluster, centroids, and all clusters of both windows together.
* **Configuration**: Range of the number of clusters, reference or independent (legacy) cluster matching, and optional size-aware significance tests per cluster.

### Tab 7: Feature Importance
* **Comparative Attribution Charts**: Bar plots contrasting feature attributions under Covariate Shift ($P(X)$) versus Real Concept Drift ($P(Y \mid X)$).
* **Method Selection**: Toggle between Permutation Feature Importance (PFI) and SHAP (TreeExplainer / KernelExplainer).
* **Conformal Selective Abstention**: Interactive slider controlling the significance parameter $\epsilon$ for selective discriminator prediction, displaying the abstention fraction and isolated drift attributions.

### Tab 8: Decision Boundary
* **2D Latent Projection**: Renders interactive decision surfaces generated via Self-Supervised Neighbor Projection (SSNP).
* **Supervised Decision Boundary Maps (SDBM)**: Displays side-by-side decision landscapes comparing the pre-drift reference classifier $f_{\text{pre}}$ with the post-drift detection classifier $f_{\text{post}}$.
* **Disagreement Surface & Tree Rules**: Visualizes the geometric region of disagreement and outputs human-readable surrogate decision tree rules bounding the drift zone.

---

## Interactive Dataset Stitcher

The dashboard features a built-in **Dataset Stitcher** dialog implementing the semi-synthetic concept drift protocol (*Shaker & Hüllermeier, 2015*):

1. **Source Dataset Selection**: Select two distinct datasets representing initial concept $S_1$ and subsequent concept $S_2$ (e.g. Red vs White Wine Quality).
2. **Distribution Alignment**: Select statistical alignment strategies (Wasserstein distance with optimal Hungarian bipartite assignment, manual column mapping, or shared PCA latent subspace).
3. **Transition Schedule**: Configure the transition type:
   * *Abrupt*: Instantaneous switch at sample $t_0$.
   * *Gradual*: Sigmoidal Bernoulli sampling over transition width $W$.
   * *Incremental*: Nearest-neighbor linear interpolation between concepts.
   * *Recurring*: Harmonic periodic oscillation between $S_1$ and $S_2$.
4. **Live Stream Preview & Registration**: Preview the stitched stream's transition curve, inspect ground-truth change-point markers, and register the dataset directly into active session memory.
