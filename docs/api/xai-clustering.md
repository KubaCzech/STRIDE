# xAI: Clustering Dynamics

The `stride.xai.clustering` subpackage discovers class-conditional sub-populations with X-means, tracks them between two stream windows, and decides on drift with a permutation test.

---

## Overview

Clustering dynamics track multimodal feature deformations and density shifts across sliding stream windows. Clusters are discovered within each class with BIC-based X-means splitting; the detection window is assigned to the reference clusters, so STRIDE identifies cluster displacement, birth, and extinction on a common partition. See the [user guide](../user-guide/clustering-dynamics.md) for the method.

```python
from stride.xai.clustering import (
    ClusterDriftDetector,
    assign_to_reference,
    cluster_statistics,
    run_xmeans,
)

detector = ClusterDriftDetector(k_max=8)
result = detector.detect(X_before, y_before, X_after, y_after)  # DetectionResult
explanation = detector.explain(X_before, y_before, X_after, y_after)  # Explanation, no permutation test
```

### Key Components

| Class / Function | Description |
| :--- | :--- |
| `ClusterDriftDetector` | Analyzer of the data and explanation layers: per-class X-means, cluster tracking, the four drift criteria, drift strength and permutation test. `detect` returns a `DetectionResult`, `explain` an `Explanation`. |
| `run_xmeans` | Executes X-means clustering with dynamic $K \in [k_{\text{init}}, k_{\max}]$ selection via BIC; optional restarts keep the best BIC. |
| `bic_score` | BIC of a hard clustering under the spherical Gaussian model of Pelleg & Moore. |
| `assign_to_reference` | Assigns a new window to reference clusters and detects appeared and disappeared clusters. |
| `map_new_clusters_to_old` | Minimum-weight bipartite matching between two sets of centroids (Kuhn-Munkres), used by `matching="independent"`. |
| `merge_clusters` | Combines per-class cluster results into globally unique cluster IDs. |
| `cluster_statistics` | Mean, median and standard deviation per cluster and feature in both windows, and their change, as one table. |
| `calculate_shift_significance` | Two-sample test statistics for centroid, statistic and dispersion changes, scaled by cluster size. |

### Visualization

All plots return a `matplotlib.figure.Figure` and never call `plt.show()`.

| Function | Description |
| :--- | :--- |
| `plot_drift_clustered` | Both windows side by side, samples coloured by cluster. |
| `plot_clusters_by_class` | One row per class: clusters of the class before and after the change on shared axes; `classes` selects the classes to plot. |
| `plot_centers_shift` | Cluster centroids before and after the change, joined by arrows. |
| `plot_cluster_changes_by_class` | One panel per class with both windows overlaid and the fate of each cluster (tracked with its centroid shift, disappeared, appeared); readable with many clusters. |
| `plot_clustering_heatmap` | Cluster × feature statistics that exceed the threshold; takes the result of the detector. |
| `plot_feature_shift_heatmap` | Signed change of a per-cluster statistic for every feature and tracked cluster; takes the result of the detector. |
| `plot_permutation_tests` | Observed drift strength of several detections against their permutation distributions. |
| `plot_cluster_fate` | Number of tracked, disappeared and appeared clusters of several detections. |

```python
from stride.xai.clustering import plot_cluster_fate, plot_permutation_tests

results = {"T1": result_t1, "control": result_control}  # results of detect()
fig = plot_permutation_tests(results)
fig = plot_cluster_fate(results)
```

The figures of one comparison are also available from its explanation: `detector.explanation_.plot("changes")`, `"clusters"`, `"centroids"` and `"feature_shifts"`.

---

## API Specification

::: stride.xai.clustering
