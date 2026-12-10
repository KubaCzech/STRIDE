# Recurring Concepts & Memory

The `stride.recurrence` subpackage provides tools for archiving stream window representations, computing pairwise structural distance matrices, and discovering recurring concept regimes using HDBSCAN density clustering.

---

## Overview

Recurring concept detection addresses streams that alternate between distinct recurring distributions over time. By maintaining prototype vectors per window and clustering distance matrices with HDBSCAN, STRIDE recognizes when a previously seen concept re-emerges.

```python
from stride.recurrence import RecurringConceptAnalyzer

explanation = RecurringConceptAnalyzer(window_size=250).explain(X, y)  # a stream of 2000 samples: 8 windows
explanation.to_frame("windows")
```

### Key Components

| Class / Function | Description |
| :--- | :--- |
| `RecurringConceptAnalyzer` | Explanation-layer analyzer for a stream cut into windows: prototypes per window, distances between the windows, concepts as clusters of windows, and the places where a concept changes or returns. |
| `FullWindowStorage` | Keeps every window with its prototypes and compares windows: two windows, one against all, or the whole distance matrix. |
| `create_prototypes_for_stream`, `prepare_dataset_from_generator` | Train an online forest window by window and select the prototypes of every window; cut a stream into windows in the format of river. |
| `cluster_windows`, `get_drift_from_clusters` | Cluster a distance matrix with HDBSCAN into concepts; find the windows at which the concept changes. |
| `threshold_test`, `clustered_labels_accuracy` | Evaluate distances and clusters against known concepts. |
| `plot_distance_matrix`, `plot_cluster_timeline`, `plot_prototype_comparison`, `plot_distance_to_all_windows` | Figures of the distances, the concepts over time and the prototypes. |
| `describe_window` | Text report of the prototypes of one window. |

---

## API Specification

::: stride.recurrence

::: stride.recurrence.analysis

::: stride.recurrence.full_window_storage

::: stride.recurrence.methods

::: stride.recurrence.summary

::: stride.recurrence.visualization
