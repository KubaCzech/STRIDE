# Recurring Concepts & Prototypes

Streaming environments frequently exhibit recurring concepts where previously encountered distributions re-emerge after an inactive period (such as seasonal consumer behavior or macroeconomic regimes). STRIDE provides prototype-based concept memory to recognize historical states and avoid redundant retraining.

---

## Overview

When standard streaming detectors encounter concept drift, common practice is to discard the current model and train a replacement from scratch on incoming data. In recurring drift scenarios, this causes significant drawbacks:

1. **High Sample Complexity**: The model suffers elevated error rates during the cold-start retraining window.
2. **Historical Forgetting**: Knowledge acquired from prior occurrences of the concept is lost.

STRIDE introduces prototype-based concept memory that stores compact structural representations of stream windows and groups them into historical concept regimes using density clustering.

---

## How the analysis works

```mermaid
flowchart TD
    Stream["Stream cut into windows\n(W_0, W_1, ..., W_T)"] --> Forest["Online random forest\nlearns window after window"]
    Forest --> Protos["A-PETE prototypes\nof every window"]
    Protos --> Dist["Distance between the prototypes\nof every pair of windows"]
    Dist --> Cluster["HDBSCAN on the distance matrix"]
    Cluster --> Concepts["Concept of every window\n(0, 1, 2, ...; -1: none)"]
    Concepts --> Recurrence["Where the concept changes\nand where an earlier one returns"]
```

### 1. Prototypes of a window

Comparing the raw samples of every pair of windows is expensive and noisy. Instead, every window is summarised by its **prototypes**: a few of its own samples per class that represent the class best. They are selected with A-PETE on an online random forest (`river.forest.ARFClassifier`) that has learned the stream up to and including that window, so "represents best" means: as the forest partitions the feature space at that moment. The selection stops when one more prototype improves the coverage by less than `alpha`.

### 2. Distance between two windows

The prototypes of two windows are compared with one of three distances (`measure`):

| `measure` | Meaning |
| :--- | :--- |
| `"centroid_displacement"` | Mean displacement of the class centroids of the prototypes. Fast; the default. |
| `"minimal_distance"` | Mean distance from a prototype to the nearest prototype of the other window. |
| `"prototype_reassignment_impact"` | How much the accuracy of predicting a sample by its nearest prototype changes when a prototype of one window is added to those of the other, in both directions. Slower. |

With `strategy="class"` the first two are computed per class and averaged.

### 3. Concepts as clusters of windows

The matrix of the distances between all pairs of windows is clustered with **HDBSCAN** (*Campello et al., 2013*). The number of concepts is not given in advance; a window that fits no cluster, typically one in which the concept is changing, gets the label `-1`. With `fix_outliers=True` a window between two windows of the same concept joins that concept. `median_filter_width` smooths the matrix before clustering.

A **drift** is a window whose concept differs from the concept before it. The concept that starts there is **recurring** when it was seen earlier in the stream.

---

## Python API Usage

```python
import numpy as np
import pandas as pd

from stride.recurrence import RecurringConceptAnalyzer

# A stream of 12 windows with two classes. The classes lie elsewhere in concept B
# than in concept A, and the stream goes from A to B and back to A.
WINDOW = 200
rng = np.random.default_rng(0)
centres = {"A": np.array([[0.0, 0.0], [3.0, 3.0]]), "B": np.array([[6.0, -3.0], [9.0, 0.0]])}
features, labels = [], []
for concept in "AAAABBBBAAAA":
    window_labels = rng.integers(0, 2, WINDOW)
    features.append(centres[concept][window_labels] + rng.normal(0, 0.5, (WINDOW, 2)))
    labels.append(window_labels)
X = pd.DataFrame(np.vstack(features), columns=["f0", "f1"])
y = pd.Series(np.concatenate(labels))

analyzer = RecurringConceptAnalyzer(window_size=WINDOW, measure="centroid_displacement")
explanation = analyzer.explain(X, y)

print(explanation.to_frame("windows"))
print(explanation.to_frame("concepts"))
print("Concept changes at the windows:", explanation.details["drift_windows"])
print("that is at the samples:        ", explanation.details["drift_positions"])
```

`explain(X, y)` takes the whole stream in the order of arrival and cuts it into windows of `window_size` samples; samples at the end that do not fill a window are left out. The stream needs at least `min_cluster_size` windows.

### Results

The explanation holds three tables:

| Table | One row per | Columns |
| :--- | :--- | :--- |
| `windows` | window | `window`, `start` and `end` (positions of its samples in the stream, `end` not included), `concept`, `n_prototypes`, `drift`, `recurring` |
| `concepts` | concept | `concept`, `n_windows`, `occurrences` (separate stretches of the stream), `first_window`, `last_window`, `recurring` |
| `distances` | pair of windows | the distance matrix, with the window numbers as index and columns |

and, under `explanation.details`, `labels` (the concept of every window), `drift_windows` and `drift_positions`, the trained `model`, and `storage`: a `FullWindowStorage` with the samples and the prototypes of every window.

```python
storage = explanation.details["storage"]

# The prototypes of window 0: per class a list of samples (feature name -> value)
for label, prototypes in storage.prototypes[0].items():
    print(label, len(prototypes), "prototypes")
```

### Figures

```python
fig = explanation.plot("distance_matrix")  # heatmap of the distances, drifts marked
fig = explanation.plot("prototypes", windows=[2, 6, 10])  # prototypes of the chosen windows
fig = explanation.plot("timeline")  # concept of every window (Plotly)
```

### Interpreting the result

* **Windows of one concept** have small distances to each other and form a dark block on the heatmap. A second block of the same concept later in the stream, off the diagonal, is a recurrence.
* **`recurring` in the `windows` table** marks the window at which an earlier concept returns. A model saved when that concept was last active can be reused there instead of training a new one.
* **Concept `-1`** is no concept: the window fits none of the clusters. A stream in which most windows are `-1` has too few windows per concept (`min_cluster_size`) or windows that are too short for stable prototypes.

---

## Configuration

| Parameter | Default | Meaning |
| :--- | :--- | :--- |
| `window_size` | `1000` | Samples per window. |
| `model` | `None` | Unfitted online random forest of river; a fresh copy is trained at every call. By default `ARFClassifier(seed=random_state)`. |
| `measure` | `"centroid_displacement"` | Distance between the prototypes of two windows (see above). |
| `strategy` | `"total"` | `"class"` computes the distance per class and averages. |
| `alpha` | `0.01` | Stopping threshold of the prototype selection. |
| `fallback_alpha` | `0.05` | Threshold of a second selection for a class that got fewer than three prototypes. |
| `min_cluster_size` | `3` | Smallest number of windows that form a concept. |
| `fix_outliers` | `True` | A window between two windows of one concept joins it. |
| `median_filter_width` | `1` | Median filter on the distance matrix before clustering (odd; 1 is none). |
| `random_state` | `42` | Seed of the default model. |

---

## The steps on their own

The analyzer is a composition of public functions, which can be used separately, for example to cluster the same prototypes again with another distance without training the forest a second time:

```python
from stride.recurrence import cluster_windows, get_drift_from_clusters

distances = storage.compute_distance_matrix(measure="minimal_distance")
labels = cluster_windows(distances, fix_outliers=True)
print("Concept of every window:", labels.tolist())
print("Concept changes at:     ", get_drift_from_clusters(labels))

# One window against another, and against all
print(storage.compare_two_windows(0, 5, measure="centroid_displacement"))
print(storage.compare_window_to_all(0).round(3).tolist())
```

`prepare_dataset_from_generator` cuts a stream into windows in the format of river and `create_prototypes_for_stream` fills a `FullWindowStorage` with the prototypes of every window; `threshold_test` and `clustered_labels_accuracy` evaluate distances and clusters against known concepts.

Both long steps report their progress when called with `verbose=True`. The messages go through `logging`, at level `INFO`, to loggers below `stride.recurrence`; they appear once the application configures logging:

```python
import logging

logging.basicConfig(level=logging.INFO)
distances = storage.compute_distance_matrix(verbose=True)
```
