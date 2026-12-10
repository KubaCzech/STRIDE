# Gallery

Figures of every layer, each with the code that draws it. The setup of a section runs once; the line above a figure
then makes that figure. Figures are returned and never shown: call `fig.savefig(...)`, or `fig.show()` for the
interactive ones.

!!! note "This page is generated"
    `scripts/generate_gallery.py` writes this page and its images by running the code shown here. Change the script,
    not the page.

## The stream

`stride.plotting` draws a stream and its two windows before any method runs. The stream is SEA with a change of the concept at sample 1000.

```python
from stride.datasets import SeaDriftDataset
from stride.plotting import (
    plot_class_distribution,
    plot_class_share_over_time,
    plot_feature_over_time,
    plot_feature_space,
    plot_feature_target_relationship,
)

X, y = SeaDriftDataset().generate(n_samples_before=1000, n_samples_after=1000, drift_width=50, random_seed=42)
X_before, y_before = X.iloc[:1000], y.iloc[:1000]
X_after, y_after = X.iloc[1000:], y.iloc[1000:]
```

### Feature space

```python
fig = plot_feature_space(X_before, y_before, X_after, y_after)
```

![Feature space](assets/gallery/stream_feature_space.png)

### Class distribution

```python
fig = plot_class_distribution(y_before, y_after)
```

![Class distribution](assets/gallery/stream_class_distribution.png)

### Features by class

```python
fig = plot_feature_target_relationship(X_before, y_before, X_after, y_after)
```

![Features by class](assets/gallery/stream_feature_target.png)

### Class shares along the stream

```python
fig = plot_class_share_over_time(y, change_points=[1000])
```

![Class shares along the stream](assets/gallery/stream_class_share.png)

### A feature along the stream

A level shift of the class-wise mean at a change point is drift of $P(X \mid Y)$.

```python
fig = plot_feature_over_time(X.iloc[:, 0], y, change_points=[1000])
```

![A feature along the stream](assets/gallery/stream_feature_over_time.png)

## Data layer: distributions and tests

`stride.stats` compares the distribution of every feature within every class between the two windows. The stream is a rotating hyperplane with five features, two of which drift.

```python
from stride.datasets import HyperplaneDriftDataset
from stride.stats import (
    DescriptiveStatisticsDetector,
    StatisticalTestsDetector,
    plot_boxplot,
    plot_ecdf,
    plot_kde,
    plot_statistic_shift_heatmap,
    plot_test_heatmap,
)

X, y = HyperplaneDriftDataset().generate(
    n_samples_before=1000, n_samples_after=1000, n_features=5, n_drift_features=2, drift_width=50, random_seed=42
)
X_before, y_before = X.iloc[:1000], y.iloc[:1000]
X_after, y_after = X.iloc[1000:], y.iloc[1000:]
tests = StatisticalTestsDetector().detect(X_before, y_before, X_after, y_after)
statistics = DescriptiveStatisticsDetector().detect(X_before, y_before, X_after, y_after)
```

### Result of a test per class and feature

```python
fig = plot_test_heatmap(tests, "kolmogorov_smirnov")
```

![Result of a test per class and feature](assets/gallery/stats_test_heatmap.png)

### Change of a statistic per class and feature

```python
fig = plot_statistic_shift_heatmap(statistics, statistic="mean")
```

![Change of a statistic per class and feature](assets/gallery/stats_statistic_shift.png)

### Densities

```python
fig = plot_kde(X_before.iloc[:, :3], y_before, X_after.iloc[:, :3], y_after)
```

![Densities](assets/gallery/stats_kde.png)

### Empirical distribution functions

```python
fig = plot_ecdf(X_before.iloc[:, :3], y_before, X_after.iloc[:, :3], y_after)
```

![Empirical distribution functions](assets/gallery/stats_ecdf.png)

### Box plots

```python
fig = plot_boxplot(X_before.iloc[:, :3], y_before, X_after.iloc[:, :3], y_after)
```

![Box plots](assets/gallery/stats_boxplot.png)

## Data layer: clusters

`stride.clustering` finds the clusters of every class in both windows and reports which appeared, disappeared or moved. The stream is made of radial basis functions whose centroids move.

```python
from stride.clustering import ClusterDriftDetector, plot_clustering_heatmap, plot_permutation_histogram
from stride.datasets import RBFDriftDataset

X, y = RBFDriftDataset().generate(n_samples_before=1000, n_samples_after=1000, random_seed=42)
X_before, y_before = X.iloc[:1000], y.iloc[:1000]
X_after, y_after = X.iloc[1000:], y.iloc[1000:]
detector = ClusterDriftDetector(k_init=2, k_max=8, n_permutations=50, random_state=42)
result = detector.detect(X_before, y_before, X_after, y_after)
explanation = detector.explain(X_before, y_before, X_after, y_after)
```

### Fate of the clusters of every class

```python
fig = explanation.plot("changes")
```

![Fate of the clusters of every class](assets/gallery/clustering_changes.png)

### Clusters before and after

```python
fig = explanation.plot("clusters")
```

![Clusters before and after](assets/gallery/clustering_clusters.png)

### Which measure flags which class

```python
fig = plot_clustering_heatmap(result)
```

![Which measure flags which class](assets/gallery/clustering_heatmap.png)

### Observed strength against random re-splits

```python
fig = plot_permutation_histogram(result)
```

![Observed strength against random re-splits](assets/gallery/clustering_permutation.png)

## Model layer: error rate

`stride.drift` feeds the errors of a model to a detector and describes every drift by its onset, its detection and its end. The figure is interactive (Plotly).

```python
import numpy as np
from river import drift

from stride.drift import ErrorRateDriftDescriptor, plot_drift_detection, rolling_error_rate

rng = np.random.default_rng(42)
errors = np.array([int(rng.random() < (0.05 if step < 500 else 0.35)) for step in range(1000)])
descriptor = ErrorRateDriftDescriptor(detector=drift.binary.DDM(), rate_calculation_sample_size=100)
descriptor.process(errors)
```

### Error rate with the detected drift

```python
fig = plot_drift_detection(descriptor.describe_all(), rolling_error_rate(errors, 100), 100)
```

<iframe src="../assets/gallery/drift_detection.html" title="Error rate with the detected drift" width="100%" height="520" frameborder="0"></iframe>

## Explanation layer: decision boundary

`stride.boundary` trains one classifier per window and compares their decision boundaries. The stream is a hyperplane in two dimensions, so the map needs no projection.

```python
from stride.boundary import DecisionBoundaryExplainer
from stride.datasets import HyperplaneDriftDataset
from stride.models import MLPModel

X, y = HyperplaneDriftDataset().generate(
    n_samples_before=1000, n_samples_after=1000, n_features=2, n_drift_features=2, drift_width=50, random_seed=42
)
X_before, y_before = X.iloc[:1000], y.iloc[:1000]
X_after, y_after = X.iloc[1000:], y.iloc[1000:]
explainer = DecisionBoundaryExplainer(model=MLPModel(), grid_size=200, random_state=42)
explanation = explainer.explain(X_before, y_before, X_after, y_after)
```

### Boundaries before and after

```python
fig = explanation.plot("boundaries")
```

![Boundaries before and after](assets/gallery/boundary_boundaries.png)

### Where the prediction changed

```python
fig = explanation.plot("drift_map")
```

![Where the prediction changed](assets/gallery/boundary_drift_map.png)

## Explanation layer: feature importance

`stride.importance` ranks the features by how much they tell the two windows apart, and compares the importance of every feature for the classifiers of the two windows.

```python
from stride.datasets import SeaDriftDataset
from stride.importance import FeatureImportanceExplainer
from stride.models import RandomForestModel

X, y = SeaDriftDataset().generate(n_samples_before=1000, n_samples_after=1000, drift_width=50, random_seed=42)
X_before, y_before = X.iloc[:1000], y.iloc[:1000]
X_after, y_after = X.iloc[1000:], y.iloc[1000:]
explainer = FeatureImportanceExplainer(
    method="permutation", model=RandomForestModel(random_state=42), include_target=True, random_state=42
)
explanation = explainer.explain(X_before, y_before, X_after, y_after)
```

### Features that tell the windows apart

```python
fig = explanation.plot("drift_importance", plot_type="bar")
```

![Features that tell the windows apart](assets/gallery/importance_drift.png)

### Importance for the classifier, before and after

```python
fig = explanation.plot("predictive_importance", plot_type="box")
```

![Importance for the classifier, before and after](assets/gallery/importance_predictive.png)

## Explanation layer: recurring concepts

`stride.recurrence` describes every window of a stream by prototypes and groups the windows into concepts. The stream holds concept A, then B, then A again.

```python
import numpy as np
import pandas as pd

from stride.recurrence import RecurringConceptAnalyzer, plot_prototype_counts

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

explanation = RecurringConceptAnalyzer(window_size=WINDOW, measure="centroid_displacement").explain(X, y)
storage = explanation.details["storage"]
```

### Distances between the windows

```python
fig = explanation.plot("distance_matrix")
```

![Distances between the windows](assets/gallery/recurrence_distance_matrix.png)

### Concept of every window

```python
fig = explanation.plot("timeline")
```

<iframe src="../assets/gallery/recurrence_timeline.html" title="Concept of every window" width="100%" height="520" frameborder="0"></iframe>

### Prototypes of three windows

```python
fig = explanation.plot("prototypes", windows=[2, 6, 10])
```

![Prototypes of three windows](assets/gallery/recurrence_prototypes.png)

### Number of prototypes per window

```python
fig = plot_prototype_counts(storage)
```

![Number of prototypes per window](assets/gallery/recurrence_prototype_counts.png)
