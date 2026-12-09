# xAI: Decision Boundary Analysis

The `stride.xai.boundary` subpackage provides tools for projecting high-dimensional feature spaces into 2D manifolds, rendering Supervised Decision Boundary Maps (SDBM), and characterizing boundary shifts using surrogate disagreement decision trees.

---

## Overview

Boundary analysis tracks geometric deformations in classifier decision frontiers between reference and detection windows. It uses Self-Supervised Neighbor Projection (SSNP) for bi-directional dimensionality reduction and samples continuous latent grids to detect regions where models disagree.

```python
from stride.xai.boundary import DecisionBoundaryExplainer

explanation = DecisionBoundaryExplainer(grid_size=200).explain(X_before, y_before, X_after, y_after)
explanation.to_frame("rules")
fig = explanation.plot("boundaries")
```

### Key Components

| Class / Function | Description |
| :--- | :--- |
| `DecisionBoundaryExplainer` | Explanation-layer analyzer for two windows: scales and projects the windows, fits one classifier per window, builds the two decision maps and the rules of their disagreement. |
| `DecisionMap` | Decision map of one window: the fitted classifier, the samples in the plane, the predicted labels and confidences on the grid. |
| `compute_disagreement_analysis` | Measures how often two classifiers disagree and fits the tree behind the rules; returns a `DisagreementAnalysis`. |
| `disagreement_rules` | Turns the leaves of a disagreement tree into the table of rules (`RULE_COLUMNS`). |
| `SSNP` | Neural projection $\mathbb{R}^D \leftrightarrow \mathbb{R}^2$ with an inverse (requires `tensorflow>=2.18`). |
| `IdentityProjector` | Stands in for the projection when the data have two features. |
| `plot_decision_boundary`, `plot_categorical_drift_map` | The two figures of an explanation. |

---

## API Specification

::: stride.xai.boundary

::: stride.xai.boundary.analysis

::: stride.xai.boundary.disagreement

::: stride.xai.boundary.visualization
