# Decision Boundary Analysis

Concept drift frequently manifests as spatial deformations in the decision boundary separating classes. STRIDE projects high-dimensional data streams into an interpretable 2D landscape and characterizes boundary shifts using neural projections and surrogate disagreement trees.

---

## Overview

Real concept drift modifies the posterior distribution $P(Y \mid X)$, which shifts or deforms the optimal separating hyperplane between classes. When monitoring streaming classifiers, visual inspection of decision boundaries reveals:

* Whether boundaries rotated, translated, or expanded.
* Which classes suffered the greatest boundary contraction.
* The specific regions of feature space where the pre-drift model $f_{\text{pre}}$ and post-drift model $f_{\text{post}}$ disagree.

However, in high-dimensional feature spaces ($D > 2$), decision surfaces cannot be plotted directly.

---

## The Dimensionality Challenge and SSNP

Standard dimensionality reduction methods (such as PCA, t-SNE, or UMAP) project data points from $\mathbb{R}^D \to \mathbb{R}^2$, but they do not provide a continuous, differentiable **inverse mapping** from the 2D projection back to the original feature space ($\mathbb{R}^2 \to \mathbb{R}^D$).

Without an inverse mapping, one cannot evaluate a trained high-dimensional classifier across a regular 2D visualization grid to reconstruct decision surfaces.

STRIDE solves this using **Self-Supervised Neighbor Projection (SSNP)** (*Espadoto et al., 2020*), a bi-directional neural network architecture:

1. **Encoder ($p_\theta: \mathbb{R}^D \to \mathbb{R}^2$)**: Projects high-dimensional feature instances into the 2D plane.
2. **Decoder ($q_\phi: \mathbb{R}^2 \to \mathbb{R}^D$)**: Reconstructs high-dimensional synthetic feature vectors from arbitrary 2D grid coordinates.

```mermaid
flowchart LR
    X["High-Dim Space\n(x in R^D)"] -->|Encoder p_theta| Z["2D Latent Plane\n(z in R^2)"]
    Z -->|Decoder q_phi| X_rec["Reconstructed Space\n(x_hat in R^D)"]
    Grid["Uniform 2D Grid\n(G in [-1, 1]^2)"] -->|Decoder q_phi| Grid_HD["Synthetic Samples\nin R^D"]
    Grid_HD --> Model["Classifiers\n(f_pre, f_post)"]
    Model --> Map["2D Decision Boundary Map\n& Disagreement Surface"]
```

### Loss Formulation

SSNP trains both networks jointly by minimizing a composite objective:

$$\mathcal{L}(\theta, \phi) = \mathcal{L}_{\text{recon}} + \lambda_{\text{nbr}} \mathcal{L}_{\text{nbr}}$$

* **Reconstruction Loss**: Enforces cycle consistency so that projected points retain their feature attributes upon decoding:
  $$\mathcal{L}_{\text{recon}} = \frac{1}{N} \sum_{i=1}^N \left\| x_i - q_\phi(p_\theta(x_i)) \right\|_2^2$$
* **Neighbor Distance Loss**: Preserves pairwise distances among local $k$-nearest neighbors:
  $$\mathcal{L}_{\text{nbr}} = \sum_{i=1}^N \sum_{j \in \mathcal{N}_k(i)} \left( \left\| p_\theta(x_i) - p_\theta(x_j) \right\|_2 - d(x_i, x_j) \right)^2$$

STRIDE trains one SSNP projection on the reference and detection windows together, and both decision maps use it, so the two maps share the same 2D coordinates. A projection trained on the reference window alone decodes only reference-like points: when drift moves the data, the post-drift map then shows the projection's error more than the post-drift classifier.

Once trained, STRIDE generates a regular $M \times M$ grid in $[-1, 1]^2$, decodes all grid coordinates back to $\mathbb{R}^D$ via $q_\phi$, and queries the pre-drift and post-drift classifiers to generate Supervised Decision Boundary Maps (SDBM).

---

## Disagreement Analysis & Decision Rules

To translate visual boundary differences into human-readable explanations, STRIDE evaluates predictions across the decoded grid points and identifies the **disagreement region**:

$$\mathcal{D} = \left\{ x \in \mathbb{R}^D : f_{\text{pre}}(x) \neq f_{\text{post}}(x) \right\}$$

STRIDE fits a shallow, interpretable **Disagreement Decision Tree** to classify whether points fall into $\mathcal{D}$:

$$y_{\text{disagree}} = \mathbb{I}\left( f_{\text{pre}}(x) \neq f_{\text{post}}(x) \right)$$

Extracting the decision paths from this tree yields explicit bounding-box rules describing where the classifiers diverge (for example: `Feature 1 > 0.45 AND Feature 3 <= -0.12`).

---

## Python API Usage

The whole analysis is one call of `DecisionBoundaryExplainer.explain`. The parameters go into the constructor and the two windows into the method, as for every analyzer of STRIDE:

```python
from stride.datasets import HyperplaneDriftDataset
from stride.models import MLPModel
from stride.xai.boundary import DecisionBoundaryExplainer

# 1. A rotating hyperplane with six features
dataset = HyperplaneDriftDataset()
X, y = dataset.generate(
    n_samples_before=1000,
    n_samples_after=1000,
    n_features=6,
    n_drift_features=2,
    drift_width=50,
    random_seed=42,
)

X_ref, y_ref = X.iloc[:1000], y.iloc[:1000]
X_det, y_det = X.iloc[1000:], y.iloc[1000:]

# 2. Configure the explainer: the classifier, the resolution of the maps, the projection
explainer = DecisionBoundaryExplainer(model=MLPModel(), grid_size=200, ssnp_epochs=15, random_state=42)

# 3. Compare the two windows
explanation = explainer.explain(X_ref, y_ref, X_det, y_det)

rate = explanation.details["disagreement_rate"]
print(f"Share of samples where the two boundaries disagree: {rate:.2%}")

# The rules of the disagreement tree: the regions where the boundary moved
rules = explanation.to_frame("rules")
print(rules[["rule", "region", "confidence", "coverage"]].head(3).to_string())
```

The classifier is given as an unfitted instance. The explainer copies it for each window, so the object you pass stays unfitted and one explainer can be reused for any number of window pairs. Data with exactly two features are not projected: the maps are drawn on the two features themselves and TensorFlow is not needed.

### Results

`explain` returns an [`Explanation`](../api/base.md). Its table `rules` has one row per region of disagreement:

| Column | Meaning |
| :--- | :--- |
| `rule` | Label of the rule; `Rule 1` covers the most samples. |
| `region` | The box in the feature space, in the original units of the features. |
| `confidence` | Share of disagreement inside the box, with agreement and disagreement weighted equally. |
| `samples` | Number of samples of the detection window inside the box. |
| `coverage` | Those samples as a share of the detection window. |
| `area` | Share of the decision map that the box covers. |
| `leaf` | Identifier of the leaf of the disagreement tree. |

The table is empty when the classifiers agree on every sample of the detection window. `explanation.details` holds the rest:

| Key | Content |
| :--- | :--- |
| `disagreement_rate` | Share of the detection window on which the two classifiers give different labels. |
| `map_before`, `map_after` | A `DecisionMap` per window: the fitted `model`, the samples in the plane (`X_2d`, `y`), the predicted `labels` and the `confidence` on the grid, and the `bounds` of the grid. |
| `rule_map` | Number of the rule of every grid point of the detection window, 0 where the classifiers agree. |
| `tree` | The fitted disagreement tree, or `None` without disagreement. |
| `scaler`, `projector` | The fitted `MinMaxScaler` and the projection (`SSNP`, or `IdentityProjector` for two features). |
| `projected`, `axis_labels` | Whether the plane is a projection, and the names of its two axes. |
| `feature_names`, `classes` | Names of the features and the labels found in the windows. |

### Visualization

The explanation draws its two figures on request:

```python
# The decision maps of both windows in the shared plane
fig = explanation.plot("boundaries", title="Hyperplane: decision boundary before and after")
fig.savefig("boundary_shift.png", dpi=300, bbox_inches="tight")

# The regions of the rules, one colour per rule
fig_map = explanation.plot("drift_map")
```

The same figures are available as the functions `plot_decision_boundary(explanation)` and `plot_categorical_drift_map(explanation)` of `stride.xai.boundary`.

---

## Configuration Reference

| Parameter | Type | Default | Description |
| :--- | :--- | :--- | :--- |
| `model` | classifier instance | `MLPModel()` | Unfitted classifier with `fit`, `predict` and `predict_proba`; copied for each window. |
| `grid_size` | `int` | `300` | Number of grid points along each axis of the plane. |
| `ssnp_epochs` | `int` | `10` | Largest number of training epochs of the SSNP projection. Unused for two features. |
| `ssnp_patience` | `int` | `5` | Epochs without improvement after which the training of the projection stops. |
| `random_state` | `int \| None` | `42` | Seed of the projection and of the disagreement tree. The classifier keeps its own seed. |

For more than two features the seed is also given to the global random generators of Python, NumPy and TensorFlow, because the projection is reproducible only then.
