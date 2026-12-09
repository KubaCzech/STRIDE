# Feature Importance Attribution

Feature attribution in STRIDE identifies which input dimensions drove observed distribution shifts and determines whether changes reflect covariate shift ($P(X)$) or real concept drift ($P(Y \mid X)$).

---

## Overview

When machine learning pipelines experience degradation, identifying the specific features responsible for performance collapse is essential for model diagnosis and remediation. 

Standard explainability methods (such as SHAP or Permutation Feature Importance) applied to the primary task classifier describe how features contribute to the current classification decision. However, they cannot directly explain the **temporal transition** between the baseline regime and the drifted state.

STRIDE introduces a **temporal discriminator** paradigm to quantify feature contributions to distribution divergence.

---

## The Temporal Discriminator Paradigm

To quantify how features changed between the reference window $W_{\text{ref}}$ ($t=0$) and the detection window $W_{\text{det}}$ ($t=1$), STRIDE trains an auxiliary binary classifier $g(Z)$:

$$\min_{g} \frac{1}{|W_{\text{ref}}| + |W_{\text{det}}|} \sum_{i} \ell\left( g(z_i), t_i \right)$$

where $t_i = 0$ for instances from $W_{\text{ref}}$ and $t_i = 1$ for instances from $W_{\text{det}}$.

By computing feature importance over the trained discriminator $g$, STRIDE identifies which features provide the strongest signal distinguishing the two time periods.

### Disentangling $P(X)$ from $P(Y \mid X)$

STRIDE controls what the discriminator learns by modifying the input representation $Z$:

```mermaid
flowchart TD
    subgraph DataDrift ["Covariate Shift Analysis P(X)"]
        In1["Input: Z = X\n(Features only)"] --> D1["Discriminator g(X)\nPredicts Window (0 vs 1)"]
        D1 --> Imp1["Feature Importance\nIdentifies shifted input distributions"]
    end

    subgraph ConceptDrift ["Real Concept Drift Analysis P(Y | X)"]
        In2["Input: Z = [X, Y]\n(Features concatenated with Target)"] --> D2["Discriminator g([X, Y])\nPredicts Window (0 vs 1)"]
        D2 --> Imp2["Joint Importance\nIdentifies shifts in label assignment logic"]
    end
```

1. **Covariate Shift Analysis ($P(X)$)**:
   - Configuration: `include_target=False` (input $Z = X$).
   - Identifies features whose marginal distributions changed, regardless of whether downstream class labels were affected.
2. **Real Concept Drift Analysis ($P(Y \mid X)$)**:
   - Configuration: `include_target=True` (input $Z = [X, Y]$).
   - If feature relationships with $Y$ remain stable, the presence of $Y$ helps explain away apparent shifts. If a feature's underlying relationship with $Y$ altered, the joint input $[X, Y]$ yields elevated importance for that feature.

---

## Supported Attribution Methods

The `FeatureImportanceDriftAnalyzer` supports three attribution backends via the `importance_method` parameter:

* **Permutation Feature Importance (`"permutation"`)**: Evaluates the drop in discriminator classification score when each feature column is randomly shuffled. Fast, non-parametric, and robust across model families.
* **SHAP (`"shap"`)**: Computes Shapley values using TreeExplainer or KernelExplainer to quantify fair additive marginal contributions per feature.
* **LIME (`"lime"`)**: Fits sparse local surrogate models to explain neighborhood perturbations.

---

## Selective Classification & Conformal Abstention

In streaming applications, adjacent windows frequently exhibit high degree of overlap. Forcing a standard discriminator to classify every sample can cause it to fit spurious noise in overlapping regions, distorting attribution scores.

STRIDE incorporates **selective classification with conformal prediction** (*Vovk et al., 2005*):

```python
from stride.datasets import SeaDriftDataset
from stride.xai.importance import FeatureImportanceDriftAnalyzer, AbstainStrategy

X, y = SeaDriftDataset().generate(n_samples_before=1000, n_samples_after=1000, drift_width=50, random_seed=42)
X_ref, y_ref = X.iloc[:1000], y.iloc[:1000]
X_det, y_det = X.iloc[1000:], y.iloc[1000:]

analyzer = FeatureImportanceDriftAnalyzer(
    X_before=X_ref,
    y_before=y_ref,
    X_after=X_det,
    y_after=y_det,
)

# Run permutation importance with conformal selective abstention
results = analyzer.compute_drift_importance(
    importance_method="permutation",
    include_target=True,
    abstain_strategy=AbstainStrategy.CONFORMAL,
    alpha=0.10,  # 10% significance level for abstention
    random_state=42,
)

print(f"Discriminator accuracy: {results['accuracy']:.2%}")
print(f"Abstention rate:        {results['rejection_rate']:.2%}")
```

### How Conformal Abstention Works

1. The discriminator outputs non-conformity scores $\alpha_i$ for test points relative to a calibration set.
2. P-values are calculated for candidate window classes ($t=0$ and $t=1$).
3. If both classes produce $p$-values exceeding the significance threshold $\epsilon$ (`conformal_significance`), the instance falls into the ambiguous overlapping region.
4. The discriminator **abstains** from predicting on that instance, computing feature attributions only on unambiguous instances that genuinely characterize the distributional divergence.

---

## Python API Usage

`FeatureImportanceExplainer` runs two analyses in one call of `explain`: the drift importance (which features tell the windows apart) and the predictive importance (which features a model of the label relies on, before and after):

```python
from stride.datasets import SeaDriftDataset
from stride.models import RandomForestModel
from stride.xai.importance import FeatureImportanceExplainer

# 1. SEA stream: features 0 and 1 decide the label, feature 2 is noise
dataset = SeaDriftDataset()
X, y = dataset.generate(
    n_samples_before=1000,
    n_samples_after=1000,
    drift_width=50,
    random_seed=42,
)

X_ref, y_ref = X.iloc[:1000], y.iloc[:1000]
X_det, y_det = X.iloc[1000:], y.iloc[1000:]

# 2. Configure the explainer
explainer = FeatureImportanceExplainer(
    method="permutation",
    model=RandomForestModel(random_state=42),
    include_target=True,
)

# 3. Compare the two windows
explanation = explainer.explain(X_ref, y_ref, X_det, y_det)

print(explanation.to_frame("drift_importance").sort_values("importance", ascending=False))
print(explanation.to_frame("predictive_importance"))
print(f"Discriminator accuracy: {explanation.details['discriminator_accuracy']:.3f}")
```

The classifier is given as an unfitted instance and copied for every fit. To run one analysis only, pass `analyses="drift"` or `analyses="predictive"`.

### Localizing the drift

With an abstention strategy the importance is measured on the drift locus only, the samples the discriminator can assign to their window:

```python
localized = FeatureImportanceExplainer(
    model=RandomForestModel(random_state=42),
    analyses="drift",
    abstain_strategy="confidence_threshold",
    tau=0.15,
).explain(X_ref, y_ref, X_det, y_det)

print(f"Share of the samples in the drift locus: {localized.details['drift_coverage']:.2%}")
print(f"Accuracy of the discriminator on the locus: {localized.details['selective_accuracy']:.3f}")
```

A locus with fewer than `min_samples` samples is reported, but the importance is then measured on all samples; a warning says so and `details["drift_locus_fallback"]` is true.

### Results

`explain` returns an [`Explanation`](../api/base.md) with one table and one figure per analysis:

| Table | Columns |
| :--- | :--- |
| `drift_importance` | `feature`, `importance`, `std` |
| `predictive_importance` | `feature`, `importance_before`, `std_before`, `importance_after`, `std_after`, `change` (after minus before) |

`explanation.details` holds:

| Key | Content |
| :--- | :--- |
| `method` | Name of the importance method. |
| `discriminator`, `discriminator_accuracy` | The fitted temporal discriminator and its accuracy on both windows. |
| `drift_locus` | Boolean array over the samples of the reference window followed by those of the detection window. |
| `drift_coverage`, `rejection_rate` | Share of the samples inside the locus, and one minus it. |
| `selective_accuracy` | Accuracy of the discriminator on the locus. |
| `drift_locus_fallback` | Whether the locus was smaller than `min_samples`. |
| `include_target`, `target_importance` | Whether the discriminator saw the label, and the importance of the label (`None` without it). |
| `drift_scores` | `ImportanceScores` of the discriminator: `mean`, `std` and the single `scores` per feature. |
| `model_before`, `model_after` | The classifiers of the label fitted on each window. |
| `accuracy_before`, `accuracy_after` | Their accuracy on their own window. |
| `scores_before`, `scores_after` | Their `ImportanceScores`. |

The keys of an analysis that was not run are absent.

### Visualization

```python
fig = explanation.plot("drift_importance", plot_type="bar")
fig_shift = explanation.plot("predictive_importance", plot_type="box")
```

`plot_type="bar"` shows the mean with its standard deviation, `"box"` the distribution of the single scores. The functions behind the figures are `plot_drift_importance(explanation)` and `plot_predictive_importance_shift(explanation)`.

---

## Configuration Reference

| Parameter | Type | Default | Description |
| :--- | :--- | :--- | :--- |
| `method` | `str` | `"permutation"` | `"permutation"`, `"shap"` or `"lime"`. The last two need the `xai` extra. |
| `model` | classifier instance | `MLPModel()` | Unfitted classifier; copied for every fit. SHAP and LIME need `predict_proba`. |
| `analyses` | `str` or sequence | `("drift", "predictive")` | Which analyses to run. |
| `include_target` | `bool` | `True` | Whether the discriminator sees the label, so that it can use a change of $P(Y \mid X)$. |
| `abstain_strategy` | `str \| None` | `None` | `None`, `"confidence_threshold"` or `"conformal"`. |
| `tau` | `float` | `0.15` | Margin of indifference of `"confidence_threshold"`, in $[0, 0.5]$. |
| `alpha` | `float` | `0.05` | Significance level of `"conformal"`, in $(0, 1)$. |
| `min_samples` | `int` | `20` | Smallest drift locus on which the importance is measured. |
| `n_bootstraps` | `int` | `25` | Number of bootstrap samples of `"conformal"`. |
| `n_repeats` | `int` | `30` | Number of permutations per feature of `"permutation"`. |
| `random_state` | `int \| None` | `42` | Seed of the permutations, of the samples explained by SHAP and LIME and of the bootstrap. The classifier keeps its own seed. |
