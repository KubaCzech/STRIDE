# xAI: Feature Importance Attribution

The `stride.xai.importance` subpackage provides tools for attributing drift to specific input features using temporal discriminators, distinguishing Covariate Shift ($P(X)$) from Real Concept Drift ($P(Y \mid X)$), and applying conformal selective prediction.

---

## Overview

Feature importance attribution transforms drift characterization into a classification problem: an auxiliary temporal discriminator is trained to differentiate reference window samples from detection window samples. Explainability methods (PFI, SHAP, LIME) are then applied to the discriminator.

```python
from stride.xai.importance import FeatureImportanceExplainer

explanation = FeatureImportanceExplainer(method="permutation").explain(X_before, y_before, X_after, y_after)
explanation.to_frame("drift_importance")
fig = explanation.plot("predictive_importance")
```

### Key Components

| Class / Function | Description |
| :--- | :--- |
| `FeatureImportanceExplainer` | Explanation-layer analyzer for two windows: trains the temporal discriminator and one classifier of the label per window, and measures what each relies on. |
| `ImportanceScores` | Importance of every feature for one fitted classifier: mean, standard deviation and the single scores, with `to_frame()`. |
| `calculate_feature_importance` | Measures the importance for one fitted classifier by permutation, SHAP or LIME. |
| `confidence_locus`, `conformal_locus` | The two ways to find the drift locus: by the confidence of the discriminator, or by a conformal test over bootstrap copies of it. |
| `FeatureImportanceMethod` | Names of the methods: `"permutation"`, `"shap"`, `"lime"`. |
| `AbstainStrategy` | Names of the strategies: `"confidence_threshold"`, `"conformal"`. |
| `plot_drift_importance`, `plot_predictive_importance_shift` | The two figures of an explanation. |

---

## API Specification

::: stride.xai.importance

::: stride.xai.importance.analysis

::: stride.xai.importance.methods

::: stride.xai.importance.localization

::: stride.xai.importance.visualization
