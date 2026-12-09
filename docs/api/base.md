# Core Contracts

The modules `stride.base`, `stride.results` and `stride.validation` define what every analyzer of STRIDE has in common: how it is configured, what it takes, and what it returns.

---

## Overview

STRIDE analyses concept drift on three layers, and an analyzer says which of them it belongs to:

| Layer | Question | Entry point | Result |
| :--- | :--- | :--- | :--- |
| Data | Have the data changed? | `detect(...)` | `DetectionResult` |
| Model | Has the error rate of a model changed? | `update(x)`, `drift_detected`, `describe()` | `DriftDescription` |
| Explanation | What has changed? | `explain(...)` | `Explanation` |

An analyzer is put together from one base class for the shape of its input and one mixin per layer:

```mermaid
flowchart TD
    DriftAnalyzer["DriftAnalyzer\n(name, layers, parameters)"] --> WindowPairAnalyzer["WindowPairAnalyzer\n(two windows)"]
    DriftAnalyzer --> StreamAnalyzer["StreamAnalyzer\n(one element at a time)"]
    DriftAnalyzer --> WindowSequenceAnalyzer["WindowSequenceAnalyzer\n(many windows)"]
    DataLayerMixin["DataLayerMixin\ndetect() -> DetectionResult"] -.-> Concrete["a concrete analyzer"]
    ModelLayerMixin["ModelLayerMixin\ndrift_detected, describe()"] -.-> Concrete
    ExplanationLayerMixin["ExplanationLayerMixin\nexplain() -> Explanation"] -.-> Concrete
    WindowPairAnalyzer --> Concrete
```

Two rules hold for every analyzer:

1. **Parameters in the constructor, data in the method.** A configured analyzer is reused for any number of inputs, and it can be described (`default_params()`, `get_params()`, `layers()`) before any data exist.
2. **Results are objects.** The method returns the result and the analyzer keeps it in `result_` or `explanation_`. Every result converts to a data frame with `to_frame()`.

```python
from stride.base import DataLayerMixin, WindowPairAnalyzer
from stride.results import DetectionResult, evidence_frame


class MeanShiftDetector(DataLayerMixin, WindowPairAnalyzer):
    """Flags the features whose mean moves by more than `threshold`."""

    def __init__(self, threshold: float = 0.5) -> None:
        self.threshold = threshold

    def detect(self, X_before, y_before, X_after, y_after) -> DetectionResult:
        windows = self._validate_windows(X_before, y_before, X_after, y_after)
        shift = (windows.X_after.mean() - windows.X_before.mean()).abs()
        evidence = evidence_frame(
            {"class": None, "feature": feature, "measure": "mean shift", "value": value, "flagged": value > self.threshold}
            for feature, value in shift.items()
        )
        self.result_ = DetectionResult(self.name, drift=bool(evidence["flagged"].any()), evidence=evidence)
        return self.result_


detector = MeanShiftDetector(threshold=1.0)
result = detector.detect(X_before, y_before, X_after, y_after)
result.drift  # the decision
result.flagged()  # the measurements behind it
```

The parameters behave as in scikit-learn (`get_params`, `set_params`, `sklearn.base.clone`, a readable `repr`), because `DriftAnalyzer` derives from `sklearn.base.BaseEstimator`.

### Classes that follow the contract

The analyzers move to these contracts one by one; this table lists the ones that already have.

| Class | Input | Layers |
| :--- | :--- | :--- |
| `stride.drift.DualADWIN` | stream | model |
| `stride.drift.ErrorRateDriftDescriptor` | stream | model |
| `stride.xai.stats.DescriptiveStatisticsDetector` | window pair | data |
| `stride.xai.stats.StatisticalTestsDetector` | window pair | data |
| `stride.xai.clustering.ClusterDriftDetector` | window pair | data, explanation |
| `stride.xai.boundary.DecisionBoundaryExplainer` | window pair | explanation |
| `stride.xai.importance.FeatureImportanceExplainer` | window pair | explanation |
| `stride.xai.recurrence.RecurringConceptAnalyzer` | window sequence | explanation |

### Validation

`WindowPairAnalyzer._validate_windows` and `WindowSequenceAnalyzer._split_windows` call the functions of `stride.validation`. They accept data frames, arrays and lists, never change the input, and return numeric data frames with text column names and a default index. The errors they raise are listed in the [exception hierarchy](exceptions.md).

---

## API Specification

::: stride.base

::: stride.results

::: stride.validation
