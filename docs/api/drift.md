# Drift Detection & Descriptors

The `stride.drift` subpackage provides sequential drift monitoring algorithms, error stream tracking, and post-detection characterization descriptors.

---

## Overview

Streaming drift detection in STRIDE wraps River sequential detectors to monitor binary classification error streams $e_t \in \{0, 1\}$. When an alarm is triggered, the descriptor reconstructs the transition onset, duration, and error trajectory.

```python
from stride.drift import ErrorRateDriftDescriptor

descriptor = ErrorRateDriftDescriptor(lookback_method="cusum")
detections = descriptor.process(error_stream)
descriptions = descriptor.describe_all()
```

### Key Components

| Class / Function | Description |
| :--- | :--- |
| `ErrorRateDriftDescriptor` | Model-layer analyzer for a stream: feeds the errors of a model to a detector of river (DDM, EDDM, ADWIN, ...) or to `DualADWIN` and describes every detected drift by its onset, detection and end. |
| `ADWIN` | The ADWIN detector of [river](https://riverml.xyz/latest/api/drift/ADWIN/), re-exported; see its documentation there. |
| `DualADWIN` | Two coupled ADWIN estimators for an early warning ($\delta_{\text{warn}}$) and a confirmed drift ($\delta_{\text{drift}}$). |
| `DriftDescription` | Positions of the onset, the detection and the end of a drift, its duration and the error rates there. |
| `estimate_drift_start`, `estimate_drift_end` | The stateless estimates behind the descriptor, on any sequence of errors. |
| `create_detector`, `run_drift_detection` | A detector of river by its name, and detection with description of a whole stream in one call. |
| `generate_error_stream` | Test-then-train run of an incremental classifier over a stream, returning its errors. |
| `summarize_drifts`, `plot_drift_detection` | The detected drifts on the curve of the error rate, as a table and as a Plotly figure. |

---

## API Specification

::: stride.drift

::: stride.drift.descriptor

::: stride.drift.adwin

::: stride.drift._changepoints

::: stride.drift.detection

::: stride.drift.visualization
