# Model Layer & Sequential Drift Monitoring

The model layer evaluates classifier performance over time by monitoring sequential prediction error streams and reconstructing the onset, duration, and magnitude of detected distribution shifts.

---

## Overview

In production streaming systems, raw statistical differences in input features do not always harm downstream task performance. A model may remain accurate if shifts occur along dimensions orthogonal to the true decision boundary. Conversely, small perturbations directly on the decision boundary can cause rapid classification failure.

The model layer operates directly on the binary error sequence:

$$e_t = \mathbb{I}\left( \hat{y}_t \neq y_t \right) \in \{0, 1\}$$

where $\hat{y}_t$ is the model's prediction at step $t$ and $y_t$ is the true target label.

---

## Drift Detection Method (DDM) Principles

STRIDE integrates with the [River](https://riverml.xyz/) stream learning ecosystem, leveraging the **Drift Detection Method (DDM)** (*Gama et al., 2004*) and related sequential algorithms.

DDM models the error rate $p_t$ as a Bernoulli process. For $t$ sequential predictions, the estimated error rate and standard deviation are:

$$p_t = \frac{1}{t} \sum_{i=1}^t e_i, \qquad s_t = \sqrt{\frac{p_t (1 - p_t)}{t}}$$

The detector tracks the minimum observed error parameters $p_{\min}$ and $s_{\min}$ over the current stationary regime:

1. **Warning Level**: Triggered when the current error rate satisfies:
   $$p_t + s_t \ge p_{\min} + 2 s_{\min}$$
   At this point, a new candidate model may begin pre-training in the background on incoming samples.
2. **Drift Level**: Triggered when the error rate breaches:
   $$p_t + s_t \ge p_{\min} + 3 s_{\min}$$
   At this point, a permanent concept shift is declared, the old model is replaced, and the detector statistics are reset.

---

## Error Rate Drift Descriptor

A drift detector only raises an alarm at the moment its test becomes significant ($t_{\text{detected}}$). By then the error rate may have been rising for hundreds of samples, and the alarm says nothing about how far it will rise.

`ErrorRateDriftDescriptor` feeds the errors of a model to a detector, keeps them, and turns every alarm into a description of the whole event: where the error rate began to change, where it was detected, and where it peaked or recovered.

```python
import numpy as np
from river import drift

from stride.drift import ErrorRateDriftDescriptor

descriptor = ErrorRateDriftDescriptor(
    detector=drift.binary.DDM(),
    warning_grace_period=5,
    rate_calculation_sample_size=100,
    lookback_method="cusum",
    lookforward_method="peak",
    degradation_only=True,
)

# An error rate of 5 % that jumps to 35 % at sample 500
rng = np.random.default_rng(42)
errors = [int(rng.random() < (0.05 if step < 500 else 0.35)) for step in range(1000)]

for error in errors:
    descriptor.update(error)

    if descriptor.drift_detected:
        description = descriptor.describe()
        print(f"Drift alert triggered at step: {description.detected_at}")
        print(f"Estimated onset sample:        {description.drift_start_index}")
        print(f"Error rate around onset:       {description.error_rate_at_warning:.2%}")
        print(f"Error rate at detection:       {description.error_rate_at_detection:.2%}")

# The end of a drift needs the errors that follow its detection.
for description in descriptor.describe_all():
    print(f"Estimated end sample:          {description.drift_end_index}")
    print(f"Error rate around the end:     {description.error_rate_at_peak:.2%}")
    print(f"Estimated duration:            {description.drift_duration} steps")
```

The descriptor follows the contract of the model layer, the one of river's detectors:

| Member | Meaning |
| :--- | :--- |
| `update(x)` | Process the next error (0 correct, 1 wrong). |
| `drift_detected` | Whether a drift was detected at the last element. |
| `warning_detected` | Whether the last element lies in a warning phase: from a warning of the detector until it has given none for `warning_grace_period` elements. |
| `describe()` | The last drift as known at its detection: the onset is estimated, the end is the detection. |
| `describe_all()` | Every drift since the last reset, with its end estimated from the errors that followed. |
| `process(stream)` | Reset, feed a whole stream, and return the positions of the detections. |
| `reset()` | Forget everything and start with a fresh copy of the detector. |

The detector passed to the constructor is a template: the descriptor works on a copy (`descriptor.detector_`) and makes a new one at every reset, so one configured descriptor is reused for any number of streams. For a whole stream at once, `run_drift_detection(errors, "DDM", lookback_method="cusum")` builds the detector by its name and returns `describe_all()`.

---

## Onset and End Estimation

When the detector reports a drift, the descriptor searches the errors before the detection for the onset. The search covers the window of the detector when it has one (`width` of ADWIN and `DualADWIN`), otherwise the errors kept since the last warning phase began. The same estimates are available as the function `estimate_drift_start`.

### 1. Cumulative sum (`lookback_method="cusum"`)

The mean error of the first quarter of the search window (at most 50 samples) is the baseline $\bar{e}$. A one-sided cumulative sum accumulates the excess of the errors over it,

$$S_k = \max\left(0,\; S_{k-1} + e_k - \bar{e} - 0.1\right),$$

and the onset is the first position where $S_k > 1.5$. Single errors do not move the sum far, so the method is robust to noise.

### 2. Threshold (`lookback_method="threshold"`)

The baseline is the error rate of the first `rate_calculation_sample_size` samples of the search window. The onset is the first of 20 consecutive positions at which the error rate of the following samples is more than 1.5 times the baseline.

### 3. Gradient (`lookback_method="gradient"`)

The error rate is calculated over 20 samples at every position; the onset is the first position where it rises by more than 0.01 from one position to the next. This reacts earliest and suits gradual transitions.

`lookback_method="none"` takes the start of the search window.

### The end of a drift

The end is estimated from the errors after the detection (`estimate_drift_end`), at most 200 samples ahead:

- `lookforward_method="peak"` follows the error rate in consecutive windows of `rate_calculation_sample_size` samples until it falls; the end is the start of the last window before the fall.
- `lookforward_method="recovery"` accumulates the shortfall of the errors below their level at the detection, as the cumulative sum above with the sign reversed; the end is where the model has recovered.
- `lookforward_method="none"` keeps the detection as the end.

---

## Output Data Structure

`describe()` and `describe_all()` return `DriftDescription` objects:

| Attribute | Type | Description |
| :--- | :--- | :--- |
| `detected_at` | `int` | Position at which the detector reported the drift. |
| `drift_start_index` | `int` | Estimated onset. |
| `drift_end_index` | `int` | Estimated end; the detection itself until `describe_all()` has looked forward. |
| `drift_duration` | `int` | Distance from the onset to the end. |
| `error_rate_at_warning` | `float` | Error rate of the `rate_calculation_sample_size` samples around the onset. |
| `error_rate_at_detection` | `float` | Error rate of the samples before the detection. |
| `error_rate_at_peak` | `float` | Error rate of the samples around the end. |

Positions count the elements of the stream from 0. They give the explanation layer the bounds of the windows to compare: a reference window before the onset and a detection window after the end.

To put the drifts on the curve of the error rate, `summarize_drifts(descriptions, error_rate, rate_calculation_sample_size)` returns one row per drift (start, end, duration and the error rates there), and `plot_drift_detection(...)` draws the curve with the drifts as a Plotly figure (extra `vis`).

---

## Adaptive Windowing with DualADWIN

While sequential algorithms such as DDM rely on tracking stationary minimum variance baselines, **ADWIN (Adaptive Windowing)** (*Bifet & Gavaldà, 2007*) adaptively resizes its sliding observation window based on rigorous Hoeffding divergence bounds without prior knowledge of the underlying drift rate.

STRIDE implements `DualADWIN`, a two-threshold wrapper running coupled ADWIN estimators configured with distinct confidence parameters ($\delta_{\text{warn}} > \delta_{\text{drift}}$):

* **Early Warning ($\delta_{\text{warn}}$)**: Triggers sensitive warning alerts, directing the descriptor to cache error history across the preceding subwindow.
* **Confirmed Drift ($\delta_{\text{drift}}$)**: Triggers the confirmed drift alert once subwindow divergence satisfies statistical significance.

```python
from stride.drift import DualADWIN, ErrorRateDriftDescriptor

# Initialize coupled dual-threshold ADWIN detector
adwin_detector = DualADWIN(
    delta_warn=0.05,
    delta_drift=0.002,
    clock=32,
    max_buckets=5,
)

descriptor = ErrorRateDriftDescriptor(
    detector=adwin_detector,
    lookback_method="cusum",
    lookforward_method="peak",
    degradation_only=True,
)
```

### Algorithmic Mechanics in STRIDE

1. **Dynamic Lookback Horizon**: When coupled with `DualADWIN`, `ErrorRateDriftDescriptor` dynamically retrieves the current window width (`detector.width`) to bound the lookback horizon. This eliminates arbitrary fixed window heuristics and scales the search interval to the empirical regime size.
2. **Directional Degradation Filtering (`degradation_only=True`)**: ADWIN triggers on any statistically significant shift in subwindow expectations, including scenarios where classification accuracy improves (error rate decreases). STRIDE evaluates rolling window estimations (`detector.estimation`) prior to raising alarms, suppressing false alarms caused by positive model adaptation and firing exclusively on performance deterioration.
