# Data Layer & Statistical Tests

The data layer in STRIDE characterizes changes of the feature distribution between two windows of a stream without relying on classifier predictions. Both detectors compare the windows within every class, so they describe the class-conditional distributions $P(X_j \mid Y = y)$ and the class shares $P(Y)$.

---

## Overview

In streaming environments, input features frequently drift due to external environmental changes, sensor degradation, or seasonal behavior. Monitoring the data layer shows which features changed, in which class, and by how much, independently of classifier accuracy.

STRIDE provides two complementary detector classes in `stride.xai.stats`:

1. **`StatisticalTestsDetector`**: Non-parametric two-sample tests and distribution distances that evaluate whether feature values in a detection window are drawn from the same distribution as in a reference window.
2. **`DescriptiveStatisticsDetector`**: Relative changes of summary statistics (mean, standard deviation, minimum, maximum, median) and of the class imbalance ratio, which quantify the size of the displacement.

Both follow the [data layer contract](../api/base.md): the configuration goes to the constructor, the two windows go to `detect`, and `detect` returns a [`DetectionResult`](../api/base.md) that is also kept as `result_`.

| Part of the result | Meaning |
| :--- | :--- |
| `result.drift` | The decision of the detector. |
| `result.strength`, `result.threshold` | Share of measures that signal drift, and the share it has to exceed (`decision_thr`). |
| `result.evidence` | One row per class, feature and measure with the columns `class`, `feature`, `measure`, `value`, `flagged` and detector-specific ones. |
| `result.flagged()` | The rows of the evidence that count as drift. |
| `result.details["measures"]` | One row per measure: evaluated and flagged measurements, and whether the measure signals drift. |

Both detectors decide in the same way:

1. a measurement (one class, one feature, one measure) is **flagged** when it exceeds its threshold;
2. a measure **signals drift** when more than `drift_thr` (default 0.2) of its measurements are flagged;
3. the detector **reports drift** when more than `decision_thr` (default 0.4) of the measures signal it.

---

## Two-Sample Tests and Distances

The `StatisticalTestsDetector` compares every feature between a reference window $W_{\text{ref}} = (X_{\text{ref}}, y_{\text{ref}})$ and a detection window $W_{\text{det}} = (X_{\text{det}}, y_{\text{det}})$, separately within each class.

```python
from stride.datasets import HyperplaneDriftDataset
from stride.xai.stats import StatisticalTestsDetector, StatisticalTestType

# 1. Generate streaming data with rotating hyperplane drift
dataset = HyperplaneDriftDataset()
X, y = dataset.generate(
    n_samples_before=1000,
    n_samples_after=1000,
    n_features=5,
    n_drift_features=2,
    drift_width=50,
    random_seed=42,
)

X_ref, y_ref = X.iloc[:1000], y.iloc[:1000]
X_det, y_det = X.iloc[1000:], y.iloc[1000:]

# 2. Configure the detector: which measures to evaluate, and the significance level
detector = StatisticalTestsDetector(
    tests=[StatisticalTestType.KolmogorovSmirnov, StatisticalTestType.Wasserstein],
    alpha=0.05,
)

# 3. Compare the two windows
result = detector.detect(X_ref, y_ref, X_det, y_det)

print(result)
print(result.details["measures"])
print(result.flagged()[["class", "feature", "measure", "value", "p_value"]])
```

The parameter `tests` takes members of `StatisticalTestType` or their text values (`"kolmogorov_smirnov"`, `"wasserstein"`, ...), one or several; by default all measures are evaluated. A class without samples in one of the windows cannot be compared: its rows of the evidence have a missing `value`, they do not take part in the decision, and the class is listed in `result.details["skipped_classes"]`.

### Supported Measures

In the evidence table, `value` is the test statistic or the distance, `p_value` the p-value of a hypothesis test (`NaN` for a distance), and `threshold` what the pair was compared with.

#### 1. Kolmogorov-Smirnov Test (`StatisticalTestType.KolmogorovSmirnov`)
Quantifies the supremum distance between the empirical cumulative distribution functions (ECDF) of the reference and detection windows:

$$D_{KS} = \sup_{x} \left| F_{\text{ref}}(x) - F_{\text{det}}(x) \right|$$

* **Null Hypothesis ($H_0$)**: Both samples are drawn from the same continuous distribution.
* **Interpretation**: A pair is flagged when $p < \alpha$. KS is distribution-free and non-parametric, making it widely applicable across arbitrary continuous streams.

#### 2. Anderson-Darling Test (`StatisticalTestType.AndersonDarling`)
A two-sample variant that places quadratic weight on the distribution tails:

$$A^2 = \frac{n m}{N} \int_{-\infty}^{+\infty} \frac{\left( F_{\text{ref}}(x) - F_{\text{det}}(x) \right)^2}{H_N(x)(1 - H_N(x))} \, dH_N(x)$$

where $H_N(x)$ is the pooled empirical distribution function.

* **Advantage**: Detects changes in the tails that the Kolmogorov-Smirnov test may overlook.
* **Note**: SciPy reports the p-value within $[0.001, 0.25]$ only; values outside are clipped to these bounds. The test is not defined for a class with one sample per window; such a pair has a missing `value` and does not take part in the decision.

#### 3. Wasserstein Distance (`StatisticalTestType.Wasserstein`)
Computes the first Wasserstein metric ($\mathcal{W}_1$), also known as the Earth Mover's Distance:

$$\mathcal{W}_1(u, v) = \int_{-\infty}^{+\infty} \left| U(x) - V(x) \right| \, dx$$

The features are min-max scaled with the range of the reference window first, so one threshold (`wasserstein_thr`, default 0.1) fits features of different units.

* **Advantage**: Unlike a p-value, $\mathcal{W}_1$ measures the size of the change and does not grow with the window length.

#### 4. Jensen-Shannon and Kullback-Leibler Divergence (`StatisticalTestType.JensenShannon`, `StatisticalTestType.KullbackLeibler`)
Both are computed from histograms of the two samples:

$$D_{KL}(P \,\|\, Q) = \sum_i p_i \ln \frac{p_i}{q_i}, \qquad D_{JS}(P, Q) = \tfrac{1}{2} D_{KL}(P \,\|\, M) + \tfrac{1}{2} D_{KL}(Q \,\|\, M), \quad M = \tfrac{1}{2}(P + Q)$$

A plain histogram estimate depends on the sample size: with 30 bins, two samples of 100 values from the *same* distribution give $D_{JS} \approx 0.08$, above the usual threshold of 0.05. STRIDE therefore uses the estimate of `binned_divergences`: at most $\lceil \sqrt{\min(n, m)} \rceil$ bins over the common range of the two samples, half a count added to every bin, and the value expected for two samples of one distribution subtracted. The result is close to 0 for windows of one distribution at any size, and converges to the same value for a given change.

| Samples per window | Plain estimate, no change | `binned_divergences`, no change | `binned_divergences`, shift of 1 standard deviation |
| ---: | ---: | ---: | ---: |
| 30 | 0.267 | 0.005 | 0.067 |
| 100 | 0.081 | 0.002 | 0.087 |
| 300 | 0.026 | 0.001 | 0.095 |
| 1000 | 0.008 | 0.000 | 0.104 |

*(Mean Jensen-Shannon divergence of two normal samples over 300 repetitions.)*

---

## Descriptive Statistics Shift

The `DescriptiveStatisticsDetector` computes, within every class, the relative change of summary statistics of each feature:

```python
from stride.xai.stats import DescriptiveStatisticsDetector, StatisticsType

detector = DescriptiveStatisticsDetector(
    statistics=StatisticsType.All,
    thr=0.25,  # a statistic of a feature is flagged when it changes by more than 25%
    decision_thr=0.4,  # share of statistics that must signal drift to report drift
)
result = detector.detect(X_ref, y_ref, X_det, y_det)

print(result)
print(f"Drifting features: {sorted(result.flagged()['feature'].dropna().unique())}")
print(result.evidence[["class", "feature", "measure", "before", "after", "value", "flagged"]].head())
```

### Evaluation Metric

For each class, each feature $j$ and evaluated statistic $S \in \{\text{mean}, \text{std}, \text{min}, \text{max}, \text{median}\}$:

$$\Delta(S_j) = \frac{S_j(W_{\text{det}}) - S_j(W_{\text{ref}})}{\left| S_j(W_{\text{ref}}) \right|}$$

The evidence holds the signed change as `value` and the statistic in the two windows as `before` and `after`. A measurement is flagged when $|\Delta(S_j)| > \tau$ (the parameter `thr`), so a decrease counts like an increase.

The imbalance ratio (`StatisticsType.ImbalanceRatio`) applies the same formula to the share of every class in the two windows; its rows have no feature. A class that disappears has $\Delta = -1$, and a class that appears has an infinite change. The feature statistics of such a class exist in one window only, so their relative change is missing.

!!! note "Statistics close to zero"
    A relative change is unstable when the statistic is close to zero in the reference window, for example the mean of a standardized feature. Use the detector on features in their original units, or leave the location statistics out for centred features.

The table of the statistics themselves, without a decision, is available from `class_statistics`:

```python
from stride.xai.stats import class_statistics

table = class_statistics(X_ref, y_ref, X_det, y_det, statistics=["mean", "median", "std"])
print(table.head())  # columns: class, feature, statistic, before, after
```

---

## Visualization

Two heatmaps show the evidence of a result with one row per class and one column per feature:

```python
from stride.xai.stats import plot_statistic_shift_heatmap, plot_test_heatmap

fig = plot_statistic_shift_heatmap(DescriptiveStatisticsDetector().detect(X_ref, y_ref, X_det, y_det), statistic="mean")
fig = plot_test_heatmap(StatisticalTestsDetector().detect(X_ref, y_ref, X_det, y_det), "kolmogorov_smirnov")
```

---

## Implementation Best Practices

1. **Window Size Selection**:
   - Small windows ($N < 100$ per class) reduce the power of the hypothesis tests and make every estimate noisy.
   - Very large windows make the hypothesis tests flag differences that are too small to matter; read the distances (`value`) next to the p-values.
2. **Multiple Hypothesis Testing**:
   - Every class-feature pair is tested on its own, so without any change a test at level $\alpha$ still flags about a share $\alpha$ of the pairs. This is why a measure signals drift only above `drift_thr`.
   - The evidence holds the individual p-values, so downstream pipelines can apply Bonferroni or Benjamini-Hochberg adjustments when strict error control is required.
3. **Integration with Downstream xAI**:
   - Features flagged as drifting at the data layer should be compared against the temporal discriminator attributions computed by `FeatureImportanceDriftAnalyzer` to distinguish harmless covariate shifts from performance-degrading concept drift.
