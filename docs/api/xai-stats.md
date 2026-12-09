# xAI: Statistical Tests & Divergences

The `stride.xai.stats` subpackage provides the data-layer detectors: two-sample hypothesis tests and distribution distances, and changes of descriptive statistics.

---

## Overview

The detectors compare the distribution of every feature within every class between two windows, without requiring classifier predictions. Both follow the [data layer contract](base.md): parameters in the constructor, the windows in `detect`, and a `DetectionResult` as the outcome.

```python
from stride.xai.stats import (
    DescriptiveStatisticsDetector,
    StatisticalTestsDetector,
    StatisticalTestType,
    StatisticsType,
)

result = StatisticalTestsDetector(tests=["kolmogorov_smirnov", "wasserstein"]).detect(X_before, y_before, X_after, y_after)
result.drift  # the decision
result.evidence  # one row per class, feature and measure
```

### Key Components

| Class / Enum | Description |
| :--- | :--- |
| `StatisticalTestsDetector` | Evaluates two-sample hypothesis tests and distribution distances per class and feature between a reference and a detection window. |
| `StatisticalTestType` | Enumeration of the supported measures (`KolmogorovSmirnov`, `AndersonDarling`, `Wasserstein`, `JensenShannon`, `KullbackLeibler`, `All`). |
| `DescriptiveStatisticsDetector` | Detects class-conditional relative changes of summary statistics (mean, std, min, max, median) and of the class imbalance ratio. |
| `StatisticsType` | Enumeration of summary statistics evaluated (`Mean`, `StandardDeviation`, `Min`, `Max`, `Median`, `ImbalanceRatio`, `All`). |
| `class_statistics` | Table of descriptive statistics per class and feature in both windows. |
| `relative_change` | Signed change of a value relative to its size before. |
| `binned_divergences` | Jensen-Shannon and Kullback-Leibler divergences of two samples, estimated so that they do not depend on the sample size. |

### Visualization

All plots return a `matplotlib.figure.Figure` and never call `plt.show()`.

| Function | Description |
| :--- | :--- |
| `plot_boxplot`, `plot_violin`, `plot_histogram`, `plot_kde`, `plot_ecdf`, `plot_qq` | Distribution of selected features before and after the change, one row per feature and one column per class. |
| `plot_statistic_shift_heatmap` | Class × feature heatmap of the relative change of one descriptive statistic, from the result of `DescriptiveStatisticsDetector.detect`. |
| `plot_test_heatmap` | Class × feature heatmap of one test (statistic or distance, or p-value) with the flagged pairs marked, from the result of `StatisticalTestsDetector.detect`. |

```python
from stride.xai.stats import plot_statistic_shift_heatmap, plot_test_heatmap

fig = plot_statistic_shift_heatmap(desc_detector.result_, statistic="mean")
fig = plot_test_heatmap(test_detector.result_, "kolmogorov_smirnov", value="value")
```

---

## API Specification

::: stride.xai.stats
