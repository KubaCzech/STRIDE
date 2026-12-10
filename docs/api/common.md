# Scaling & Dimensionality Reduction

The `stride.common` subpackage holds the two preprocessing helpers the methods share: a scaler and a reducer of the number of features.

---

## Overview

`DataScaler` scales features to the range 0 to 1 or to zero mean and unit variance. `DataDimensionsReducer` projects data onto a few components with one of eight methods; the plots of `stride.clustering` use it to draw data with more than two features.

```python
from stride.common import DataDimensionsReducer, DataScaler, ReducerType, ScalingType
from stride.datasets import HyperplaneDriftDataset

X, y = HyperplaneDriftDataset().generate(n_samples_before=200, n_samples_after=200, n_features=5)

scaled = DataScaler(ScalingType.MinMax).fit_transform(X)  # a data frame, as the input
reduced = DataDimensionsReducer(ReducerType.PCA, n_components=2).fit_transform(scaled, return_df=True)
reduced.columns.tolist()  # ["component_1", "component_2"]
```

### Key Components

| Name | Description |
| :--- | :--- |
| `DataScaler` | Scaler with `fit`, `transform` and `fit_transform`; returns a data frame for a data frame unless `return_df=False`. |
| `ScalingType` | `MinMax` or `Standard`. |
| `DataDimensionsReducer` | Reducer with `fit_transform` and `transform`; `return_df=True` returns a data frame with the columns `component_1`, `component_2`, ... |
| `ReducerType` | `PCA`, `ICA`, `FA`, `LDA` (needs labels), `TSNE`, `UMAP` (needs the extra `clustering`), `LLE`, `MDS`. |
| `NON_TRANSFORMABLES` | The reducers that cannot project new data after fitting (`TSNE`, `LLE`, `MDS`). |

---

## API Specification

::: stride.common
