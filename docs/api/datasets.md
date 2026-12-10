# Datasets & Stream Generators

The `stride.datasets` subpackage provides labelled data streams with a known drift: synthetic generators, semi-synthetic streams spliced from two real datasets (Shaker protocol), a real-world stream of River, and files that were uploaded and saved.

---

## The contract

Every dataset is a `BaseDataset` and follows the convention of the analyzers: **the parameters go to the constructor, one method does the work.**

```python
from stride.datasets import HyperplaneDriftDataset

dataset = HyperplaneDriftDataset(n_samples_before=500, n_samples_after=500, n_features=3, random_seed=42)
X, y = dataset.generate()

print(X.shape, list(X.columns), y.name)
```

| Part | Rule |
| :--- | :--- |
| Parameters | Arguments of the constructor, stored unchanged under their own names. `get_params()` returns them, `set_params(**params)` changes them, `default_params()` (on the class) lists the defaults. |
| `generate()` | Returns `(X, y)`: `X` is a `pandas.DataFrame` with one row per sample in the order of the stream, string column names and the index `0, 1, ...`; `y` is a `pandas.Series` with the label of every row and the same index. |
| `generate(**overrides)` | Keyword arguments replace parameters for that one call and leave the object unchanged. |
| Reproducibility | The same parameters give the same stream. Every built-in generator has a `random_seed`. |
| Errors | A parameter that the dataset does not have, or a value that is not allowed, raises `ConfigurationError` (a `ValueError`). |
| Names | `name` is the key in the registry `DATASETS`; `display_name` is a label for reports and user interfaces. |

The registry holds one object of every built-in dataset with its default parameters. `get_dataset` returns it, and parameters passed to `generate` do not change it:

```python
from stride.datasets import DATASETS, get_dataset

print(sorted(DATASETS)[:3])

X, y = get_dataset("sea_drift").generate(n_samples_before=300, n_samples_after=300)
print(len(X), get_dataset("sea_drift").get_params()["n_samples_before"])
```

A misspelt parameter is an error instead of a silently ignored argument:

```python
from stride.exceptions import ConfigurationError

try:
    get_dataset("sea_drift").generate(n_sampels_before=300)
except ConfigurationError as error:
    print(error)
```

---

## Built-in datasets

Two families share their parameters.

**Streams with one drift** take `n_samples_before`, `n_samples_after`, `drift_width` (the width of the transition in samples; small widths give an abrupt drift) and `random_seed`.

| Class | Key | Stream |
| :--- | :--- | :--- |
| `SeaDriftDataset` | `sea_drift` | SEA generator of River, drifting from variant 0 to variant 3. |
| `HyperplaneDriftDataset` | `hyperplane_drift` | Hyperplane generator of River, two concepts with the same seed. |
| `LinearWeightInversionDriftDataset` | `linear_weight_inversion_drift` | Stable uniform features; the weights of some features in a linear score change sign. |
| `RBFDriftDataset` | `rbf_drift` | Four Gaussian clusters in four dimensions whose classes swap. |

**Streams with several drifts** extend `MultiWindowDataset` and take `num_windows`, `window_length` (the stream has `num_windows * window_length` samples), `drift_positions` (a sequence of sample positions), `drift_duration` and `random_seed`. They are built on the generators of `protree`. Without `drift_positions` the generator places one drift at sample 500.

| Class | Key | Stream |
| :--- | :--- | :--- |
| `SeaMultiWindowDataset` | `sea_multi_window` | SEA: three features, the label is a threshold on the sum of two. |
| `RbfMultiWindowDataset` | `rbf_multi_window` | Random RBF: samples around centroids, each centroid with a class. |
| `SineMultiWindowDataset` | `sine_multi_window` | Four sine features and two noise features; another pair becomes informative at a drift. |
| `PlaneMultiWindowDataset` | `plane_multi_window` | Three uniform features; the separating line rotates by 90 degrees at a drift. |
| `RandomTreeMultiWindowDataset` | `random_tree_multi_window` | Labels from a random decision tree; the classes swap at a drift. |
| `MixedMultiWindowDataset` | `mixed_multi_window` | Mixed generator of River: two boolean and two numeric features. |
| `StaggerMultiWindowDataset` | `stagger_multi_window` | STAGGER generator of River: three categorical features, one-hot encoded. |

```python
from stride.datasets import PlaneMultiWindowDataset

stream = PlaneMultiWindowDataset(num_windows=6, window_length=200, drift_positions=[400, 800])
X, y = stream.generate()
print(X.shape)
```

**Other datasets**

| Class | Stream |
| :--- | :--- |
| `RiverDataset` | A block of consecutive samples of a real-world dataset of River; `"Electricity"` (Elec2) is registered as `electricity_drift`. River downloads the data on the first call. |
| `SemiSyntheticDriftDataset` | Two empirical datasets spliced under the Shaker protocol (*Shaker & Hüllermeier, 2015*), with ground-truth drift points. Built from `FeatureMatcher` (feature alignment) and `DriftBlender` (abrupt, gradual, incremental or recurring schedule). |
| `ImportedCSVDataset` | A CSV file saved in a `DatasetRegistry`, read in the order of its rows. |

The column names differ between the families for historical reasons: the streams with one drift name their features `X1, X2, ...` and their labels `Y` (`RBFDriftDataset`: `x1, ...` and `target`), the streams with several drifts use `x0, x1, ...` and `target`. Code that works with a stream should take the names from `X.columns` and `y.name`.

---

## Writing a dataset

A dataset stores its parameters in `__init__` and implements `name` and `_generate`; `generate`, the handling of parameters and the checks of the result come from `BaseDataset`.

```python
import numpy as np
import pandas as pd

from stride.datasets import BaseDataset


class MeanShiftDataset(BaseDataset):
    """One Gaussian feature whose mean moves at the drift."""

    def __init__(self, n_samples: int = 200, shift: float = 2.0, random_seed: int = 0) -> None:
        self.n_samples = n_samples
        self.shift = shift
        self.random_seed = random_seed

    @property
    def name(self) -> str:
        return "mean_shift"

    def _generate(self) -> tuple[pd.DataFrame, pd.Series]:
        rng = np.random.default_rng(self.random_seed)
        values = rng.normal(size=2 * self.n_samples)
        values[self.n_samples :] += self.shift
        return pd.DataFrame({"value": values}), pd.Series((values > 0).astype(int), name="label")


dataset = MeanShiftDataset()
X, y = dataset.generate(shift=3.0)
print(dataset.display_name, MeanShiftDataset.default_params(), X.shape)
```

---

## API Specification

::: stride.datasets
