# Exception Hierarchy

The `stride.exceptions` module defines domain exceptions for the STRIDE framework, ensuring precise error reporting and clear diagnostic messaging.

---

## Overview

All framework exceptions derive from `StrideError`. Specific subclasses are raised to indicate missing optional dependencies, invalid dimensionalities, mathematical errors, or configuration issues:

```mermaid
flowchart TD
    StrideError["StrideError\n(Base Framework Exception)"] --> OptionalDependencyError["OptionalDependencyError\n(Missing extra: shap, tensorflow, etc.)"]
    StrideError --> DriftDetectionError["DriftDetectionError\n(Detection execution failures)"]
    StrideError --> DimensionalityError["DimensionalityError\n(Invalid feature shapes, e.g. D < 2)"]
    StrideError --> DataValidationError["DataValidationError\n(Invalid content: text features, missing values)"]
    StrideError --> ConfigurationError["ConfigurationError\n(Invalid detector parameters)"]
```

```python
from stride.exceptions import (
    StrideError,
    OptionalDependencyError,
    DriftDetectionError,
    DimensionalityError,
    DataValidationError,
    ConfigurationError,
)
```

### Exception Reference

| Exception | Base Class | Trigger Condition |
| :--- | :--- | :--- |
| `StrideError` | `Exception` | Root exception for all errors raised within STRIDE. |
| `OptionalDependencyError` | `StrideError` | Raised when an optional extra (e.g. `shap`, `tensorflow`, `hdbscan`) is requested but not installed in the current environment. |
| `DriftDetectionError` | `StrideError` | Raised when drift calculations fail due to degenerate data streams or calculation divergence. |
| `DimensionalityError` | `StrideError`, `ValueError` | Raised when an input has a wrong shape: features that are not two-dimensional, windows with different numbers of features, labels of another length, or too few samples or features for the method. |
| `DataValidationError` | `StrideError`, `ValueError` | Raised when an input has the right shape but wrong content: non-numeric features, missing values, or two windows with different feature names. |
| `ConfigurationError` | `StrideError`, `ValueError` | Raised when a parameter has a value that is not allowed. |

The three validation errors are also `ValueError`, so code that catches `ValueError` keeps working. They are raised by the functions of `stride.validation`, which the analyzers built on `stride.base` use for all their inputs.

---

## API Specification

::: stride.exceptions
