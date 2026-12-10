"""Domain exceptions for the STRIDE framework."""

__all__ = [
    "ConfigurationError",
    "DataValidationError",
    "DimensionalityError",
    "DriftDetectionError",
    "OptionalDependencyError",
    "StrideError",
]


class StrideError(Exception):
    """Base exception for all STRIDE errors."""


class OptionalDependencyError(StrideError):
    """Raised when an optional dependency (e.g. tensorflow, shap) is missing."""

    def __init__(
        self,
        package_name: str,
        feature_name: str | None = None,
        extra_name: str | None = None,
    ) -> None:
        """Initialize the missing dependency error.

        Args:
            package_name: Name of the missing PyPI dependency package.
            feature_name: High-level feature requiring the dependency.
            extra_name: Optional install extra target (e.g. `stride-xai[xai]`).
        """
        if feature_name is None:
            super().__init__(package_name)
            self.package_name = package_name
            self.feature_name = ""
            self.extra_name = ""
        else:
            self.package_name = package_name
            self.feature_name = feature_name
            self.extra_name = extra_name or package_name
            super().__init__(
                f"Feature '{feature_name}' requires optional dependency '{package_name}'. "
                f"Install it using: pip install stride-xai[{self.extra_name}] or pip install {package_name}"
            )


class DriftDetectionError(StrideError):
    """Raised when a drift computation fails on data that passed validation."""


class DimensionalityError(StrideError, ValueError):
    """Raised when an input has a wrong shape.

    Examples: features that are not two-dimensional, windows with different numbers of features,
    labels whose number differs from the number of samples, or too few samples or features for
    the method. It is also a `ValueError`.
    """


class DataValidationError(StrideError, ValueError):
    """Raised when an input has the right shape but wrong content.

    Examples: non-numeric features, missing values, or two windows with different feature names.
    It is also a `ValueError`.
    """


class ConfigurationError(StrideError, ValueError):
    """Raised when a parameter has a value that is not allowed. It is also a `ValueError`."""
