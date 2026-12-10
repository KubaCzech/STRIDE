"""The contract of the STRIDE datasets: parameters in the constructor, the stream from `generate`."""

import copy
import inspect
from abc import ABC, abstractmethod
from typing import Any

import pandas as pd

from stride.exceptions import ConfigurationError, DataValidationError

__all__ = ["BaseDataset"]


class BaseDataset(ABC):
    """A labelled data stream that is generated or loaded on request.

    A dataset follows the convention of the analyzers. Its parameters are arguments of the
    constructor and are kept unchanged under their own names; one method, `generate`, does the work
    and returns the stream:

    - `X` is a `pandas.DataFrame` with one row per sample, in the order of the stream, with string
      column names and the index `0, 1, ...`.
    - `y` is a `pandas.Series` with the label of every row of `X` and the same index.

    The same parameters give the same stream on every call. `generate` accepts parameters as keyword
    arguments too; they replace the parameters of the object for that one call, so the registered
    default objects can be used without building a new one:

        X, y = HyperplaneDriftDataset(n_features=3).generate()
        X, y = get_dataset("hyperplane_drift").generate(n_features=3)

    A parameter that the dataset does not have raises `ConfigurationError`.

    A subclass stores its parameters in `__init__` and implements `name` and `_generate`.
    """

    _fixed_arguments: tuple[str, ...] = ()
    """Arguments of the constructor that identify the dataset and are not parameters of the stream."""

    @property
    @abstractmethod
    def name(self) -> str:
        """Identifier of the dataset; its key in the registry `DATASETS`."""

    @property
    def display_name(self) -> str:
        """Label for reports and user interfaces; built from `name` unless a subclass sets it."""
        return self.name.replace("_", " ").title()

    @classmethod
    def _param_names(cls) -> list[str]:
        """Return the names of the parameters of the stream, in the order of the constructor."""
        parameters = inspect.signature(cls.__init__).parameters.values()
        return [
            parameter.name
            for parameter in parameters
            if parameter.name != "self"
            and parameter.kind is inspect.Parameter.POSITIONAL_OR_KEYWORD
            and parameter.name not in cls._fixed_arguments
        ]

    @classmethod
    def default_params(cls) -> dict[str, Any]:
        """Return the parameters of the stream with their default values.

        An application can build a form for the dataset from this.

        Returns:
            Mapping from parameter name to default value, in the order of the constructor.
        """
        parameters = inspect.signature(cls.__init__).parameters
        return {name: parameters[name].default for name in cls._param_names()}

    def get_params(self) -> dict[str, Any]:
        """Return the parameters of the stream with the values of this object.

        Returns:
            Mapping from parameter name to value, in the order of the constructor.
        """
        return {name: getattr(self, name) for name in self._param_names()}

    def set_params(self, **params: Any) -> "BaseDataset":
        """Set parameters of the stream.

        Args:
            **params: New values by parameter name.

        Returns:
            The dataset itself.

        Raises:
            ConfigurationError: If the dataset has no parameter of a given name.
        """
        valid = self._param_names()
        unknown = sorted(set(params) - set(valid))
        if unknown:
            raise ConfigurationError(
                f"{type(self).__name__} has no parameter {', '.join(repr(name) for name in unknown)}. "
                f"Its parameters are: {', '.join(valid) if valid else 'none'}."
            )
        for name, value in params.items():
            setattr(self, name, value)
        return self

    def generate(self, **overrides: Any) -> tuple[pd.DataFrame, pd.Series]:
        """Generate or load the stream.

        Args:
            **overrides: Parameters that replace those of the object for this call only.

        Returns:
            Tuple `(X, y)`: the features as a data frame with string column names and the labels as
            a series, both in the order of the stream and indexed `0, 1, ...`.

        Raises:
            ConfigurationError: If the dataset has no parameter of a given name, or the value of a
                parameter is not allowed.
            DataValidationError: If the dataset produced features and labels of different length.
        """
        dataset = copy.copy(self).set_params(**overrides) if overrides else self
        X, y = dataset._generate()
        return _as_stream(X, y, type(self).__name__)

    @abstractmethod
    def _generate(self) -> tuple[pd.DataFrame, pd.Series]:
        """Build the stream from the parameters of the object."""


def _as_stream(X: pd.DataFrame, y: pd.Series, source: str) -> tuple[pd.DataFrame, pd.Series]:
    """Bring the result of a dataset to the form that `BaseDataset.generate` promises."""
    if not isinstance(X, pd.DataFrame) or not isinstance(y, pd.Series):
        raise DataValidationError(
            f"{source} must produce a DataFrame and a Series; got {type(X).__name__} and {type(y).__name__}."
        )
    if len(X) != len(y):
        raise DataValidationError(f"{source} produced {len(X)} rows of features and {len(y)} labels.")
    if any(not isinstance(column, str) for column in X.columns):
        X = X.rename(columns=str)
    expected = pd.RangeIndex(len(X))
    if not X.index.equals(expected):
        X = X.reset_index(drop=True)
    if not y.index.equals(expected):
        y = y.reset_index(drop=True)
    return X, y
