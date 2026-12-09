"""Base classes of the drift analyzers.

Every analyzer of STRIDE is put together from three parts:

- `DriftAnalyzer`, the common base: its name, its layers and its parameters;
- one class for the shape of its input: `WindowPairAnalyzer` (two windows), `StreamAnalyzer` (one
  element at a time) or `WindowSequenceAnalyzer` (many windows);
- one mixin for every layer it belongs to: `DataLayerMixin`, `ModelLayerMixin` and
  `ExplanationLayerMixin`. The mixins are listed first, as in scikit-learn.

Two rules hold for all of them. Parameters go into the constructor and data into the method, so
one configured analyzer is reused for any number of inputs. Results are objects (`stride.results`)
that the method returns and the analyzer keeps in an attribute with a trailing underscore.

Examples:
    A data-layer analyzer for two windows:

    >>> class MeanShiftDetector(DataLayerMixin, WindowPairAnalyzer):
    ...     def __init__(self, threshold: float = 0.5) -> None:
    ...         self.threshold = threshold
    ...
    ...     def detect(self, X_before, y_before, X_after, y_after) -> DetectionResult:
    ...         windows = self._validate_windows(X_before, y_before, X_after, y_after)
    ...         shift = (windows.X_after.mean() - windows.X_before.mean()).abs()
    ...         evidence = evidence_frame(
    ...             {"class": None, "feature": f, "measure": "mean shift", "value": v, "flagged": v > self.threshold}
    ...             for f, v in shift.items()
    ...         )
    ...         self.result_ = DetectionResult(self.name, drift=bool(evidence["flagged"].any()), evidence=evidence)
    ...         return self.result_
    >>> MeanShiftDetector.layers()
    (<Layer.DATA: 'data'>,)
"""

import inspect
import re
from abc import ABC, abstractmethod
from collections.abc import Iterable, Sequence
from enum import Enum
from typing import Any, ClassVar

from sklearn.base import BaseEstimator

from stride.results import DetectionResult, DriftDescription, Explanation
from stride.validation import WindowPair, WindowSequence, check_window_pair, check_window_sequence

__all__ = [
    "DataLayerMixin",
    "DriftAnalyzer",
    "ExplanationLayerMixin",
    "Layer",
    "ModelLayerMixin",
    "StreamAnalyzer",
    "WindowPairAnalyzer",
    "WindowSequenceAnalyzer",
]


class Layer(str, Enum):
    """The three levels on which STRIDE analyses concept drift."""

    DATA = "data"
    """Changes of the data: statistics, tests and clusters of the features per class."""

    MODEL = "model"
    """Changes of the performance of a model: its error rate along the stream."""

    EXPLANATION = "explanation"
    """Descriptions of what changed: decision boundaries, feature importance, prototypes."""


def _words(class_name: str) -> list[str]:
    """Split a class name into its words, keeping acronyms together (`DualADWIN` gives Dual, ADWIN)."""
    spaced = re.sub(r"(.)([A-Z][a-z]+)", r"\1 \2", class_name)
    return re.sub(r"([a-z0-9])([A-Z])", r"\1 \2", spaced).split()


class DriftAnalyzer(BaseEstimator, ABC):
    """Common base of every analyzer: identity, layers and parameters.

    The parameters are handled as in scikit-learn: the constructor takes keyword arguments with
    defaults and only stores them, so `get_params`, `set_params`, `sklearn.base.clone` and a
    readable `repr` work for every analyzer. The class does not handle data.

    Attributes:
        name: Identifier of the analyzer in snake case. Derived from the class name unless the
            class sets it.
        display_name: Name for people. Derived from the class name unless the class sets it.
    """

    name: ClassVar[str]
    display_name: ClassVar[str]

    def __init_subclass__(cls, **kwargs: Any) -> None:
        """Give the subclass a name and a display name unless it defines them."""
        super().__init_subclass__(**kwargs)
        words = _words(cls.__name__)
        if "name" not in cls.__dict__:
            cls.name = "_".join(word.lower() for word in words)
        if "display_name" not in cls.__dict__:
            cls.display_name = " ".join(words)

    @classmethod
    def layers(cls) -> tuple[Layer, ...]:
        """Return the layers the analyzer belongs to, collected from its mixins.

        Returns:
            The layers in the order data, model, explanation; empty for a class without a layer
            mixin.
        """
        found = {klass.__dict__["_stride_layer"] for klass in cls.__mro__ if "_stride_layer" in klass.__dict__}
        return tuple(layer for layer in Layer if layer in found)

    @classmethod
    def default_params(cls) -> dict[str, Any]:
        """Return the parameters of the constructor with their default values.

        An application can build a form for the analyzer from this before any data exist.

        Returns:
            Mapping from parameter name to default value, in the order of the constructor.
        """
        parameters = inspect.signature(cls.__init__).parameters.values()
        return {
            parameter.name: parameter.default
            for parameter in parameters
            if parameter.name != "self" and parameter.kind is inspect.Parameter.POSITIONAL_OR_KEYWORD
        }


class WindowPairAnalyzer(DriftAnalyzer):
    """Base of the analyzers that compare two windows: a reference window and a detection window.

    It holds what these analyzers share: the validation of the two windows, their conversion to
    data frames with the same columns, the feature names and the list of classes, including
    classes that are missing from one window and labels that are not numbers.

    Attributes:
        feature_names_in_: Names of the features of the last validated windows.
        n_features_in_: Number of those features.
        classes_: Labels found in either of the last validated windows, sorted.
    """

    feature_names_in_: list[str]
    n_features_in_: int
    classes_: list[Any]

    def _validate_windows(
        self,
        X_before: Any,
        y_before: Any,
        X_after: Any,
        y_after: Any,
        *,
        feature_names: Sequence[str] | None = None,
        min_samples: int = 1,
        min_features: int = 1,
        allow_nan: bool = False,
    ) -> WindowPair:
        """Validate the two windows and remember their features and classes.

        Args:
            X_before: Features of the reference window, of shape `(n_samples, n_features)`.
            y_before: Labels of the reference window.
            X_after: Features of the detection window.
            y_after: Labels of the detection window.
            feature_names: Names to give to the features of both windows.
            min_samples: Smallest allowed number of samples per window.
            min_features: Smallest allowed number of features.
            allow_nan: Whether missing feature values are accepted.

        Returns:
            The validated windows. The inputs are not changed.

        Raises:
            DimensionalityError: If a window has a wrong shape, or the windows differ in the number
                of features.
            DataValidationError: If a window has wrong content, or the windows have different
                feature names.
        """
        windows = check_window_pair(
            X_before,
            y_before,
            X_after,
            y_after,
            feature_names=feature_names,
            min_samples=min_samples,
            min_features=min_features,
            allow_nan=allow_nan,
        )
        self.feature_names_in_ = list(windows.feature_names)
        self.n_features_in_ = windows.n_features
        self.classes_ = list(windows.classes)
        return windows


class StreamAnalyzer(DriftAnalyzer):
    """Base of the analyzers that process a stream one element at a time.

    A subclass implements `update` and `reset`. The constructor of a stream analyzer may call
    `reset` to build its state, so that a new object is ready for `update`.
    """

    @abstractmethod
    def update(self, x: Any) -> None:
        """Process the next element of the stream.

        Args:
            x: The element, for example the error of a prediction (0 or 1).
        """

    @abstractmethod
    def reset(self) -> None:
        """Forget everything seen so far and start anew with the current parameters."""

    def set_params(self, **params: Any) -> "StreamAnalyzer":
        """Set parameters and reset the analyzer, because its state was built with the old ones.

        Args:
            **params: Parameters of the constructor.

        Returns:
            The analyzer itself.
        """
        super().set_params(**params)
        self.reset()
        return self

    def process(self, stream: Iterable[Any]) -> list[int]:
        """Reset the analyzer, feed it a whole stream and collect where it reported drift.

        Args:
            stream: The elements in the order of arrival.

        Returns:
            Positions (starting at 0) of the elements at which `drift_detected` was true.
        """
        self.reset()
        detections = []
        for position, x in enumerate(stream):
            self.update(x)
            if getattr(self, "drift_detected", False):
                detections.append(position)
        return detections


class WindowSequenceAnalyzer(DriftAnalyzer):
    """Base of the analyzers that work on a stream cut into many windows.

    Attributes:
        feature_names_in_: Names of the features of the last validated stream.
        n_features_in_: Number of those features.
        classes_: Labels found in the last validated stream, sorted.
        n_windows_: Number of windows of the last validated stream.
    """

    feature_names_in_: list[str]
    n_features_in_: int
    classes_: list[Any]
    n_windows_: int

    def _split_windows(
        self,
        X: Any,
        y: Any,
        window_size: int,
        *,
        feature_names: Sequence[str] | None = None,
        min_windows: int = 2,
        allow_nan: bool = False,
    ) -> WindowSequence:
        """Validate a stream, cut it into consecutive windows and remember its features and classes.

        Args:
            X: Features of the stream, in the order of arrival.
            y: Labels of the stream.
            window_size: Number of samples per window.
            feature_names: Names to give to the features.
            min_windows: Smallest allowed number of complete windows.
            allow_nan: Whether missing feature values are accepted.

        Returns:
            The validated windows. Samples at the end that do not fill a window are left out.

        Raises:
            ConfigurationError: If `window_size` is not a positive integer.
            DimensionalityError: If the stream has a wrong shape or is too short.
            DataValidationError: If the stream has wrong content.
        """
        sequence = check_window_sequence(
            X, y, window_size, feature_names=feature_names, min_windows=min_windows, allow_nan=allow_nan
        )
        self.feature_names_in_ = list(sequence.feature_names)
        self.n_features_in_ = len(sequence.feature_names)
        self.classes_ = list(sequence.classes)
        self.n_windows_ = len(sequence)
        return sequence


class DataLayerMixin(ABC):
    """Contract of the data layer: `detect` decides whether the data have drifted.

    Attributes:
        result_: The result of the last call of `detect`.
    """

    _stride_layer: ClassVar[Layer] = Layer.DATA
    result_: DetectionResult

    @abstractmethod
    def detect(self, *args: Any, **kwargs: Any) -> DetectionResult:
        """Decide whether the given data have drifted.

        A subclass names its inputs: `detect(X_before, y_before, X_after, y_after)` for two windows.

        Returns:
            The decision with its evidence, also kept as `result_`.
        """


class ModelLayerMixin(ABC):
    """Contract of the model layer: the signals of a detector on the errors of a model, as in river."""

    _stride_layer: ClassVar[Layer] = Layer.MODEL

    @property
    @abstractmethod
    def drift_detected(self) -> bool:
        """Whether drift was detected at the last processed element."""

    @property
    @abstractmethod
    def warning_detected(self) -> bool:
        """Whether the warning level was reached at the last processed element."""

    @abstractmethod
    def describe(self) -> DriftDescription | None:
        """Describe the last detected drift.

        Returns:
            The description, or None when no drift has been detected yet.
        """


class ExplanationLayerMixin(ABC):
    """Contract of the explanation layer: `explain` describes what changed and takes no decision.

    Attributes:
        explanation_: The result of the last call of `explain`.
    """

    _stride_layer: ClassVar[Layer] = Layer.EXPLANATION
    explanation_: Explanation

    @abstractmethod
    def explain(self, *args: Any, **kwargs: Any) -> Explanation:
        """Describe how the given data, or a model trained on them, have changed.

        A subclass names its inputs: `explain(X_before, y_before, X_after, y_after)` for two windows.

        Returns:
            Tables and figures, also kept as `explanation_`.
        """
