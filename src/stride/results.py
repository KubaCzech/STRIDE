"""Result objects returned by the analyzers, one per layer.

- `DetectionResult` (data layer): a decision with the evidence behind it.
- `DriftDescription` (model layer): where a drift of the error rate started, was detected and ended.
- `Explanation` (explanation layer): tables and figures that describe a change, without a decision.
"""

from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import pandas as pd

from stride.exceptions import ConfigurationError, DataValidationError

if TYPE_CHECKING:
    from matplotlib.figure import Figure

__all__ = [
    "EVIDENCE_COLUMNS",
    "DetectionResult",
    "DriftDescription",
    "Explanation",
    "evidence_frame",
]

EVIDENCE_COLUMNS: tuple[str, ...] = ("class", "feature", "measure", "value", "flagged")
"""Columns that every evidence table has, in this order."""


def evidence_frame(rows: Iterable[Mapping[str, Any]] = ()) -> pd.DataFrame:
    """Build an evidence table from one mapping per measurement.

    Every row describes one measurement: for which class and feature it was taken (None when it
    concerns all classes or all features), the name of the measure, its value, and whether it
    counts as drift. Further keys, for example `p_value` or `threshold`, become further columns.

    Args:
        rows: Mappings with at least the keys of `EVIDENCE_COLUMNS`.

    Returns:
        Data frame with the columns of `EVIDENCE_COLUMNS` first; empty when no row is given.

    Raises:
        DataValidationError: If a row lacks one of the required keys.
    """
    rows = list(rows)
    for row in rows:
        missing = [column for column in EVIDENCE_COLUMNS if column not in row]
        if missing:
            raise DataValidationError(f"An evidence row lacks {', '.join(missing)}: {dict(row)!r}.")
    extra = list(dict.fromkeys(key for row in rows for key in row if key not in EVIDENCE_COLUMNS))
    frame = pd.DataFrame(rows, columns=[*EVIDENCE_COLUMNS, *extra])
    frame["flagged"] = frame["flagged"].astype(bool)
    return frame


@dataclass(frozen=True, eq=False)
class DetectionResult:
    """Decision of a data-layer analyzer and the evidence behind it.

    Attributes:
        method: Name of the analyzer that produced the result.
        drift: Whether drift was detected.
        strength: How strong the change is on the scale of the method (larger means stronger), or
            None when the method has no single number.
        threshold: Value that `strength` was compared with, or None.
        p_value: p-value of the decision, or None when the method runs no test.
        evidence: One row per measurement with the columns of `EVIDENCE_COLUMNS`. A measurement
            that could not be taken has a missing `value` and is not flagged.
        details: Further outputs that are specific to the method.

    Examples:
        >>> result = detector.detect(X_before, y_before, X_after, y_after)
        >>> result.drift
        True
        >>> result.flagged()[["class", "feature", "measure", "value"]]
    """

    method: str
    drift: bool
    strength: float | None = None
    threshold: float | None = None
    p_value: float | None = None
    evidence: pd.DataFrame = field(default_factory=evidence_frame)
    details: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        """Check the evidence table.

        Raises:
            DataValidationError: If the evidence lacks one of the required columns.
        """
        missing = [column for column in EVIDENCE_COLUMNS if column not in self.evidence.columns]
        if missing:
            raise DataValidationError(f"The evidence table lacks the column(s) {', '.join(missing)}.")
        object.__setattr__(self, "drift", bool(self.drift))

    def to_frame(self) -> pd.DataFrame:
        """Return the evidence as a data frame.

        Returns:
            A copy of the evidence table.
        """
        return self.evidence.copy()

    def flagged(self) -> pd.DataFrame:
        """Return the measurements that count as drift.

        Returns:
            The rows of the evidence table whose `flagged` is true.
        """
        return self.evidence[self.evidence["flagged"]].reset_index(drop=True)

    def summary(self) -> str:
        """Describe the result in one line.

        Returns:
            Text with the decision, the strength, the p-value and the share of flagged measurements.
        """
        parts = [f"{self.method}: {'drift' if self.drift else 'no drift'}"]
        if self.strength is not None:
            against = "" if self.threshold is None else f" (threshold {self.threshold:.3g})"
            parts.append(f"strength {self.strength:.3g}{against}")
        if self.p_value is not None:
            parts.append(f"p-value {self.p_value:.3g}")
        taken = int(self.evidence["value"].notna().sum())
        if taken:
            parts.append(f"{int(self.evidence['flagged'].sum())} of {taken} measurements flagged")
        return ", ".join(parts)

    def __repr__(self) -> str:
        """Return the summary instead of the whole evidence table."""
        return f"DetectionResult({self.summary()})"


@dataclass
class DriftDescription:
    """Represents characteristics of a detected concept drift event.

    Attributes:
        error_rate_at_warning: Error rate calculated at initial warning threshold.
        error_rate_at_detection: Error rate when drift alarm was triggered.
        drift_duration: Total count of stream samples between onset and detection.
        drift_start_index: Stream sample index pinpointing drift onset.
        drift_end_index: Stream sample index where drift concluded or stabilized.
        error_rate_at_peak: Maximum observed error rate across the drift event.
        detected_at: Stream sample index where detector emitted drift signal.
    """

    error_rate_at_warning: float | None = None
    error_rate_at_detection: float | None = None
    drift_duration: int | None = None
    drift_start_index: int | None = None
    drift_end_index: int | None = None
    error_rate_at_peak: float | None = None
    detected_at: int | None = None


@dataclass(frozen=True, eq=False)
class Explanation:
    """Description of a change by an explanation-layer analyzer: tables and figures, no decision.

    The figures are drawn on request by `plot`, so an explanation costs nothing to draw until a
    figure is asked for.

    Attributes:
        method: Name of the analyzer that produced the explanation.
        tables: Named data frames; the first one is the main table.
        details: Further outputs that are specific to the method, for example fitted models or grids.
        plotters: Named functions that draw a figure from this explanation.

    Examples:
        >>> explanation = explainer.explain(X_before, y_before, X_after, y_after)
        >>> explanation.to_frame()
        >>> fig = explanation.plot()
    """

    method: str
    tables: dict[str, pd.DataFrame] = field(default_factory=dict)
    details: dict[str, Any] = field(default_factory=dict)
    plotters: dict[str, Callable[..., "Figure"]] = field(default_factory=dict, repr=False)

    @property
    def plots(self) -> list[str]:
        """Names of the figures that `plot` can draw."""
        return list(self.plotters)

    def to_frame(self, name: str | None = None) -> pd.DataFrame:
        """Return one of the tables.

        Args:
            name: Name of the table. By default the main (first) table.

        Returns:
            A copy of the table.

        Raises:
            ConfigurationError: If there is no table of that name, or no table at all.
        """
        return self._pick(self.tables, name, "table").copy()

    def plot(self, name: str | None = None, **kwargs: Any) -> "Figure":
        """Draw one of the figures.

        Args:
            name: Name of the figure, one of `plots`. By default the first one.
            **kwargs: Options passed on to the plotting function.

        Returns:
            The Matplotlib figure. It is not shown.

        Raises:
            ConfigurationError: If there is no figure of that name, or no figure at all.
        """
        return self._pick(self.plotters, name, "figure")(self, **kwargs)

    @staticmethod
    def _pick(items: Mapping[str, Any], name: str | None, kind: str) -> Any:
        if not items:
            raise ConfigurationError(f"This explanation has no {kind}.")
        if name is None:
            return next(iter(items.values()))
        if name not in items:
            raise ConfigurationError(f"There is no {kind} named {name!r}; available: {', '.join(items)}.")
        return items[name]

    def __repr__(self) -> str:
        """Return the names of the tables and figures instead of their content."""
        return f"Explanation({self.method}: tables {list(self.tables)}, figures {self.plots})"
