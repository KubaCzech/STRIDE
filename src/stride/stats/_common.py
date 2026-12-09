"""Code shared by the two data-layer detectors that compare windows per class and feature."""

from collections.abc import Iterable, Sequence
from enum import Enum
from typing import Any, TypeVar

import pandas as pd

from stride.exceptions import ConfigurationError, DriftDetectionError
from stride.results import DetectionResult
from stride.validation import check_in_range

_Measure = TypeVar("_Measure", bound=Enum)


def resolve_measures(requested: Any, enum_class: type[_Measure], name: str) -> list[_Measure]:
    """Turn the requested measures into a list of enum members without repetitions.

    A measure is given as a member of the enum or as its text value; several are given as a
    sequence. The member `All`, or the text `"all"`, stands for every measure.

    Args:
        requested: One measure or a sequence of measures.
        enum_class: Enum of the measures; its member `All` is not a measure itself.
        name: Name of the parameter, for the message.

    Returns:
        The measures in the order of the request (in the order of the enum for `All`).

    Raises:
        ConfigurationError: If a measure is unknown or none is requested.
    """
    everything = enum_class["All"]
    every = [member for member in enum_class if member is not everything]
    items = list(requested) if isinstance(requested, Iterable) and not isinstance(requested, str) else [requested]
    resolved: list[_Measure] = []
    for item in items:
        try:
            member = item if isinstance(item, enum_class) else enum_class(item)
        except ValueError:
            allowed = ", ".join(repr(member.value) for member in enum_class)
            raise ConfigurationError(f"{name} must be chosen from {allowed}; got {item!r}.") from None
        for measure in every if member is everything else [member]:
            if measure not in resolved:
                resolved.append(measure)
    if not resolved:
        raise ConfigurationError(f"{name} must name at least one measure.")
    return resolved


def check_decision_thresholds(drift_thr: float, decision_thr: float) -> None:
    """Check the two shares that turn flagged measurements into a decision.

    Raises:
        ConfigurationError: If a share lies outside [0, 1].
    """
    check_in_range(drift_thr, "drift_thr", low=0, high=1)
    check_in_range(decision_thr, "decision_thr", low=0, high=1)


def decide(
    method: str,
    evidence: pd.DataFrame,
    measures: Sequence[str],
    drift_thr: float,
    decision_thr: float,
    details: dict[str, Any] | None = None,
) -> DetectionResult:
    """Turn the flagged measurements into the decision of a detector.

    A measure signals drift when more than `drift_thr` of its measurements are flagged, and the
    detector reports drift when more than `decision_thr` of the measures signal it. Measures
    without a measurement do not take part, and neither do measurements whose value is missing
    (for example the standard deviation of a class with one sample).

    Args:
        method: Name of the detector.
        evidence: One row per measurement.
        measures: Names of the requested measures.
        drift_thr: Share of flagged measurements above which a measure signals drift.
        decision_thr: Share of signalling measures above which the detector reports drift.
        details: Further outputs of the detector to keep with the result.

    Returns:
        The result; its `details["measures"]` holds one row per measure.

    Raises:
        DriftDetectionError: If no measure could be evaluated.
    """
    rows = []
    for measure in measures:
        flags = evidence.loc[(evidence["measure"] == measure) & evidence["value"].notna(), "flagged"]
        share = float(flags.mean()) if len(flags) else float("nan")
        rows.append(
            {
                "measure": measure,
                "n_evaluated": len(flags),
                "n_flagged": int(flags.sum()),
                "flagged_share": share,
                "drift": bool(len(flags) and share > drift_thr),
            }
        )
    table = pd.DataFrame(rows)
    evaluated = table[table["n_evaluated"] > 0]
    if evaluated.empty:
        raise DriftDetectionError(
            f"{method} could not compare the windows: no class has samples in both of them. "
            "A class that appears or disappears is a change of the class distribution."
        )
    strength = float(evaluated["drift"].mean())
    return DetectionResult(
        method=method,
        drift=strength > decision_thr,
        strength=strength,
        threshold=float(decision_thr),
        evidence=evidence,
        details={"measures": table, **(details or {})},
    )
