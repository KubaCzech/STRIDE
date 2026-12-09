"""Descriptive statistics drift detection across features and class conditional distributions."""

from collections.abc import Sequence
from enum import Enum
from typing import Any

import numpy as np
import pandas as pd

from stride.base import DataLayerMixin, WindowPairAnalyzer
from stride.results import DetectionResult, evidence_frame
from stride.validation import WindowPair, check_in_range, check_option, check_window_pair

from ._common import check_decision_thresholds, decide, resolve_measures

__all__ = [
    "DescriptiveStatisticsDetector",
    "StatisticsType",
    "class_statistics",
    "relative_change",
]

_FEATURE_STATISTICS = ("mean", "std", "min", "max", "median")


class StatisticsType(Enum):
    """Supported descriptive summary statistics."""

    Mean = "mean"
    StandardDeviation = "std"
    Min = "min"
    Max = "max"
    Median = "median"
    ImbalanceRatio = "imbalance_ratio"
    All = "all"


def relative_change(before: float, after: float) -> float:
    r"""Return the change of a value relative to its size before.

    $$\Delta = \frac{v_{\text{after}} - v_{\text{before}}}{|v_{\text{before}}|}$$

    Args:
        before: Value in the reference window.
        after: Value in the detection window.

    Returns:
        The signed relative change: 0.25 is an increase by 25 %. When `before` is 0 the change is
        0 for an unchanged value and infinite otherwise; it is `nan` when a value is missing.
    """
    if np.isnan(before) or np.isnan(after):
        return float("nan")
    if before == 0:
        return 0.0 if after == 0 else float(np.copysign(np.inf, after))
    return float((after - before) / abs(before))


def _class_statistics(windows: WindowPair, statistics: Sequence[str]) -> pd.DataFrame:
    before = windows.X_before.groupby(windows.y_before).agg(list(statistics))
    after = windows.X_after.groupby(windows.y_after).agg(list(statistics))
    rows = [
        {
            "class": label,
            "feature": feature,
            "statistic": statistic,
            "before": float(before.at[label, (feature, statistic)]) if label in before.index else float("nan"),
            "after": float(after.at[label, (feature, statistic)]) if label in after.index else float("nan"),
        }
        for label in windows.classes
        for feature in windows.feature_names
        for statistic in statistics
    ]
    return pd.DataFrame(rows, columns=["class", "feature", "statistic", "before", "after"])


def class_statistics(
    X_before: Any,
    y_before: Any,
    X_after: Any,
    y_after: Any,
    statistics: Sequence[str] = ("mean", "median", "std"),
) -> pd.DataFrame:
    """Compute descriptive statistics of every feature within every class, for both windows.

    Args:
        X_before: Features of the reference window, of shape `(n_samples, n_features)`.
        y_before: Labels of the reference window.
        X_after: Features of the detection window.
        y_after: Labels of the detection window.
        statistics: Statistics to compute, chosen from `"mean"`, `"std"`, `"min"`, `"max"` and
            `"median"`.

    Returns:
        One row per class, feature and statistic with the columns `class`, `feature`, `statistic`,
        `before` and `after`. A value is `nan` when the class is missing from that window.

    Raises:
        ConfigurationError: If a statistic is unknown.
        DimensionalityError: If a window has a wrong shape.
        DataValidationError: If a window has wrong content.
    """
    for statistic in statistics:
        check_option(statistic, _FEATURE_STATISTICS, "statistics")
    return _class_statistics(check_window_pair(X_before, y_before, X_after, y_after), statistics)


class DescriptiveStatisticsDetector(DataLayerMixin, WindowPairAnalyzer):
    r"""Detect data drift from changes of descriptive statistics within every class.

    For every class and every feature, the detector computes the chosen statistics (mean, standard
    deviation, minimum, maximum, median) in the reference window and in the detection window, and
    their relative change
    $\Delta = (v_{\text{after}} - v_{\text{before}}) / |v_{\text{before}}|$. The imbalance ratio
    compares the share of every class in the two windows in the same way. A class without samples
    in one of the windows has no relative change of its feature statistics: these measurements
    stay in the evidence with a missing value and do not take part in the decision.

    The decision has three steps:

    1. a measurement is flagged when $|\Delta| >$ `thr`, so decreases count like increases;
    2. a statistic signals drift when more than `drift_thr` of its measurements are flagged;
    3. the detector reports drift when more than `decision_thr` of the statistics signal it.

    The relative change is unstable for statistics close to zero, for example the mean of a
    standardized feature. Use the detector on features in their original units, or leave the
    location statistics out for centred features.

    Attributes:
        result_: The result of the last call of `detect`.
        feature_names_in_: Names of the features of the last compared windows.
        classes_: Labels found in either of the last compared windows.

    Examples:
        >>> detector = DescriptiveStatisticsDetector(statistics=["mean", "std"], thr=0.25)
        >>> result = detector.detect(X_before, y_before, X_after, y_after)
        >>> result.drift
        True
        >>> result.flagged()[["class", "feature", "measure", "value"]]
    """

    def __init__(
        self,
        statistics: StatisticsType | str | Sequence[StatisticsType | str] = StatisticsType.All,
        thr: float = 0.2,
        drift_thr: float = 0.2,
        decision_thr: float = 0.4,
    ) -> None:
        """Configure the detector.

        Args:
            statistics: Statistics to evaluate: members of `StatisticsType` or their text values,
                one or several. `StatisticsType.All` evaluates all six.
            thr: Relative change above which a measurement is flagged (0.2 is 20 %).
            drift_thr: Share of flagged measurements above which a statistic signals drift. With 0
                a single flagged measurement is enough.
            decision_thr: Share of signalling statistics above which the detector reports drift.
        """
        self.statistics = statistics
        self.thr = thr
        self.drift_thr = drift_thr
        self.decision_thr = decision_thr

    def detect(self, X_before: Any, y_before: Any, X_after: Any, y_after: Any) -> DetectionResult:
        """Compare the descriptive statistics of two windows.

        Args:
            X_before: Features of the reference window, of shape `(n_samples, n_features)`.
            y_before: Labels of the reference window.
            X_after: Features of the detection window.
            y_after: Labels of the detection window.

        Returns:
            The decision, also kept as `result_`. Its evidence has one row per class, feature and
            statistic: `value` is the relative change, and the columns `before` and `after` hold
            the statistic in the two windows. Rows of the imbalance ratio have no feature. `value`
            is missing where a statistic does not exist in one of the windows.
            `strength` is the share of statistics that signal drift, and `details["measures"]`
            lists that signal per statistic.

        Raises:
            ConfigurationError: If a parameter has a value that is not allowed.
            DimensionalityError: If a window has a wrong shape.
            DataValidationError: If a window has wrong content.
            DriftDetectionError: If no statistic can be compared, because no class has samples in
                both windows and the imbalance ratio is not among the statistics.
        """
        statistics = [member.value for member in resolve_measures(self.statistics, StatisticsType, "statistics")]
        check_in_range(self.thr, "thr", low=0)
        check_decision_thresholds(self.drift_thr, self.decision_thr)
        windows = self._validate_windows(X_before, y_before, X_after, y_after)

        rows = []
        feature_statistics = [statistic for statistic in statistics if statistic != StatisticsType.ImbalanceRatio.value]
        if feature_statistics:
            for row in _class_statistics(windows, feature_statistics).itertuples(index=False):
                rows.append(self._measurement(row[0], row.feature, row.statistic, row.before, row.after))
        if StatisticsType.ImbalanceRatio.value in statistics:
            for label in windows.classes:
                share_before = float(np.mean(windows.y_before == label))
                share_after = float(np.mean(windows.y_after == label))
                rows.append(self._measurement(label, None, StatisticsType.ImbalanceRatio.value, share_before, share_after))

        self.result_ = decide(self.name, evidence_frame(rows), statistics, self.drift_thr, self.decision_thr)
        return self.result_

    def _measurement(self, label: Any, feature: str | None, measure: str, before: float, after: float) -> dict[str, Any]:
        change = relative_change(before, after)
        return {
            "class": label,
            "feature": feature,
            "measure": measure,
            "value": change,
            "flagged": bool(abs(change) > self.thr),
            "before": before,
            "after": after,
        }
