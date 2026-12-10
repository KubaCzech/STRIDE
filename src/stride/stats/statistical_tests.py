"""Statistical hypothesis testing and distance metrics for data drift detection."""

import inspect
import warnings
from collections.abc import Sequence
from enum import Enum
from typing import Any

import numpy as np
import pandas as pd
from scipy.spatial.distance import jensenshannon
from scipy.special import rel_entr
from scipy.stats import anderson_ksamp, ks_2samp, wasserstein_distance

from stride.base import DataLayerMixin, WindowPairAnalyzer
from stride.common import DataScaler, ScalingType
from stride.results import DetectionResult, evidence_frame
from stride.validation import check_in_range

from ._common import check_decision_thresholds, decide, resolve_measures

__all__ = [
    "StatisticalTestType",
    "StatisticalTestsDetector",
    "binned_divergences",
]

# SciPy 1.17 introduced `variant` and warns when it is not given.
_AD_OPTIONS = {"variant": "midrank"} if "variant" in inspect.signature(anderson_ksamp).parameters else {}


class StatisticalTestType(Enum):
    """Supported two-sample statistical tests and divergence metrics."""

    KolmogorovSmirnov = "kolmogorov_smirnov"
    AndersonDarling = "anderson_darling"
    Wasserstein = "wasserstein"
    JensenShannon = "jensen_shannon"
    KullbackLeibler = "kullback_leibler"
    All = "all"


def binned_divergences(before: Any, after: Any, bins: int = 30) -> tuple[float, float]:
    r"""Estimate the Jensen-Shannon and Kullback-Leibler divergences of two samples from histograms.

    A plain histogram estimate grows as the samples shrink: two samples of 100 values from the
    same distribution give $D_{JS} \approx 0.08$ on 30 bins, above the usual thresholds. The
    estimate here does not depend on the sample sizes $n$ and $m$:

    1. the number of bins is at most $\lceil \sqrt{\min(n, m)} \rceil$;
    2. both histograms use the same bins over the range of the two samples together, and bins
       that are empty in both are left out, which leaves $k$ bins;
    3. half a count is added to every bin, so no probability is zero;
    4. the value expected for two samples of one distribution is subtracted,
       $\tfrac{k - 1}{8}\left(\tfrac{1}{n} + \tfrac{1}{m}\right)$ for $D_{JS}$ and
       $\tfrac{k - 1}{2}\left(\tfrac{1}{n} + \tfrac{1}{m}\right)$ for $D_{KL}$, and the result is not
       allowed below 0.

    Both divergences use the natural logarithm, so $D_{JS} \le \ln 2$. They do not change when both
    samples are shifted or rescaled together.

    Args:
        before: Sample of the reference window (one-dimensional).
        after: Sample of the detection window (one-dimensional).
        bins: Largest number of histogram bins.

    Returns:
        Tuple of the Jensen-Shannon divergence and the Kullback-Leibler divergence
        $D_{KL}(P_{\text{before}} \,\|\, P_{\text{after}})$.
    """
    before = np.asarray(before, dtype=float)
    after = np.asarray(after, dtype=float)
    n, m = len(before), len(after)
    n_bins = min(int(bins), max(2, int(np.ceil(np.sqrt(min(n, m))))))
    edges = np.histogram_bin_edges(np.concatenate([before, after]), bins=n_bins)
    counts_before = np.histogram(before, bins=edges)[0].astype(float)
    counts_after = np.histogram(after, bins=edges)[0].astype(float)
    used = (counts_before + counts_after) > 0
    p = counts_before[used] + 0.5
    q = counts_after[used] + 0.5
    p /= p.sum()
    q /= q.sum()

    expected = (int(used.sum()) - 1) * (1 / n + 1 / m)
    js = float(jensenshannon(p, q) ** 2) - expected / 8
    kl = float(np.sum(rel_entr(p, q))) - expected / 2
    return max(js, 0.0), max(kl, 0.0)


class StatisticalTestsDetector(DataLayerMixin, WindowPairAnalyzer):
    r"""Detect data drift with two-sample tests and distances per class and feature.

    The detector compares the distribution of every feature within every class,
    $P(X_j \mid Y = y)$, between the reference window and the detection window. A class without
    samples in one of the windows cannot be compared: its measurements stay in the evidence with a
    missing value and do not take part in the decision. The same holds for a test that is not
    defined for a pair, such as Anderson-Darling for a class with one sample per window. Available
    measures:

    | Measure | Flagged when |
    | :--- | :--- |
    | Kolmogorov-Smirnov test | p-value $<$ `alpha` |
    | Anderson-Darling test | p-value $<$ `alpha` |
    | Wasserstein distance $\mathcal{W}_1$ of min-max scaled features | distance $>$ `wasserstein_thr` |
    | Jensen-Shannon divergence $D_{JS}$ (see `binned_divergences`) | divergence $>$ `js_thr` |
    | Kullback-Leibler divergence $D_{KL}$ (see `binned_divergences`) | divergence $>$ `kl_thr` |

    A measure signals drift when more than `drift_thr` of its class-feature pairs are flagged, and
    the detector reports drift when more than `decision_thr` of the measures signal it.

    Every pair is tested on its own, so without any change a test at level $\alpha$ still flags
    about a share $\alpha$ of the pairs, and with large windows the tests flag differences that are
    too small to matter; the distances do not have that property.

    Attributes:
        result_: The result of the last call of `detect`.
        feature_names_in_: Names of the features of the last compared windows.
        classes_: Labels found in either of the last compared windows.

    Examples:
        >>> detector = StatisticalTestsDetector(tests=["kolmogorov_smirnov", "wasserstein"])
        >>> result = detector.detect(X_before, y_before, X_after, y_after)
        >>> result.drift
        True
        >>> result.details["measures"]
    """

    def __init__(
        self,
        tests: StatisticalTestType | str | Sequence[StatisticalTestType | str] = StatisticalTestType.All,
        alpha: float = 0.05,
        drift_thr: float = 0.2,
        decision_thr: float = 0.4,
        wasserstein_thr: float = 0.1,
        js_thr: float = 0.05,
        kl_thr: float = 0.1,
        bins: int = 30,
    ) -> None:
        r"""Configure the detector.

        Args:
            tests: Measures to evaluate: members of `StatisticalTestType` or their text values, one
                or several. `StatisticalTestType.All` evaluates all five.
            alpha: Significance level $\alpha$ of the two hypothesis tests.
            drift_thr: Share of flagged class-feature pairs above which a measure signals drift.
            decision_thr: Share of signalling measures above which the detector reports drift.
            wasserstein_thr: Wasserstein distance above which a pair is flagged. The features are
                min-max scaled with the range of the reference window.
            js_thr: Jensen-Shannon divergence above which a pair is flagged.
            kl_thr: Kullback-Leibler divergence above which a pair is flagged.
            bins: Largest number of histogram bins for the two divergences.
        """
        self.tests = tests
        self.alpha = alpha
        self.drift_thr = drift_thr
        self.decision_thr = decision_thr
        self.wasserstein_thr = wasserstein_thr
        self.js_thr = js_thr
        self.kl_thr = kl_thr
        self.bins = bins

    def detect(self, X_before: Any, y_before: Any, X_after: Any, y_after: Any) -> DetectionResult:
        """Compare the feature distributions of two windows per class.

        Args:
            X_before: Features of the reference window, of shape `(n_samples, n_features)`.
            y_before: Labels of the reference window.
            X_after: Features of the detection window.
            y_after: Labels of the detection window.

        Returns:
            The decision, also kept as `result_`. Its evidence has one row per measure, class and
            feature: `value` is the test statistic or the distance, `p_value` the p-value of a
            hypothesis test (`nan` for a distance) and `threshold` what the pair was compared
            with. `strength` is the share of measures that signal drift, `details["measures"]`
            lists that signal per measure, and `details["skipped_classes"]` the classes that are
            missing from one window; their rows have a missing `value`.

        Raises:
            ConfigurationError: If a parameter has a value that is not allowed.
            DimensionalityError: If a window has a wrong shape.
            DataValidationError: If a window has wrong content.
            DriftDetectionError: If no class has samples in both windows.
        """
        tests = resolve_measures(self.tests, StatisticalTestType, "tests")
        check_in_range(self.alpha, "alpha", low=0, high=1, low_inclusive=False, high_inclusive=False)
        check_decision_thresholds(self.drift_thr, self.decision_thr)
        for name in ("wasserstein_thr", "js_thr", "kl_thr"):
            check_in_range(getattr(self, name), name, low=0)
        check_in_range(self.bins, "bins", low=2, integer=True)
        windows = self._validate_windows(X_before, y_before, X_after, y_after)

        scaler = DataScaler(ScalingType.MinMax)
        # The windows are data frames, so the scaler returns data frames.
        scaled_before: pd.DataFrame = scaler.fit_transform(windows.X_before, return_df=True)
        scaled_after: pd.DataFrame = scaler.transform(windows.X_after, return_df=True)

        thresholds = {
            StatisticalTestType.KolmogorovSmirnov: self.alpha,
            StatisticalTestType.AndersonDarling: self.alpha,
            StatisticalTestType.Wasserstein: self.wasserstein_thr,
            StatisticalTestType.JensenShannon: self.js_thr,
            StatisticalTestType.KullbackLeibler: self.kl_thr,
        }
        skipped = [label for label in windows.classes if label not in windows.common_classes]
        rows: list[dict[str, Any]] = []
        for label in windows.classes:
            in_before, in_after = windows.y_before == label, windows.y_after == label
            for feature in windows.feature_names:
                if label in skipped:
                    rows.extend(
                        {
                            "class": label,
                            "feature": feature,
                            "measure": test.value,
                            "value": float("nan"),
                            "flagged": False,
                            "p_value": float("nan"),
                            "threshold": thresholds[test],
                        }
                        for test in tests
                    )
                    continue
                before = windows.X_before.loc[in_before, feature].to_numpy()
                after = windows.X_after.loc[in_after, feature].to_numpy()
                scaled = scaled_before.loc[in_before, feature].to_numpy(), scaled_after.loc[in_after, feature].to_numpy()
                divergences = None
                for test in tests:
                    if test in (StatisticalTestType.JensenShannon, StatisticalTestType.KullbackLeibler):
                        divergences = divergences or binned_divergences(before, after, self.bins)
                    value, p_value = self._measure(test, before, after, scaled, divergences)
                    threshold = thresholds[test]
                    flagged = p_value < threshold if not np.isnan(p_value) else value > threshold
                    rows.append(
                        {
                            "class": label,
                            "feature": feature,
                            "measure": test.value,
                            "value": value,
                            "flagged": bool(flagged),
                            "p_value": p_value,
                            "threshold": threshold,
                        }
                    )

        self.result_ = decide(
            self.name,
            evidence_frame(rows),
            [test.value for test in tests],
            self.drift_thr,
            self.decision_thr,
            details={"skipped_classes": skipped},
        )
        return self.result_

    @staticmethod
    def _measure(
        test: StatisticalTestType,
        before: np.ndarray,
        after: np.ndarray,
        scaled: tuple[np.ndarray, np.ndarray],
        divergences: tuple[float, float] | None,
    ) -> tuple[float, float]:
        """Return the value of one measure for one class-feature pair and its p-value (`nan` for a distance)."""
        if test is StatisticalTestType.KolmogorovSmirnov:
            result = ks_2samp(before, after)
            return float(result.statistic), float(result.pvalue)
        if test is StatisticalTestType.AndersonDarling:
            if np.unique(np.concatenate([before, after])).size < 2:
                # Both windows hold one and the same value: identical distributions.
                return 0.0, 1.0
            with warnings.catch_warnings(), np.errstate(invalid="ignore", divide="ignore"):
                # SciPy warns whenever the p-value leaves the tabulated range [0.001, 0.25].
                warnings.filterwarnings("ignore", message="p-value", category=UserWarning)
                try:
                    result = anderson_ksamp([before, after], **_AD_OPTIONS)
                except (IndexError, ValueError):
                    # The test is not defined for so few samples (one per window).
                    return float("nan"), float("nan")
            return float(result.statistic), float(result.pvalue)
        if test is StatisticalTestType.Wasserstein:
            return float(wasserstein_distance(*scaled)), float("nan")
        assert divergences is not None  # the caller computes them for the two divergences
        if test is StatisticalTestType.JensenShannon:
            return divergences[0], float("nan")
        return divergences[1], float("nan")
