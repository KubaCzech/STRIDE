"""Adaptive Windowing (ADWIN) sequential drift detection wrappers."""

from river.drift import ADWIN

from stride.base import ModelLayerMixin, StreamAnalyzer
from stride.results import DriftDescription


__all__ = [
    "DualADWIN",
]


class DualADWIN(ModelLayerMixin, StreamAnalyzer):
    r"""Dual-threshold ADWIN wrapper providing explicit warning and drift signals.

    Maintains two River `ADWIN` instances internally configured with different
    confidence bounds ($\delta_{\text{warn}} > \delta_{\text{drift}}$). The more
    sensitive instance ($\delta_{\text{warn}}$) triggers early warning alerts to
    commence lookback caching, while the conservative instance ($\delta_{\text{drift}}$)
    confirms actual concept drift.

    Attributes:
        adwin_warn: Highly sensitive ADWIN instance tracking warning state.
        adwin_drift: Conservative ADWIN instance tracking confirmed drift state.
        n_seen_: Number of observations processed since the last reset.

    Examples:
        >>> detector = DualADWIN(delta_warn=0.05, delta_drift=0.002)
        >>> detector.update(1.0)
        >>> detector.drift_detected
        False
        >>> detections = detector.process(error_stream)
    """

    name = "dual_adwin"
    display_name = "Dual ADWIN"

    def __init__(
        self,
        delta_warn: float = 0.05,
        delta_drift: float = 0.002,
        clock: int = 32,
        max_buckets: int = 5,
        min_window_length: int = 5,
        grace_period: int = 10,
    ) -> None:
        """Initialize dual-threshold ADWIN detector.

        Args:
            delta_warn: Confidence value for warning threshold. Higher delta implies higher sensitivity.
            delta_drift: Confidence value for confirmed drift threshold.
            clock: Number of incoming samples between subwindow split checks.
            max_buckets: Maximum number of buckets maintained at each exponential compression tier.
            min_window_length: Minimum subwindow size required before testing for statistical difference.
            grace_period: Initial observations processed before drift detection begins.
        """
        self.delta_warn = delta_warn
        self.delta_drift = delta_drift
        self.clock = clock
        self.max_buckets = max_buckets
        self.min_window_length = min_window_length
        self.grace_period = grace_period
        self.reset()

    def reset(self) -> None:
        """Forget everything seen so far and start anew with the current parameters."""
        shared = {
            "clock": self.clock,
            "max_buckets": self.max_buckets,
            "min_window_length": self.min_window_length,
            "grace_period": self.grace_period,
        }
        self.adwin_warn = ADWIN(delta=self.delta_warn, **shared)
        self.adwin_drift = ADWIN(delta=self.delta_drift, **shared)
        self.n_seen_ = 0
        self._last_drift: DriftDescription | None = None
        self._estimation_at_warning: float | None = None

    def update(self, x: float | int) -> None:
        """Update both warning and drift ADWIN instances with a new observation.

        Args:
            x: Input observation value (e.g., binary classification error $0$ or $1$).
        """
        self.adwin_warn.update(x)
        self.adwin_drift.update(x)
        if self.warning_detected:
            self._estimation_at_warning = float(self.adwin_warn.estimation)
        if self.drift_detected:
            self._last_drift = DriftDescription(
                error_rate_at_warning=self._estimation_at_warning,
                error_rate_at_detection=self.estimation,
                detected_at=self.n_seen_,
            )
        self.n_seen_ += 1

    @property
    def warning_detected(self) -> bool:
        """Flag indicating whether early warning threshold was exceeded at current step."""
        return bool(self.adwin_warn.drift_detected)

    @property
    def drift_detected(self) -> bool:
        """Flag indicating whether confirmed drift threshold was exceeded at current step."""
        return bool(self.adwin_drift.drift_detected)

    def describe(self) -> DriftDescription | None:
        """Describe the last detected drift.

        The detector sees only the observations, so the description holds the position of the
        detection and the window means at the last warning and at the detection. The onset and the
        end of a drift are estimated by `ErrorRateDriftDescriptor`.

        Returns:
            The description, or None when no drift has been detected since the last reset.
        """
        return self._last_drift

    @property
    def width(self) -> int:
        """Current window width of the main drift tracking instance."""
        return int(self.adwin_drift.width)

    @property
    def estimation(self) -> float:
        """Estimated mean error rate of the main drift tracking instance window."""
        return float(self.adwin_drift.estimation)
