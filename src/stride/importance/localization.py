"""Localization of a drift: which samples a temporal discriminator can assign to their window."""

from typing import Any

import numpy as np
from sklearn.base import clone

from stride.validation import check_in_range

__all__ = ["confidence_locus", "conformal_locus"]


def confidence_locus(model: Any, X: np.ndarray, tau: float = 0.15) -> np.ndarray:
    r"""Select the samples on which the discriminator is confident about the window.

    A sample belongs to the drift locus when $|P(T=1 \mid x) - 0.5| > \tau$. The other samples lie
    where the two windows overlap; the discriminator abstains on them.

    Args:
        model: Fitted discriminator of the two windows (0 for the reference window, 1 for the
            detection window).
        X: Features the discriminator was fitted on, of shape `(n_samples, n_features)`.
        tau: Margin of indifference around 0.5, in $[0, 0.5]$.

    Returns:
        Boolean array that is True for the samples of the drift locus.

    Raises:
        ConfigurationError: If `tau` is outside $[0, 0.5]$.
    """
    check_in_range(tau, "tau", low=0.0, high=0.5)

    if hasattr(model, "predict_proba"):
        probabilities = model.predict_proba(X)
        if hasattr(model, "classes_"):
            positive = np.where(model.classes_ == 1)[0]
            p_after = probabilities[:, positive[0]] if len(positive) > 0 else probabilities[:, -1]
        else:
            p_after = probabilities[:, 1] if probabilities.shape[1] > 1 else probabilities[:, 0]
    elif hasattr(model, "decision_function"):
        p_after = 1.0 / (1.0 + np.exp(-model.decision_function(X)))
    else:
        p_after = model.predict(X).astype(float)

    return np.abs(p_after - 0.5) > tau


def conformal_locus(
    model: Any,
    X: np.ndarray,
    time_labels: np.ndarray,
    alpha: float = 0.05,
    n_bootstraps: int = 25,
    random_state: int | None = 42,
) -> np.ndarray:
    r"""Select the samples for which a conformal test rejects that they could come from either window.

    A copy of the discriminator is fitted on each of `n_bootstraps` bootstrap samples and calibrated
    on the samples left out of it. Each copy gives every sample a conformal p-value per window; the
    smaller one,

    $$p_{\text{drifting}}(x) = \min_{t \in \{0, 1\}} p_t(x),$$

    is small when one of the windows is implausible for the sample. The sample belongs to the drift
    locus when the median of $p_{\text{drifting}}$ over the bootstraps is below `alpha`.

    Args:
        model: Unfitted discriminator; every bootstrap fits a copy. A copy whose `random_state` is
            set gets a new seed per bootstrap.
        X: Features of both windows, of shape `(n_samples, n_features)`.
        time_labels: 0 for the samples of the reference window and 1 for those of the detection
            window.
        alpha: Significance level, in $(0, 1)$.
        n_bootstraps: Number of bootstrap samples.
        random_state: Seed of the bootstrap.

    Returns:
        Boolean array that is True for the samples of the drift locus. All True when no bootstrap
        sample left enough samples of both windows out for the calibration.

    Raises:
        ConfigurationError: If `alpha` is outside $(0, 1)$.
    """
    check_in_range(alpha, "alpha", low=0.0, high=1.0, low_inclusive=False, high_inclusive=False)

    n_samples = len(X)
    rng = np.random.RandomState(random_state)
    p_drifting = []

    for _ in range(n_bootstraps):
        seed = rng.randint(0, 1000000)
        in_bag = np.random.RandomState(seed).choice(n_samples, size=n_samples, replace=True)
        left_out = np.setdiff1d(np.arange(n_samples), in_bag)

        if len(left_out) < 5 or len(np.unique(time_labels[in_bag])) < 2 or len(np.unique(time_labels[left_out])) < 2:
            continue

        copy = clone(model, safe=False)
        if hasattr(copy, "get_params") and copy.get_params().get("random_state") is not None:
            copy.set_params(random_state=seed)
        copy.fit(X[in_bag], time_labels[in_bag])

        if hasattr(copy, "predict_proba"):
            probabilities = copy.predict_proba(X)
            classes = getattr(copy, "classes_", np.array([0, 1]))
            before = np.where(classes == 0)[0][0] if 0 in classes else 0
            after = np.where(classes == 1)[0][0] if 1 in classes else (1 if probabilities.shape[1] > 1 else 0)
            p_before, p_after = probabilities[:, before], probabilities[:, after]
        else:
            p_after = (copy.predict(X) == 1).astype(float)
            p_before = 1.0 - p_after

        # Nonconformity of a calibration sample: one minus the probability of its true window.
        calibration = np.sort(np.where(time_labels[left_out] == 1, 1.0 - p_after[left_out], 1.0 - p_before[left_out]))
        n_calibration = len(calibration)
        at_least_before = n_calibration - np.searchsorted(calibration, 1.0 - p_before, side="left")
        at_least_after = n_calibration - np.searchsorted(calibration, 1.0 - p_after, side="left")
        p_value_before = (1.0 + at_least_before) / (n_calibration + 1.0)
        p_value_after = (1.0 + at_least_after) / (n_calibration + 1.0)
        p_drifting.append(np.minimum(p_value_before, p_value_after))

    if not p_drifting:
        return np.ones(n_samples, dtype=bool)
    return np.median(np.array(p_drifting), axis=0) < alpha
