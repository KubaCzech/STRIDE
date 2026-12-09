"""Feature importance of a drift: what tells two windows apart and what a model relies on in each."""

from .analysis import ANALYSES, FeatureImportanceExplainer
from .base import AbstainStrategy, FeatureImportanceMethod
from .localization import confidence_locus, conformal_locus
from .methods import ImportanceScores, calculate_feature_importance

__all__ = [
    "ANALYSES",
    "AbstainStrategy",
    "FeatureImportanceExplainer",
    "FeatureImportanceMethod",
    "ImportanceScores",
    "calculate_feature_importance",
    "confidence_locus",
    "conformal_locus",
]

try:
    from .visualization import plot_drift_importance, plot_predictive_importance_shift

    __all__ += ["plot_drift_importance", "plot_predictive_importance_shift"]
except ImportError:
    pass
