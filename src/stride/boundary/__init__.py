"""Decision boundaries before and after a drift, their projection to the plane and the rules of disagreement."""

from .analysis import DecisionBoundaryExplainer, DecisionMap, IdentityProjector
from .disagreement import RULE_COLUMNS, DisagreementAnalysis, compute_disagreement_analysis, disagreement_rules

__all__ = [
    "RULE_COLUMNS",
    "DecisionBoundaryExplainer",
    "DecisionMap",
    "DisagreementAnalysis",
    "IdentityProjector",
    "compute_disagreement_analysis",
    "disagreement_rules",
]

try:
    from .ssnp import SSNP

    __all__ += ["SSNP"]
except ImportError:
    pass

try:
    from .visualization import plot_categorical_drift_map, plot_decision_boundary

    __all__ += ["plot_categorical_drift_map", "plot_decision_boundary"]
except ImportError:
    pass
