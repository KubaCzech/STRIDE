"""Names of the feature importance methods and of the strategies that localize a drift."""

__all__ = ["AbstainStrategy", "FeatureImportanceMethod"]


class FeatureImportanceMethod:
    """Names of the feature importance methods."""

    PFI = "permutation"
    SHAP = "shap"
    LIME = "lime"

    @classmethod
    def all_available(cls) -> list[str]:
        """Return the names of all methods."""
        return [cls.PFI, cls.SHAP, cls.LIME]


class AbstainStrategy:
    """Names of the strategies that leave samples out of the drift locus."""

    CONFIDENCE_THRESHOLD = "confidence_threshold"
    CONFORMAL = "conformal"

    @classmethod
    def all_available(cls) -> list[str]:
        """Return the names of all strategies."""
        return [cls.CONFIDENCE_THRESHOLD, cls.CONFORMAL]
