"""Random forest classifier."""

from typing import Any

from sklearn.ensemble import RandomForestClassifier

from .base import BaseModel

__all__ = [
    "RandomForestModel",
]


class RandomForestModel(BaseModel):
    """Wrapper for RandomForestClassifier.

    Args:
        n_estimators: Number of trees.
        max_depth: Largest depth of a tree; None or 0 for no limit.
        min_samples_split: Smallest number of samples a node needs to be split.
        random_state: Random seed of the forest.
    """

    def __init__(
        self,
        n_estimators: int = 100,
        max_depth: int | None = None,
        min_samples_split: int = 2,
        random_state: int | None = 42,
    ) -> None:
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.random_state = random_state
        self.model_ = None

    @property
    def name(self) -> str:
        """Key of the model in `MODELS`."""
        return "random_forest"

    @property
    def display_name(self) -> str:
        """Name of the model as shown to a user."""
        return "Random Forest"

    def get_model(self) -> Any:
        """Return the configured, unfitted `RandomForestClassifier`."""
        max_depth = self.max_depth
        if max_depth == 0:
            max_depth = None

        return RandomForestClassifier(
            n_estimators=self.n_estimators,
            max_depth=max_depth,
            min_samples_split=self.min_samples_split,
            random_state=self.random_state,
        )
