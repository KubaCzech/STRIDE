"""Multi-layer perceptron classifier."""

import ast
from typing import Any

from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .base import BaseModel

__all__ = [
    "MLPModel",
]


class MLPModel(BaseModel):
    """Wrapper for MLPClassifier with optional feature standardization."""

    def __init__(
        self,
        hidden_layer_sizes: tuple[int, ...] | str = (10, 10),
        max_iter: int = 500,
        alpha: float = 1e-5,
        random_state: int | None = 42,
        scale_features: bool = True,
    ) -> None:
        """Initialize the MLP classifier wrapper.

        Args:
            hidden_layer_sizes: Number of neurons in each hidden layer.
            max_iter: Maximum number of training iterations.
            alpha: Strength of the L2 regularization term.
            random_state: Random seed for weight initialization and shuffling.
            scale_features: Whether to standardize input features with `StandardScaler`
                before fitting and predicting with `MLPClassifier`.
        """
        self.hidden_layer_sizes = hidden_layer_sizes
        self.max_iter = max_iter
        self.alpha = alpha
        self.random_state = random_state
        self.scale_features = scale_features
        self.model_ = None

    @property
    def name(self) -> str:
        """Key of the model in `MODELS`."""
        return "mlp"

    @property
    def display_name(self) -> str:
        """Name of the model as shown to a user."""
        return "MLP Classifier"

    def get_model(self) -> Any:
        """Return the configured MLP estimator, optionally wrapped with a StandardScaler."""
        # Parse hidden_layer_sizes if it's a string
        hidden_layers = self.hidden_layer_sizes
        if isinstance(hidden_layers, str):
            try:
                hidden_layers = ast.literal_eval(hidden_layers)
            except (ValueError, SyntaxError):
                # Fallback or error handling if parsing fails
                # For now, let's assume valid input or default to (10, 10)
                hidden_layers = (10, 10)

        mlp = MLPClassifier(
            hidden_layer_sizes=hidden_layers,
            max_iter=self.max_iter,
            alpha=self.alpha,
            random_state=self.random_state,
            solver="adam",
        )
        if self.scale_features:
            return make_pipeline(StandardScaler(), mlp)
        return mlp
