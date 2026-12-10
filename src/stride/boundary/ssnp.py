"""Self-supervised neural projection (SSNP): a two-dimensional projection that can be inverted.

Adapted from https://github.com/mespadoto/ssnp/blob/main/code/ssnp.py, copyright (c) 2021 mespadoto, MIT
licence. The licence text and the list of changes are in THIRD_PARTY_NOTICES.md.
"""

import os
from typing import Any

import numpy as np
from sklearn.exceptions import NotFittedError
from sklearn.preprocessing import LabelBinarizer

from stride.exceptions import ConfigurationError, OptionalDependencyError

try:
    import tensorflow as tf
    from tensorflow.keras import regularizers
    from tensorflow.keras.callbacks import EarlyStopping
    from tensorflow.keras.initializers import Constant
    from tensorflow.keras.layers import Dense, Input
    from tensorflow.keras.models import Model

    _HAS_TF = True
except ImportError:
    _HAS_TF = False
    tf = None

__all__ = [
    "SSNP",
]


# Ensure deterministic operations where possible
os.environ["TF_DETERMINISTIC_OPS"] = "1"


class SSNP:
    """Project data to two dimensions with a network that also maps the plane back to the data.

    An autoencoder with a two-dimensional bottleneck is trained to reconstruct the samples and, from
    the same bottleneck, to predict their labels, which pulls the classes apart in the plane.
    `inverse_transform` turns points of the plane into samples, which is what a decision boundary
    map needs. Needs TensorFlow.

    Args:
        init_labels: `"precomputed"` when the labels are passed to `fit`, or a clustering estimator
            with `fit_predict` that produces them.
        epochs: Largest number of training epochs.
        input_l1: L1 penalty on the activations of the layer before the bottleneck.
        input_l2: L2 penalty on the activations of the layer before the bottleneck.
        bottleneck_l1: L1 penalty on the weights of the bottleneck.
        bottleneck_l2: L2 penalty on the weights of the bottleneck.
        verbose: Verbosity of Keras during training.
        opt: Optimizer, by name or as a Keras optimizer.
        bottleneck_activation: Activation of the bottleneck.
        act: Activation of the hidden layers.
        init: Initializer of the weights.
        bias: Constant the biases start from.
        patience: Epochs without improvement of the validation loss after which training stops.
        min_delta: Smallest decrease of the validation loss that counts as an improvement.

    Raises:
        OptionalDependencyError: If TensorFlow is not installed.
    """

    def __init__(
        self,
        init_labels: Any = "precomputed",
        epochs: int = 100,
        input_l1: float = 0.0,
        input_l2: float = 0.0,
        bottleneck_l1: float = 0.0,
        bottleneck_l2: float = 0.5,
        verbose: int = 0,
        opt: Any = "adam",
        bottleneck_activation: str = "tanh",
        act: str = "relu",
        init: str = "glorot_uniform",
        bias: float = 0.0001,
        patience: int = 3,
        min_delta: float = 0.01,
    ) -> None:
        self.init_labels = init_labels
        self.epochs = epochs
        self.verbose = verbose
        self.opt = opt
        self.act = act
        self.init = init
        self.bias = bias
        self.input_l1 = input_l1
        self.input_l2 = input_l2
        self.bottleneck_l1 = bottleneck_l1
        self.bottleneck_l2 = bottleneck_l2
        self.bottleneck_activation = bottleneck_activation
        self.patience = patience
        self.min_delta = min_delta

        self.label_bin = LabelBinarizer()

        # Keras models, built by `fit` or `load_model`.
        self.model: Any = None
        self.fwd: Any = None
        self.inv: Any = None
        self.clustering: Any = None

        if not _HAS_TF:
            raise OptionalDependencyError(
                package_name="tensorflow",
                feature_name="SSNP boundary projection",
                extra_name="deeplearning",
            )

        tf.random.set_seed(42)

        tf.keras.backend.clear_session()
        self.is_fitted = False

    def save_model(self, saved_model_folder: str) -> None:
        """Save the trained network; nothing is written before `fit`.

        Args:
            saved_model_folder: Path to save to, as `keras.Model.save` takes it.
        """
        if self.model:
            self.model.save(saved_model_folder)

    def load_model(self, saved_model_folder: str) -> None:
        """Load a network saved with `save_model` and rebuild the projection and its inverse.

        Args:
            saved_model_folder: Path the network was saved to.
        """
        self.model = tf.keras.models.load_model(saved_model_folder)

        self.model.compile(
            optimizer=self.opt,
            loss={"main_output": "categorical_crossentropy", "decoder_output": "binary_crossentropy"},
            metrics={"main_output": "accuracy"},
        )

        model = self.model

        main_input = model.inputs
        main_output = model.get_layer("main_output")
        encoded = model.get_layer("encoded")

        encoded_input = Input(shape=(2,))
        layer_out = model.get_layer("enc1")(encoded_input)
        layer_out = model.get_layer("enc2")(layer_out)
        layer_out = model.get_layer("enc3")(layer_out)
        decoder_layer = model.get_layer("decoder_output")(layer_out)

        self.inv = Model(encoded_input, decoder_layer)

        self.fwd = Model(inputs=main_input, outputs=encoded.output)
        self.clustering = Model(inputs=main_input, outputs=main_output.output)

        self.is_fitted = True

    def fit(self, X: np.ndarray, y: np.ndarray | None = None) -> Any:
        """Train the network on the samples and their labels.

        Args:
            X: Samples of shape `(n_samples, n_features)`. The decoder ends in a sigmoid, so the
                features have to lie between 0 and 1 to be reconstructed.
            y: Labels of the samples; needed unless `init_labels` is a clustering estimator.

        Returns:
            The training history of Keras.

        Raises:
            ConfigurationError: If `y` is missing although `init_labels` is `"precomputed"`.
        """
        if y is None and self.init_labels == "precomputed":
            raise ConfigurationError("Must provide labels when using init_labels = precomputed")

        if y is None:
            y = self.init_labels.fit_predict(X)

        self.label_bin.fit(y)

        main_input = Input(shape=(X.shape[1],), name="main_input")
        x = Dense(512, activation=self.act, kernel_initializer=self.init, bias_initializer=Constant(self.bias))(main_input)
        x = Dense(128, activation=self.act, kernel_initializer=self.init, bias_initializer=Constant(self.bias))(x)
        x = Dense(
            32,
            activation=self.act,
            activity_regularizer=regularizers.l1_l2(l1=self.input_l1, l2=self.input_l2),
            kernel_initializer=self.init,
            bias_initializer=Constant(self.bias),
        )(x)
        encoded = Dense(
            2,
            activation=self.bottleneck_activation,
            kernel_regularizer=regularizers.l1_l2(l1=self.bottleneck_l1, l2=self.bottleneck_l2),
            kernel_initializer=self.init,
            name="encoded",
            bias_initializer=Constant(self.bias),
        )(x)

        x = Dense(32, activation=self.act, kernel_initializer=self.init, name="enc1", bias_initializer=Constant(self.bias))(
            encoded
        )
        x = Dense(128, activation=self.act, kernel_initializer=self.init, name="enc2", bias_initializer=Constant(self.bias))(x)
        x = Dense(512, activation=self.act, kernel_initializer=self.init, name="enc3", bias_initializer=Constant(self.bias))(x)

        n_classes = len(np.unique(y))

        if n_classes == 2:
            n_units = 1
            main_output_activation = "sigmoid"
            main_loss = "binary_crossentropy"
            # For binary classification with sigmoid,
            # label_bin transform might give 1 column, but to be consistent with
            # categorical_crossentropy, we might need adjustments or ensure y is correct.
            # However, code uses [self.label_bin.transform(y), X].
            # Sklearn LabelBinarizer for binary returns (N, 1).
            # Dense(1) with sigmoid matches (N, 1).
        else:
            n_units = n_classes
            main_output_activation = "softmax"
            main_loss = "categorical_crossentropy"

        main_output = Dense(
            n_units,
            activation=main_output_activation,
            name="main_output",
            kernel_initializer=self.init,
            bias_initializer=Constant(self.bias),
        )(x)

        decoder_output = Dense(
            X.shape[1],
            activation="sigmoid",
            name="decoder_output",
            kernel_initializer=self.init,
            bias_initializer=Constant(self.bias),
        )(x)

        model = Model(inputs=main_input, outputs=[main_output, decoder_output])
        self.model = model

        # Adjust y for binary case if needed
        y_transformed = self.label_bin.transform(y)
        if n_classes == 2 and y_transformed.shape[1] == 1:
            # For binary, it is already (N, 1). main_output is (N, 1).
            pass
        elif n_classes > 2 and y_transformed.shape[1] != n_units:
            # Should match
            pass

        model.compile(
            optimizer=self.opt,
            loss={"main_output": main_loss, "decoder_output": "binary_crossentropy"},
            metrics={"main_output": "accuracy"},
        )

        if self.patience > 0:
            callbacks = [
                EarlyStopping(
                    monitor="val_loss",
                    mode="min",
                    min_delta=self.min_delta,
                    patience=self.patience,
                    restore_best_weights=True,
                    verbose=self.verbose,
                )
            ]
        else:
            callbacks = []

        hist = model.fit(
            X,
            [y_transformed, X],
            batch_size=32,
            epochs=self.epochs,
            shuffle=True,
            verbose=self.verbose,
            validation_split=0.05,
            callbacks=callbacks,
        )

        # Re-construct sub-models
        encoded_input = Input(shape=(2,))
        layer_out = model.get_layer("enc1")(encoded_input)
        layer_out = model.get_layer("enc2")(layer_out)
        layer_out = model.get_layer("enc3")(layer_out)
        decoder_layer = model.get_layer("decoder_output")(layer_out)

        self.inv = Model(encoded_input, decoder_layer)

        self.fwd = Model(inputs=main_input, outputs=encoded)
        self.clustering = Model(inputs=main_input, outputs=main_output)
        self.is_fitted = True

        return hist

    def transform(self, X: np.ndarray) -> np.ndarray:
        """Project samples to the plane.

        Args:
            X: Samples of shape `(n_samples, n_features)`.

        Returns:
            Array of shape `(n_samples, 2)`.

        Raises:
            NotFittedError: If the network is not trained.
        """
        self._check_fitted()
        return self.fwd.predict(X)

    def inverse_transform(self, X_2d: np.ndarray) -> np.ndarray:
        """Map points of the plane back to the space of the data.

        Args:
            X_2d: Points of shape `(n_points, 2)`.

        Returns:
            Array of shape `(n_points, n_features)`.

        Raises:
            NotFittedError: If the network is not trained.
        """
        self._check_fitted()
        return self.inv.predict(X_2d)

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Predict the labels of samples with the classifier head of the network.

        Args:
            X: Samples of shape `(n_samples, n_features)`.

        Returns:
            One label per sample.

        Raises:
            NotFittedError: If the network is not trained.
        """
        self._check_fitted()
        y_pred = self.clustering.predict(X)
        return self.label_bin.inverse_transform(y_pred)

    def _check_fitted(self) -> None:
        if not self.is_fitted:
            raise NotFittedError("Model not trained. Call fit() before calling transform()")
