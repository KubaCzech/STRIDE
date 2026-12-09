"""Characterisation tests of the model wrappers (`stride.models`) and the shared helpers (`stride.common`)."""

import unittest
import warnings

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import RandomForestClassifier
from sklearn.neural_network import MLPClassifier

from stride.common import DataDimensionsReducer, DataScaler, ReducerType, ScalingType
from stride.models import MODELS, MLPModel, RandomForestModel

try:
    import umap  # noqa: F401

    HAS_UMAP = True
except ImportError:
    HAS_UMAP = False


def _separable(n: int = 200, seed: int = 0) -> tuple[pd.DataFrame, np.ndarray]:
    rng = np.random.default_rng(seed)
    X = pd.DataFrame(rng.normal(size=(n, 4)), columns=["a", "b", "c", "d"])
    return X, (X["a"] + X["b"] > 0).astype(int).to_numpy()


class TestModelWrappers(unittest.TestCase):
    def setUp(self):
        self.X, self.y = _separable()

    def test_registry(self):
        self.assertEqual(set(MODELS), {"mlp", "random_forest"})
        self.assertIs(MODELS["mlp"], MLPModel)
        self.assertIs(MODELS["random_forest"], RandomForestModel)

    def test_names(self):
        self.assertEqual((MLPModel().name, MLPModel().display_name), ("mlp", "MLP Classifier"))
        self.assertEqual((RandomForestModel().name, RandomForestModel().display_name), ("random_forest", "Random Forest"))

    def test_fit_returns_the_wrapper_and_predictions_have_the_expected_shape(self):
        for model in (MLPModel(max_iter=300), RandomForestModel(n_estimators=20)):
            with self.subTest(model=model.name):
                self.assertIs(model.fit(self.X, self.y), model)
                self.assertEqual(model.predict(self.X).shape, (200,))
                probabilities = model.predict_proba(self.X)
                self.assertEqual(probabilities.shape, (200, 2))
                np.testing.assert_allclose(probabilities.sum(axis=1), 1.0)
                self.assertGreater(model.score(self.X, self.y), 0.9)

    def test_wrappers_can_be_cloned_like_scikit_learn_estimators(self):
        model = RandomForestModel(n_estimators=7, max_depth=3)

        copy = clone(model)

        self.assertIsNot(copy, model)
        self.assertEqual(copy.get_params(), model.get_params())
        self.assertEqual(copy.get_params()["n_estimators"], 7)

    def test_the_same_seed_gives_the_same_model(self):
        first = RandomForestModel(n_estimators=10, random_state=3).fit(self.X, self.y)
        second = RandomForestModel(n_estimators=10, random_state=3).fit(self.X, self.y)

        np.testing.assert_array_equal(first.predict_proba(self.X), second.predict_proba(self.X))

    def test_hidden_layers_given_as_text(self):
        model = MLPModel(hidden_layer_sizes="(4, 3)", scale_features=False).get_model()

        self.assertIsInstance(model, MLPClassifier)
        self.assertEqual(model.hidden_layer_sizes, (4, 3))

    def test_unreadable_hidden_layers_fall_back_to_the_default(self):
        model = MLPModel(hidden_layer_sizes="four", scale_features=False).get_model()

        self.assertEqual(model.hidden_layer_sizes, (10, 10))

    def test_a_depth_of_zero_means_no_limit(self):
        model = RandomForestModel(max_depth=0).get_model()

        self.assertIsInstance(model, RandomForestClassifier)
        self.assertIsNone(model.max_depth)

    def test_the_schema_methods_are_deprecated(self):
        model = RandomForestModel()

        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            schema = model.get_settings_schema()
            presets = model.get_available_settings()

        self.assertEqual([w.category for w in caught], [DeprecationWarning, DeprecationWarning])
        self.assertIsInstance(schema, list)
        self.assertIsInstance(presets, dict)


class TestDataScaler(unittest.TestCase):
    def setUp(self):
        self.X, _ = _separable()

    def test_min_max_scaling(self):
        scaled = DataScaler(ScalingType.MinMax).fit_transform(self.X)

        self.assertIsInstance(scaled, pd.DataFrame)
        self.assertEqual(list(scaled.columns), list(self.X.columns))
        np.testing.assert_allclose(scaled.min(), 0.0, atol=1e-12)
        np.testing.assert_allclose(scaled.max(), 1.0, atol=1e-12)

    def test_standard_scaling(self):
        scaled = DataScaler(ScalingType.Standard).fit_transform(self.X)

        np.testing.assert_allclose(scaled.mean(), 0.0, atol=1e-12)
        np.testing.assert_allclose(scaled.std(ddof=0), 1.0, atol=1e-12)

    def test_arrays_stay_arrays(self):
        scaler = DataScaler(ScalingType.Standard)

        self.assertIsInstance(scaler.fit_transform(self.X.to_numpy()), np.ndarray)
        self.assertIsInstance(scaler.transform(self.X, return_df=False), np.ndarray)

    def test_new_data_are_scaled_with_the_fitted_parameters(self):
        scaler = DataScaler(ScalingType.MinMax).fit(self.X)

        shifted = scaler.transform(self.X + 10.0)

        self.assertTrue((shifted.to_numpy() > 1.0).all())

    def test_transform_before_fit_raises(self):
        with self.assertRaises(RuntimeError):
            DataScaler(ScalingType.Standard).transform(self.X)

    def test_an_unknown_scaling_type_raises(self):
        with self.assertRaises(ValueError):
            DataScaler("robust")


class TestDataDimensionsReducer(unittest.TestCase):
    def setUp(self):
        self.X, self.y = _separable(n=120)

    def test_linear_reducers_transform_new_data(self):
        for reducer_type in (ReducerType.PCA, ReducerType.ICA, ReducerType.FA):
            with self.subTest(reducer=reducer_type.value):
                reducer = DataDimensionsReducer(reducer_type)

                self.assertEqual(reducer.fit_transform(self.X).shape, (120, 2))
                self.assertEqual(reducer.transform(self.X.iloc[:10]).shape, (10, 2))

    def test_a_frame_can_be_returned(self):
        reduced = DataDimensionsReducer(ReducerType.PCA).fit_transform(self.X, return_df=True)

        self.assertIsInstance(reduced, pd.DataFrame)
        self.assertEqual(list(reduced.columns), ["component_1", "component_2"])
        self.assertTrue(reduced.index.equals(self.X.index))

    def test_lda_needs_labels_and_fewer_components_than_classes(self):
        with self.assertRaises(ValueError):
            DataDimensionsReducer(ReducerType.LDA, n_components=1).fit_transform(self.X)
        with self.assertRaises(ValueError):
            DataDimensionsReducer(ReducerType.LDA, n_components=2).fit_transform(self.X, self.y)

        reduced = DataDimensionsReducer(ReducerType.LDA, n_components=1).fit_transform(self.X, self.y)

        self.assertEqual(reduced.shape, (120, 1))

    def test_embedding_methods_cannot_transform_new_data(self):
        for reducer_type in (ReducerType.TSNE, ReducerType.LLE, ReducerType.MDS):
            with self.subTest(reducer=reducer_type.value):
                reducer = DataDimensionsReducer(reducer_type)

                self.assertEqual(reducer.fit_transform(self.X).shape, (120, 2))
                with self.assertRaises(RuntimeError):
                    reducer.transform(self.X)

    @unittest.skipUnless(HAS_UMAP, "umap-learn not installed")
    def test_umap(self):
        reducer = DataDimensionsReducer(ReducerType.UMAP)

        self.assertEqual(reducer.fit_transform(self.X).shape, (120, 2))
        self.assertEqual(reducer.transform(self.X.iloc[:10]).shape, (10, 2))

    def test_transform_before_fit_raises(self):
        with self.assertRaises(RuntimeError):
            DataDimensionsReducer(ReducerType.PCA).transform(self.X)

    def test_an_unknown_reducer_type_raises(self):
        with self.assertRaises(ValueError):
            DataDimensionsReducer("isomap")


if __name__ == "__main__":
    unittest.main()
