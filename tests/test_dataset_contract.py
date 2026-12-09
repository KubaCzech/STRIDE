"""The contract of the datasets: parameters in the constructor, the stream from `generate`."""

import io
import tempfile
import unittest

import numpy as np
import pandas as pd

from stride.datasets import (
    DATASETS,
    BaseDataset,
    DatasetRegistry,
    HyperplaneDriftDataset,
    ImportedCSVDataset,
    MultiWindowDataset,
    PlaneMultiWindowDataset,
    RbfMultiWindowDataset,
    SeaDriftDataset,
    SemiSyntheticDriftDataset,
    get_dataset,
)
from stride.exceptions import ConfigurationError, DataValidationError

DOWNLOADS = {"electricity_drift"}
BUILT_IN = [
    "sea_drift",
    "hyperplane_drift",
    "linear_weight_inversion_drift",
    "rbf_drift",
    "rbf_multi_window",
    "sine_multi_window",
    "mixed_multi_window",
    "plane_multi_window",
    "random_tree_multi_window",
    "sea_multi_window",
    "stagger_multi_window",
]


def _small(dataset: BaseDataset) -> dict:
    """Parameters that keep the stream of a built-in dataset short."""
    if isinstance(dataset, MultiWindowDataset):
        return {"num_windows": 3, "window_length": 40, "drift_positions": [60]}
    return {"n_samples_before": 60, "n_samples_after": 60}


class _Toy(BaseDataset):
    """Dataset whose result needs the clean-up of `generate`."""

    def __init__(self, n_samples: int = 4, n_labels: int | None = None, as_arrays: bool = False) -> None:
        self.n_samples = n_samples
        self.n_labels = n_labels
        self.as_arrays = as_arrays

    @property
    def name(self) -> str:
        return "toy_stream"

    def _generate(self):
        index = pd.RangeIndex(10, 10 + self.n_samples)
        X = pd.DataFrame(np.zeros((self.n_samples, 2)), columns=[0, 1], index=index)
        n_labels = self.n_samples if self.n_labels is None else self.n_labels
        y = pd.Series(np.zeros(n_labels, dtype=int), index=pd.RangeIndex(10, 10 + n_labels), name="label")
        return (X.to_numpy(), y.to_numpy()) if self.as_arrays else (X, y)


class TestEveryBuiltInDataset(unittest.TestCase):
    def test_the_built_in_datasets_are_registered(self):
        self.assertEqual([key for key in DATASETS if key in BUILT_IN], BUILT_IN)

    def test_the_stream_has_the_promised_form(self):
        for key in BUILT_IN:
            dataset = DATASETS[key]
            with self.subTest(dataset=key):
                X, y = dataset.generate(**_small(dataset))

                self.assertIsInstance(X, pd.DataFrame)
                self.assertIsInstance(y, pd.Series)
                self.assertEqual(len(X), 120)
                self.assertTrue(X.index.equals(pd.RangeIndex(120)))
                self.assertTrue(y.index.equals(pd.RangeIndex(120)))
                self.assertTrue(all(isinstance(column, str) for column in X.columns))
                self.assertEqual(len(set(X.columns)), X.shape[1])
                self.assertFalse(X.isna().any().any())
                self.assertIsNotNone(y.name)
                self.assertGreaterEqual(y.nunique(), 2)

    def test_the_same_parameters_give_the_same_stream_and_another_seed_gives_another(self):
        for key in BUILT_IN:
            dataset = DATASETS[key]
            with self.subTest(dataset=key):
                X, y = dataset.generate(**_small(dataset))
                X_again, y_again = dataset.generate(**_small(dataset))
                X_other, _ = dataset.generate(**_small(dataset), random_seed=7)

                pd.testing.assert_frame_equal(X, X_again)
                pd.testing.assert_series_equal(y, y_again)
                self.assertFalse(X.equals(X_other))

    def test_parameters_of_the_constructor_and_of_the_call_give_the_same_stream(self):
        for key in BUILT_IN:
            dataset = DATASETS[key]
            with self.subTest(dataset=key):
                X, y = dataset.generate(**_small(dataset))
                X_built, y_built = type(dataset)(**_small(dataset)).generate()

                pd.testing.assert_frame_equal(X, X_built)
                pd.testing.assert_series_equal(y, y_built)

    def test_a_call_with_parameters_leaves_the_registered_dataset_unchanged(self):
        for key in BUILT_IN:
            dataset = DATASETS[key]
            with self.subTest(dataset=key):
                before = dataset.get_params()
                dataset.generate(**_small(dataset), random_seed=3)

                self.assertEqual(dataset.get_params(), before)
                self.assertEqual(before, type(dataset).default_params())

    def test_the_parameters_are_those_of_the_constructor(self):
        for key in [*BUILT_IN, *DOWNLOADS]:
            dataset = DATASETS[key]
            with self.subTest(dataset=key):
                params = dataset.get_params()

                self.assertEqual(list(params), list(type(dataset).default_params()))
                self.assertIn("random_seed", params)
                self.assertNotIn("name", params)

    def test_an_unknown_parameter_is_rejected(self):
        for key in [*BUILT_IN, *DOWNLOADS]:
            with self.subTest(dataset=key), self.assertRaises(ConfigurationError) as raised:
                DATASETS[key].generate(n_sampels_before=10)
            self.assertIn("n_sampels_before", str(raised.exception))

    def test_the_dashboard_methods_are_gone(self):
        for method in ("get_settings_schema", "get_available_settings"):
            self.assertFalse(hasattr(BaseDataset, method))


class TestParameters(unittest.TestCase):
    def test_set_params_returns_the_dataset_and_changes_it(self):
        dataset = SeaDriftDataset()

        self.assertIs(dataset.set_params(n_features=2, random_seed=1), dataset)
        self.assertEqual((dataset.n_features, dataset.random_seed), (2, 1))
        self.assertEqual(dataset.generate(n_samples_before=10, n_samples_after=10)[0].shape, (20, 2))

    def test_set_params_names_the_valid_parameters(self):
        with self.assertRaises(ConfigurationError) as raised:
            PlaneMultiWindowDataset().set_params(n_features=2)

        self.assertIn("num_windows, window_length, drift_positions, drift_duration, random_seed", str(raised.exception))

    def test_the_additional_parameters_of_a_multi_window_dataset_are_listed(self):
        self.assertEqual(
            list(RbfMultiWindowDataset.default_params()),
            [
                "num_windows",
                "window_length",
                "drift_positions",
                "drift_duration",
                "n_informative",
                "n_centroids",
                "random_seed",
            ],
        )

    def test_values_outside_the_allowed_range_are_rejected(self):
        cases = [
            (SeaDriftDataset(), {"n_samples_before": 0}),
            (SeaDriftDataset(), {"n_samples_after": 2.5}),
            (SeaDriftDataset(), {"n_features": 4}),
            (SeaDriftDataset(), {"drift_width": -1}),
            (HyperplaneDriftDataset(), {"n_features": 1}),
            (HyperplaneDriftDataset(), {"n_features": 3, "n_drift_features": 4}),
            (DATASETS["linear_weight_inversion_drift"], {"n_drift_features": 0}),
            (DATASETS["rbf_drift"], {"noise": 1.5}),
            (PlaneMultiWindowDataset(), {"num_windows": 0}),
            (PlaneMultiWindowDataset(), {"window_length": 0}),
            (PlaneMultiWindowDataset(), {"drift_duration": -1}),
            (PlaneMultiWindowDataset(), {"drift_positions": "100, 200"}),
            (PlaneMultiWindowDataset(), {"drift_positions": [100, -5]}),
            (PlaneMultiWindowDataset(), {"drift_positions": 100}),
        ]
        for dataset, params in cases:
            with self.subTest(dataset=dataset.name, params=params), self.assertRaises(ConfigurationError):
                dataset.generate(**params)

    def test_a_configuration_error_is_a_value_error(self):
        with self.assertRaises(ValueError):
            HyperplaneDriftDataset(n_features=5, n_drift_features=6).generate()

    def test_drift_positions_change_the_stream(self):
        dataset = PlaneMultiWindowDataset(num_windows=4, window_length=50)

        _, early = dataset.generate(drift_positions=[50])
        _, late = dataset.generate(drift_positions=[150])
        _, as_tuple = dataset.generate(drift_positions=(150,))

        self.assertFalse(early.equals(late))
        pd.testing.assert_series_equal(late, as_tuple)

    def test_without_positions_one_drift_is_placed_at_sample_500(self):
        dataset = PlaneMultiWindowDataset(num_windows=3, window_length=300)

        pd.testing.assert_series_equal(dataset.generate()[1], dataset.generate(drift_positions=[500])[1])


class TestRegistryAccess(unittest.TestCase):
    def test_get_dataset_returns_the_registered_object(self):
        self.assertIs(get_dataset("sea_drift"), DATASETS["sea_drift"])

    def test_an_unknown_name_is_rejected_with_the_known_names(self):
        with self.assertRaises(ConfigurationError) as raised:
            get_dataset("see_drift")

        self.assertIn("sea_drift", str(raised.exception))


class TestBaseDataset(unittest.TestCase):
    def test_the_label_is_built_from_the_name(self):
        self.assertEqual(_Toy().display_name, "Toy Stream")

    def test_the_parameters_follow_the_constructor(self):
        self.assertEqual(_Toy.default_params(), {"n_samples": 4, "n_labels": None, "as_arrays": False})
        self.assertEqual(_Toy(n_samples=6).get_params(), {"n_samples": 6, "n_labels": None, "as_arrays": False})

    def test_generate_gives_string_columns_and_a_fresh_index(self):
        X, y = _Toy().generate()

        self.assertEqual(list(X.columns), ["0", "1"])
        self.assertTrue(X.index.equals(pd.RangeIndex(4)))
        self.assertTrue(y.index.equals(pd.RangeIndex(4)))
        self.assertEqual(y.name, "label")

    def test_features_and_labels_of_different_length_are_rejected(self):
        with self.assertRaises(DataValidationError):
            _Toy(n_labels=3).generate()

    def test_a_result_that_is_not_a_frame_and_a_series_is_rejected(self):
        with self.assertRaises(DataValidationError):
            _Toy().generate(as_arrays=True)


class TestConfiguredDatasets(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(5)
        self.X_a = pd.DataFrame(rng.normal(0, 1, (200, 3)), columns=["a", "b", "c"])
        self.X_b = pd.DataFrame(rng.normal(1, 2, (200, 3)), columns=["a", "b", "c"])
        self.y_a = pd.Series((self.X_a["a"] > 0).astype(int), name="target")
        self.y_b = pd.Series((self.X_b["b"] > 1).astype(int), name="target")

    def _semi_synthetic(self, **params) -> SemiSyntheticDriftDataset:
        return SemiSyntheticDriftDataset(name="s", X_a=self.X_a, y_a=self.y_a, X_b=self.X_b, y_b=self.y_b, **params)

    def test_the_semi_synthetic_parameters_leave_out_the_data_and_the_names(self):
        params = self._semi_synthetic(schedule="abrupt", n_samples=300, t_0=100).get_params()

        self.assertEqual((params["schedule"], params["n_samples"], params["t_0"]), ("abrupt", 300, 100))
        self.assertFalse({"name", "display_name", "X_a", "y_a", "X_b", "y_b", "static_file_path"} & set(params))

    def test_a_semi_synthetic_call_with_parameters_updates_the_ground_truth_only(self):
        dataset = self._semi_synthetic(schedule="abrupt", n_samples=300, t_0=100)
        dataset.generate()
        self.assertEqual(dataset.ground_truth_drift_points, [100])

        X, _ = dataset.generate(t_0=180)

        self.assertEqual(len(X), 300)
        self.assertEqual(dataset.ground_truth_drift_points, [180])
        self.assertEqual(dataset.t_0, 100)

    def test_a_semi_synthetic_dataset_rejects_unknown_parameters_and_missing_concepts(self):
        with self.assertRaises(ConfigurationError):
            self._semi_synthetic().generate(window_length=100)
        with self.assertRaises(ConfigurationError):
            SemiSyntheticDriftDataset(name="empty").generate()

    def test_an_imported_dataset_takes_its_parameters_from_the_registry(self):
        frame = self.X_a.assign(label=self.y_a.to_numpy(), other=1 - self.y_a.to_numpy())
        with tempfile.TemporaryDirectory() as folder:
            registry = DatasetRegistry(data_dir=folder)
            registry.save_dataset("saved", io.BytesIO(frame.to_csv(index=False).encode()), "label", ["a", "b"])
            dataset = ImportedCSVDataset("saved", registry.get_dataset_info("saved"), registry)

            X, y = dataset.generate()
            X_other, y_other = dataset.generate(target_column="other", features=["c"])

            self.assertEqual(dataset.get_params(), {"target_column": "label", "features": ["a", "b"]})
            self.assertEqual((list(X.columns), y.name), (["a", "b"], "label"))
            self.assertEqual((list(X_other.columns), y_other.name), (["c"], "other"))
            with self.assertRaises(DataValidationError):
                dataset.generate(target_column="missing")


if __name__ == "__main__":
    unittest.main()
