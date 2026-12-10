"""Characterisation tests of the base classes, the exceptions and the datasets read from a registry."""

import io
import tempfile
import unittest

import numpy as np
import pandas as pd

import stride
from stride.datasets import DATASETS, BaseDataset, DatasetRegistry, ImportedCSVDataset, RiverDataset, RiverDatasetType
from stride.exceptions import (
    ConfigurationError,
    DataValidationError,
    DimensionalityError,
    DriftDetectionError,
    OptionalDependencyError,
    StrideError,
)
from stride.models import MODELS, BaseModel


class TestExceptions(unittest.TestCase):
    def test_every_exception_derives_from_the_base(self):
        exceptions = (
            OptionalDependencyError,
            DriftDetectionError,
            DimensionalityError,
            DataValidationError,
            ConfigurationError,
        )
        for exception in exceptions:
            with self.subTest(exception=exception.__name__):
                self.assertTrue(issubclass(exception, StrideError))
                self.assertIs(getattr(stride, exception.__name__), exception)

    def test_a_missing_dependency_names_the_extra_to_install(self):
        error = OptionalDependencyError(package_name="plotly", feature_name="drift plot", extra_name="vis")

        self.assertEqual((error.package_name, error.feature_name, error.extra_name), ("plotly", "drift plot", "vis"))
        self.assertIn("pip install stride-xai[vis]", str(error))

    def test_the_extra_defaults_to_the_package(self):
        error = OptionalDependencyError(package_name="shap", feature_name="SHAP")

        self.assertEqual(error.extra_name, "shap")

    def test_a_plain_message_is_kept(self):
        error = OptionalDependencyError("something is missing")

        self.assertEqual(str(error), "something is missing")
        self.assertEqual((error.feature_name, error.extra_name), ("", ""))


class TestBaseClasses(unittest.TestCase):
    def test_the_base_classes_cannot_be_instantiated(self):
        for base in (BaseDataset, BaseModel):
            with self.subTest(base=base.__name__), self.assertRaises(TypeError):
                base()

    def test_every_registered_dataset_follows_the_contract(self):
        self.assertGreaterEqual(len(DATASETS), 12)
        for key, dataset in DATASETS.items():
            with self.subTest(dataset=key):
                self.assertIsInstance(dataset, BaseDataset)
                self.assertEqual(dataset.name, key)
                self.assertIsInstance(dataset.display_name, str)
                self.assertIsInstance(dataset.get_params(), dict)

    def test_every_registered_model_follows_the_contract(self):
        for key, model_class in MODELS.items():
            with self.subTest(model=key):
                model = model_class()
                self.assertIsInstance(model, BaseModel)
                self.assertEqual(model.name, key)
                self.assertIsInstance(model.display_name, str)
                self.assertTrue(hasattr(model.get_model(), "fit"))


class TestImportedCSVDataset(unittest.TestCase):
    def setUp(self):
        self.folder = tempfile.TemporaryDirectory()
        self.addCleanup(self.folder.cleanup)
        rng = np.random.default_rng(0)
        self.frame = pd.DataFrame(rng.normal(size=(30, 3)), columns=["a", "b", "c"])
        self.frame["label"] = (self.frame["a"] > 0).astype(int)
        self.registry = DatasetRegistry(data_dir=self.folder.name)

    def _save(self, name: str, selected_features: list[str] | None = None, target: str = "label") -> ImportedCSVDataset:
        self.registry.save_dataset(name, io.BytesIO(self.frame.to_csv(index=False).encode()), target, selected_features)
        return ImportedCSVDataset(name, self.registry.get_dataset_info(name), self.registry)

    def test_a_saved_file_is_read_back(self):
        dataset = self._save("my data")

        X, y = dataset.generate()

        self.assertEqual((dataset.name, dataset.display_name), ("my data", "my data (Imported)"))
        self.assertEqual(self.registry.get_dataset_info("my data")["filename"], "my_data.csv")
        self.assertEqual(list(X.columns), ["a", "b", "c"])
        np.testing.assert_allclose(X.to_numpy(), self.frame[["a", "b", "c"]].to_numpy())
        self.assertEqual(y.tolist(), self.frame["label"].tolist())

    def test_only_the_selected_features_are_returned(self):
        dataset = self._save("subset", selected_features=["c", "a", "label", "missing"])

        X, _ = dataset.generate()

        self.assertEqual(list(X.columns), ["c", "a"])
        self.assertEqual(dataset.get_params(), {"target_column": "label", "features": ["c", "a", "label", "missing"]})

    def test_a_second_registry_on_the_same_folder_sees_the_dataset(self):
        self._save("shared")

        again = DatasetRegistry(data_dir=self.folder.name)

        self.assertEqual(again.list_datasets()["shared"]["type"], "imported_csv")

    def test_a_missing_target_column_raises(self):
        dataset = self._save("no target", target="nope")

        with self.assertRaises(ValueError):
            dataset.generate()

    def test_a_deleted_dataset_cannot_be_read(self):
        dataset = self._save("gone")
        self.registry.delete_dataset("gone")

        self.assertEqual(self.registry.list_datasets(), {})
        with self.assertRaises(FileNotFoundError):
            dataset.generate()


class TestRiverDataset(unittest.TestCase):
    """Only what needs no download: the data of Elec2 are fetched on the first call of `generate`."""

    def test_names_and_parameters(self):
        dataset = RiverDataset(RiverDatasetType.ELECTRICITY.value)

        self.assertEqual((dataset.name, dataset.display_name), ("electricity_drift", "Electricity Drift"))
        self.assertEqual(dataset.get_params(), {"size_of_block": 2000, "starting_point": None, "random_seed": 42})
        self.assertIn("electricity_drift", DATASETS)

    def test_an_unknown_name_raises(self):
        with self.assertRaises(ValueError):
            RiverDataset("Weather")


if __name__ == "__main__":
    unittest.main()
