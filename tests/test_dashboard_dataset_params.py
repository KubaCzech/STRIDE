"""The dashboard translates its settings into the parameters of the datasets."""

import unittest

from stride.dashboard.config.dataset_schemas import DATASET_DEFAULT_PARAMS, DATASET_SETTINGS_SCHEMAS
from stride.dashboard.utils import accepted_params, default_dataset_params, generation_params, parse_drift_positions
from stride.datasets import DATASETS


class TestGenerationParams(unittest.TestCase):
    def test_lengths_in_windows_become_samples(self):
        params = generation_params(DATASETS["sea_drift"], {"n_windows_before": 3, "n_windows_after": 2}, 200)

        self.assertEqual((params["n_samples_before"], params["n_samples_after"]), (600, 400))
        self.assertNotIn("n_windows_before", params)

    def test_the_defaults_of_the_dashboard_apply_without_settings(self):
        one_drift = generation_params(DATASETS["hyperplane_drift"], {}, 100)
        rbf = generation_params(DATASETS["rbf_drift"], {}, 100)
        long_stream = generation_params(DATASETS["plane_multi_window"], {}, 100)

        self.assertEqual((one_drift["n_samples_before"], one_drift["n_samples_after"]), (1000, 1000))
        self.assertEqual((rbf["n_samples_before"], rbf["n_samples_after"]), (100, 100))
        self.assertEqual(long_stream["drift_positions"], [28000, 52000, 70000])
        self.assertEqual((long_stream["num_windows"], long_stream["window_length"]), (100, 100))

    def test_the_text_of_the_drift_positions_is_parsed(self):
        params = generation_params(DATASETS["sea_multi_window"], {"drift_positions": "150, 300 ,"}, 100)

        self.assertEqual(params["drift_positions"], [150, 300])
        self.assertEqual(parse_drift_positions("  "), [])
        self.assertEqual(parse_drift_positions([1, 2]), [1, 2])

    def test_settings_that_the_dataset_does_not_have_are_left_out(self):
        dataset = DATASETS["rbf_drift"]
        params = generation_params(dataset, {"n_features": 4, "default": True, "gamma": 10.0}, 50)

        self.assertEqual(params["gamma"], 10.0)
        self.assertEqual(set(params), set(dataset.get_params()))
        self.assertEqual(accepted_params(dataset, {"window_length": 5, "noise": 0.1}), {"noise": 0.1})

    def test_every_built_in_dataset_generates_from_its_default_settings(self):
        for key, dataset in DATASETS.items():
            if key == "electricity_drift" or type(dataset).__name__ in ("ImportedCSVDataset", "SemiSyntheticDriftDataset"):
                continue
            with self.subTest(dataset=key):
                params = generation_params(dataset, {}, 20)
                params.update(accepted_params(dataset, {"num_windows": 2}))

                X, y = dataset.generate(**params)

                self.assertEqual(len(X), len(y))
                self.assertGreater(len(X), 0)

    def test_the_defaults_name_registered_datasets_and_their_form_fields(self):
        for key, defaults in DATASET_DEFAULT_PARAMS.items():
            with self.subTest(dataset=key):
                self.assertIn(key, DATASETS)
                fields = {field["name"] for field in DATASET_SETTINGS_SCHEMAS[key]}
                self.assertLessEqual(set(defaults), fields)
                self.assertLessEqual(set(defaults), set(default_dataset_params(DATASETS[key])))

    def test_every_form_field_is_a_parameter_or_a_length_in_windows(self):
        for key, schema in DATASET_SETTINGS_SCHEMAS.items():
            if key not in DATASETS:
                continue
            known = set(DATASETS[key].get_params()) | {"n_windows_before", "n_windows_after"}
            with self.subTest(dataset=key):
                self.assertLessEqual({field["name"] for field in schema}, known)


if __name__ == "__main__":
    unittest.main()
