"""The dataset stitcher dialog: it previews every drift schedule and registers the blended stream."""

import os
import tempfile
import unittest
from unittest import mock

try:
    from streamlit.testing.v1 import AppTest
except ImportError:
    raise unittest.SkipTest("streamlit is not installed") from None

from stride.datasets import DATA_DIR_VARIABLE, DatasetRegistry, DriftBlender, reload_datasets

SCRIPT = (
    "from stride.dashboard.components.modals.dataset_stitcher import open_dataset_stitcher_modal\n\n"
    "open_dataset_stitcher_modal()\n"
)
SCHEDULES = ["abrupt", "gradual", "incremental", "recurring"]


class TestDatasetStitcher(unittest.TestCase):
    def setUp(self):
        # Registered datasets go to a directory of this test.
        self.directory = tempfile.TemporaryDirectory()
        patched = mock.patch.dict(os.environ, {DATA_DIR_VARIABLE: self.directory.name})
        patched.start()
        self.addCleanup(reload_datasets)
        self.addCleanup(patched.stop)
        self.addCleanup(self.directory.cleanup)

    def _assert_clean(self, at: AppTest, step: str) -> None:
        self.assertEqual([str(e.value) for e in at.exception], [], step)
        self.assertEqual([e.value for e in at.error], [], step)

    def test_every_schedule_is_previewed(self):
        at = AppTest.from_string(SCRIPT, default_timeout=300).run()
        self._assert_clean(at, "opening")
        labels = [label.split(" ")[0].lower() for label in at.selectbox(key="stitch_schedule").options]
        self.assertEqual(labels, SCHEDULES)

        for schedule in SCHEDULES:
            at.selectbox(key="stitch_schedule").set_value(schedule).run()
            self._assert_clean(at, schedule)
            self.assertEqual(at.session_state["stitch_schedule"], schedule)
            self.assertIn("Transition Probability Preview", " ".join(m.value for m in at.markdown))

    def test_the_blended_stream_is_registered_with_its_change_points(self):
        at = AppTest.from_string(SCRIPT, default_timeout=300).run()
        at.selectbox(key="stitch_schedule").set_value("gradual").run()
        at.text_input(key="stitch_final_name").set_value("stitched for the test").run()
        settings = {key: at.session_state[key] for key in ("stitch_n_samples", "stitch_t_0", "stitch_width", "stitch_seed")}

        next(button for button in at.button if "Stitch & Register" in button.label).click().run()
        self._assert_clean(at, "registering")

        saved = DatasetRegistry().list_datasets()
        self.assertEqual(list(saved), ["stitched for the test"])
        self.assertTrue(os.path.isfile(os.path.join(self.directory.name, saved["stitched for the test"]["filename"])))
        self.assertEqual(at.session_state["selected_dataset_key"], "stitched for the test")
        # The recipe holds the change points of the schedule that was previewed.
        blender = DriftBlender(
            schedule="gradual",
            n_samples=settings["stitch_n_samples"],
            t_0=settings["stitch_t_0"],
            w=settings["stitch_width"],
            random_state=settings["stitch_seed"],
        )
        points, intervals = blender.ground_truth()
        recipe = saved["stitched for the test"]["recipe"]
        self.assertEqual(recipe["ground_truth_drift_points"], points)
        self.assertEqual([tuple(interval) for interval in recipe["drift_intervals"]], intervals)


if __name__ == "__main__":
    unittest.main()
