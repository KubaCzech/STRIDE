"""Smoke test of the dashboard: the real app renders every tab on a small data set without an error.

The data set has 2400 samples and four features; at sample 1200 the first feature shifts and the
class starts to depend on another feature. With windows of 200 samples the stream has 12 windows.
"""

import unittest

import numpy as np
import pandas as pd

try:
    from streamlit.testing.v1 import AppTest
except ImportError as error:
    raise unittest.SkipTest("the dashboard tests need the 'dashboard' extra") from error

from stride.dashboard.cli import app_path
from stride.dashboard.components.tabs.decision_boundary import data_fingerprint
from stride.datasets import DATASETS, BaseDataset
from stride.models import MLPModel, RandomForestModel, build_online_estimator

APP = str(app_path())
DATASET_KEY = "smoke_test_stream"
DRIFT_AT = 1200
WINDOW_LENGTH = 200
SIDEBAR_SECTIONS = ["Global Settings", "Dataset Selection", "Model Configuration", "Analysis Window Selection"]


class _SmokeDataset(BaseDataset):
    # The known change point, as a stitched (semi-synthetic) stream reports it.
    ground_truth_drift_points = [DRIFT_AT]
    drift_intervals = [(DRIFT_AT - 100, DRIFT_AT + 100)]

    @property
    def name(self) -> str:
        return DATASET_KEY

    @property
    def display_name(self) -> str:
        return "Smoke test stream"

    def __init__(self, random_seed: int = 0) -> None:
        self.random_seed = random_seed

    def _generate(self) -> tuple[pd.DataFrame, pd.Series]:
        rng = np.random.default_rng(self.random_seed)
        X = pd.DataFrame(rng.normal(size=(2 * DRIFT_AT, 4)), columns=["f1", "f2", "f3", "f4"])
        X.iloc[DRIFT_AT:, 0] += 2.0
        before = np.arange(2 * DRIFT_AT) < DRIFT_AT
        y = pd.Series(np.where(before, X["f1"] > 0, X["f2"] > 0).astype(int), name="target")
        return X, y


class TestDashboardSmoke(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        DATASETS[DATASET_KEY] = _SmokeDataset()

    @classmethod
    def tearDownClass(cls):
        DATASETS.pop(DATASET_KEY, None)

    def _open(self, tab: str) -> AppTest:
        """Open the app on the given tab, comparing the first window with one after the drift."""
        at = AppTest.from_file(APP, default_timeout=600)
        at.session_state["selected_dataset_key"] = DATASET_KEY
        at.session_state["active_tab"] = tab
        at.run()
        next(n for n in at.number_input if n.label == "Window Length (Samples)").set_value(WINDOW_LENGTH)
        at.run()
        at.number_input(key="window_after_input").set_value(8)
        at.run()
        self._assert_clean(at, tab)
        return at

    def _assert_clean(self, at: AppTest, step: str) -> None:
        self.assertFalse(at.exception, f"{step}: {[e.value for e in at.exception]}")
        self.assertFalse(at.error, f"{step}: {[e.value for e in at.error]}")
        self.assertEqual(at.radio[0].value, step.split(":")[0])
        subheaders = [s.value for s in at.subheader]
        for section in SIDEBAR_SECTIONS:
            self.assertIn(section, subheaders)

    def test_dataset_overview(self):
        at = self._open("Dataset Overview")

        self.assertEqual([tab.label for tab in at.tabs], ["📋 Data Stream Preview", "📊 Feature Summary Statistics"])
        self.assertGreaterEqual(len(at.dataframe), 1)

    def test_data_comparison(self):
        at = self._open("Data Comparison")

        self.assertFalse(at.warning)

    def test_statistical_tests(self):
        at = self._open("Statistical Tests")

        subheaders = [s.value for s in at.subheader]
        self.assertIn("Results by Test", subheaders)
        self.assertIn("Results by Feature and Class", subheaders)

    def test_clustering(self):
        at = self._open("Clustering")

        subheaders = [s.value for s in at.subheader]
        for section in ("What Changed", "Clusters Before and After", "Centroid Shifts", "Feature Changes per Cluster"):
            self.assertIn(section, subheaders)

    def test_feature_importance(self):
        at = self._open("Feature Importance")

        subheaders = [s.value for s in at.subheader]
        self.assertIn("Concept Drift (P(Y|X))", subheaders)
        self.assertIn("Predictive Power Shift", subheaders)

    def test_decision_boundary(self):
        at = self._open("Decision Boundary")

        drift_rate = [i.value for i in at.info if i.value.startswith("Drift Rate (Disagreement)")]
        self.assertEqual(len(drift_rate), 1)
        # The class depends on another feature after the drift, so the two classifiers disagree often.
        # (The analysis has to be repeated for the window chosen last, not kept from the first run.)
        self.assertGreater(float(drift_rate[0].split(":")[1].strip().rstrip("%")), 20.0)

    def test_drift_detection_runs_with_the_default_model(self):
        at = self._open("Drift Detection")
        self.assertFalse(at.warning, "the default model must be usable for online learning")

        at.button(key="ddm_generate").click().run()
        self._assert_clean(at, "Drift Detection: error stream")
        self.assertEqual(len(at.session_state["ddm_error_stream"]), 2 * DRIFT_AT)

        at.button(key="ddm_run").click().run()
        self._assert_clean(at, "Drift Detection: detection")
        drifts = at.session_state["ddm_drift_descriptions"]
        self.assertGreaterEqual(len(drifts), 1)
        self.assertTrue(any(DRIFT_AT < drift.detected_at < DRIFT_AT + 300 for drift in drifts))
        self.assertIn("Error Rate Over Time", [s.value for s in at.subheader])
        # Every drift is compared with the known change point of the stream.
        latency = [i.value for i in at.info if "Ground Truth Latency" in i.value]
        self.assertEqual(len(latency), len(drifts))
        self.assertIn(f"$t_0={DRIFT_AT}$", latency[0])
        self.assertIn(f"From Transition Start (t={DRIFT_AT - 100})", latency[0])

    def test_prototype_analysis_processes_the_stream(self):
        at = self._open("Prototype Analysis")
        self.assertEqual(
            [tab.label for tab in at.tabs],
            ["Data Processing", "Global View", "Window Comparison", "Local Analysis", "Distance Matrix"],
        )

        at.button(key="prototype_process").click().run()
        self._assert_clean(at, "Prototype Analysis: processing")

        self.assertTrue(at.session_state["prototype_processing_complete"])
        explanation = at.session_state["prototype_explanation"]
        self.assertEqual(len(explanation.details["labels"]), 2 * DRIFT_AT // WINDOW_LENGTH)
        self.assertEqual(explanation.to_frame("distances").shape, (12, 12))
        # The concept changes between windows 5 and 6.
        self.assertTrue(any(5 <= window <= 8 for window in explanation.details["drift_windows"]))

        # Every view is drawn from the processed stream: the statistics, the comparison and one window.
        metrics = [(metric.label, metric.value) for metric in at.metric]
        self.assertIn(("Total Windows", "12"), metrics)
        self.assertIn(("Total Samples", f"{2 * DRIFT_AT:,}"), metrics)  # of the stream
        self.assertIn(("Total Samples", str(WINDOW_LENGTH)), metrics)  # of the inspected window
        self.assertIn(("Window ID", "6"), metrics)
        self.assertIn("Window Statistics", [s.value for s in at.subheader])
        self.assertTrue(any("samples have their closest prototype from class" in m.value for m in at.markdown))

        # The windows are clustered again from the stored prototypes, without training the model again.
        storage = explanation.details["storage"]
        at.selectbox(key="prototype_measure").set_value("prototype_reassignment_impact").run()
        at.button(key="prototype_recompute").click().run()
        self._assert_clean(at, "Prototype Analysis: recomputation")
        again = at.session_state["prototype_explanation"]
        self.assertEqual(again.details["measure"], "prototype_reassignment_impact")
        self.assertIs(again.details["storage"], storage)


class TestDataFingerprint(unittest.TestCase):
    """The decision boundary is computed again only when the analysed windows change."""

    def setUp(self):
        self.X, self.y = _SmokeDataset().generate()

    def test_the_same_windows_give_the_same_digest(self):
        first = data_fingerprint(self.X.iloc[:200], self.y.iloc[:200])
        second = data_fingerprint(self.X.iloc[:200].copy(), self.y.iloc[:200].to_numpy())

        self.assertEqual(first, second)

    def test_another_window_of_the_same_shape_gives_another_digest(self):
        first = data_fingerprint(self.X.iloc[:200], self.y.iloc[:200])
        second = data_fingerprint(self.X.iloc[200:400], self.y.iloc[200:400])

        self.assertNotEqual(first, second)

    def test_text_labels_are_supported(self):
        labels = self.y.map({0: "no", 1: "yes"})

        self.assertEqual(data_fingerprint(labels.iloc[:50]), data_fingerprint(labels.iloc[:50].to_numpy()))
        self.assertNotEqual(data_fingerprint(labels.iloc[:50]), data_fingerprint(labels.iloc[50:100]))


class TestOnlineEstimator(unittest.TestCase):
    def test_the_scaling_step_is_left_out_for_online_learning(self):
        estimator, scaling_left_out = build_online_estimator(MLPModel, {"hidden_layer_sizes": (5,)})

        self.assertTrue(hasattr(estimator, "partial_fit"))
        self.assertTrue(scaling_left_out)
        self.assertEqual(estimator.hidden_layer_sizes, (5,))

    def test_a_model_without_scaling_is_used_as_it_is(self):
        estimator, scaling_left_out = build_online_estimator(MLPModel, {"scale_features": False})

        self.assertTrue(hasattr(estimator, "partial_fit"))
        self.assertFalse(scaling_left_out)

    def test_a_model_that_cannot_learn_incrementally_gives_none(self):
        self.assertEqual(build_online_estimator(RandomForestModel), (None, False))


if __name__ == "__main__":
    unittest.main()
