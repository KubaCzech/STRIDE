"""The conventions of the plotting functions (see `docs/api/plotting.md`), checked on every one of them."""

import importlib
import inspect
import unittest

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from stride.plotting import plot_class_share_over_time, plot_feature_target_relationship
from stride.xai.clustering.visualization import plot_centers_shift
from stride.xai.recurrence.visualization import (
    plot_distance_matrix,
    plot_distance_to_all_windows,
    plot_threshold_analysis_results,
)

MODULES = (
    "stride.plotting.stream",
    "stride.drift.visualization",
    "stride.xai.stats.visualization",
    "stride.xai.clustering.visualization",
    "stride.xai.boundary.visualization",
    "stride.xai.importance.visualization",
    "stride.xai.recurrence.visualization",
)
WINDOWS = ["X_before", "y_before", "X_after", "y_after"]


def _public_functions():
    for module_name in MODULES:
        module = importlib.import_module(module_name)
        for name, function in vars(module).items():
            if inspect.isfunction(function) and function.__module__ == module_name and not name.startswith("_"):
                yield f"{module_name}.{name}", name, function


class TestSignatures(unittest.TestCase):
    def test_there_are_plotting_functions_to_check(self):
        self.assertGreater(len([name for _, name, _ in _public_functions() if name.startswith("plot_")]), 30)

    def test_names(self):
        for path, name, _ in _public_functions():
            with self.subTest(path):
                self.assertFalse(name.startswith(("visualize_", "show_", "draw_")), "a plotting function is named plot_<what>")

    def test_no_show_argument_and_a_declared_return_type(self):
        for path, name, function in _public_functions():
            if not name.startswith("plot_"):
                continue
            signature = inspect.signature(function)
            with self.subTest(path):
                self.assertNotIn("show", signature.parameters)
                self.assertIsNot(signature.return_annotation, inspect.Signature.empty)

    def test_ax_and_save_come_last(self):
        for path, name, function in _public_functions():
            if not name.startswith("plot_"):
                continue
            parameters = list(inspect.signature(function).parameters)
            with self.subTest(path):
                if "save" in parameters:
                    self.assertEqual(parameters[-1], "save")
                if "ax" in parameters:
                    self.assertEqual(parameters.index("ax"), len(parameters) - (2 if "save" in parameters else 1))

    def test_the_windows_come_first_in_the_order_of_the_analyzers(self):
        for path, name, function in _public_functions():
            if not name.startswith("plot_"):
                continue
            parameters = list(inspect.signature(function).parameters)
            given = [p for p in parameters if p in WINDOWS]
            with self.subTest(path):
                if len(given) == 4:
                    self.assertEqual(parameters[:4], WINDOWS)
                elif given:
                    self.assertEqual(parameters[: len(given)], given)
                    self.assertEqual(given, [w for w in WINDOWS if w in given])
                self.assertFalse([p for p in parameters if p.startswith("_")], "no unused arguments")


class _Storage:
    """Storage that knows only the distances from one window to the others."""

    def compare_window_to_all(self, window_nr, measure="centroid_displacement"):
        return pd.Series([0.0, 0.2, 0.9, 0.8, 0.1])


class TestBehaviour(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(0)
        self.X_before = pd.DataFrame(rng.normal(size=(40, 2)), columns=["a", "b"])
        self.X_after = self.X_before + 1.0
        self.y = rng.integers(0, 2, 40)
        self.matrix = pd.DataFrame(rng.random((5, 5)))

    def tearDown(self):
        plt.close("all")

    def test_single_panel_figures_draw_on_given_axes(self):
        labels = np.arange(40) % 2
        results = [
            {"threshold": t, "accuracy": 1, "precision": 1, "recall": 1, "f1": 1, "fpr": 0, "fnr": 0} for t in (0.1, 0.2)
        ]
        calls = {
            "centers_shift": lambda ax: plot_centers_shift(self.X_before, self.X_after, labels, labels, ax=ax),
            "distance_matrix": lambda ax: plot_distance_matrix(self.matrix, drift_windows=[2], ax=ax),
            "distance_to_all": lambda ax: plot_distance_to_all_windows(_Storage(), 1, drift_windows=[2], ax=ax),
            "threshold_analysis": lambda ax: plot_threshold_analysis_results(results, ax=ax),
            "class_share": lambda ax: plot_class_share_over_time(self.y, ax=ax),
        }
        for name, call in calls.items():
            with self.subTest(name):
                fig, (used, untouched) = plt.subplots(1, 2)

                self.assertIs(call(used), fig)
                self.assertTrue(used.has_data())
                self.assertFalse(untouched.has_data())
                self.assertEqual(len(plt.get_fignums()), 1)
                plt.close(fig)

    def test_without_axes_a_new_figure_is_returned_and_not_shown(self):
        shown = []
        original, plt.show = plt.show, lambda *args, **kwargs: shown.append(True)
        try:
            first = plot_distance_matrix(self.matrix)
            second = plot_distance_matrix(self.matrix)
        finally:
            plt.show = original

        self.assertIsNot(first, second)
        self.assertEqual(shown, [])

    def test_the_scatter_variant_is_the_same_on_every_call_and_leaves_the_global_generator_alone(self):
        np.random.seed(123)
        expected = np.random.random()
        np.random.seed(123)

        first = plot_feature_target_relationship(self.X_before, self.y, self.X_after, self.y, viz_type="scatter")
        second = plot_feature_target_relationship(self.X_before, self.y, self.X_after, self.y, viz_type="scatter")

        offsets = [fig.axes[0].collections[0].get_offsets() for fig in (first, second)]
        np.testing.assert_array_equal(offsets[0], offsets[1])
        self.assertEqual(np.random.random(), expected)

    def test_frames_give_the_feature_names(self):
        fig = plot_feature_target_relationship(self.X_before, self.y, self.X_after, self.y)

        self.assertEqual([ax.get_title() for ax in fig.axes], ["a Distributions", "b Distributions"])


if __name__ == "__main__":
    unittest.main()
