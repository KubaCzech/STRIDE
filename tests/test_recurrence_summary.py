"""Tables and plots that describe the windows of a stream and their prototypes."""

import math
import unittest

import numpy as np

from stride.exceptions import ConfigurationError
from stride.recurrence import (
    WINDOW_SUMMARY_COLUMNS,
    FullWindowStorage,
    class_counts,
    nearest_prototype_class,
    prototype_counts,
    prototype_coverage,
    prototype_feature_statistics,
    summarize_windows,
)

try:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.figure import Figure

    from stride.recurrence import (
        describe_window,
        plot_class_shares,
        plot_prototype_comparison,
        plot_prototype_counts,
        plot_window_class_counts,
        plot_window_prototypes,
    )

    HAS_PLOTS = True
except ImportError:
    HAS_PLOTS = False


def _storage() -> FullWindowStorage:
    """Two windows with hand-made prototypes.

    Window 0: class 0 has one prototype at the origin, class 1 two prototypes at (10, 10) and
    (10, 12). One sample of class 1 lies at the origin, one of class 0 next to the first prototype
    of class 1, and one sample lies exactly between the two prototypes of class 1.
    Window 1: class 0 only.
    """
    storage = FullWindowStorage()
    points = [(0, 0), (1, 0), (0, 1), (10, 10), (10, 12), (10, 11), (9, 10)]
    labels = (0, 0, 1, 1, 1, 1, 0)
    storage.store_window(
        0,
        tuple({"a": float(a), "b": float(b)} for a, b in points),
        labels,
        {0: [{"a": 0.0, "b": 0.0}], 1: [{"a": 10.0, "b": 10.0}, {"a": 10.0, "b": 12.0}]},
        None,
        False,
    )
    storage.store_window(1, ({"a": 0.0, "b": 0.0}, {"a": 2.0, "b": 2.0}), (0, 0), {0: [{"a": 1.0, "b": 1.0}]}, None, True)
    return storage


class TestWindowTables(unittest.TestCase):
    def setUp(self):
        self.storage = _storage()

    def test_summary_of_every_window(self):
        table = summarize_windows(self.storage)

        self.assertEqual(tuple(table.columns), WINDOW_SUMMARY_COLUMNS)
        self.assertEqual(table["window"].tolist(), [0, 1])
        self.assertEqual(table["n_samples"].tolist(), [7, 2])
        self.assertEqual(table["n_prototypes"].tolist(), [3, 1])
        self.assertEqual(table["n_classes"].tolist(), [2, 1])
        self.assertEqual(table["n_classes_with_prototypes"].tolist(), [2, 1])
        np.testing.assert_allclose(table["compression"], [3 / 7, 1 / 2])
        entropy = -(3 / 7 * math.log2(3 / 7) + 4 / 7 * math.log2(4 / 7))
        np.testing.assert_allclose(table["class_entropy"], [entropy, 0.0], atol=1e-12)
        self.assertAlmostEqual(table.loc[0, "class_imbalance"], 4 / 3)
        self.assertTrue(np.isnan(table.loc[1, "class_imbalance"]))

    def test_chosen_windows_keep_their_order(self):
        self.assertEqual(summarize_windows(self.storage, [1, 0])["window"].tolist(), [1, 0])
        self.assertEqual(summarize_windows(self.storage, [1])["n_samples"].tolist(), [2])
        with self.assertRaises(ConfigurationError):
            summarize_windows(self.storage, [5])

    def test_counts_of_samples_and_prototypes_per_class(self):
        samples, prototypes = class_counts(self.storage), prototype_counts(self.storage)

        for table in (samples, prototypes):
            self.assertEqual(table.index.name, "window")
            self.assertEqual(table.index.tolist(), [0, 1])
            self.assertEqual(table.columns.tolist(), [0, 1])
        self.assertEqual(samples.to_numpy().tolist(), [[3, 4], [2, 0]])
        self.assertEqual(prototypes.to_numpy().tolist(), [[1, 2], [1, 0]])
        # A table of one window lists only the classes of that window.
        self.assertEqual(class_counts(self.storage, [1]).columns.tolist(), [0])
        self.assertEqual(prototype_counts(self.storage, [1]).loc[1].tolist(), [1])

    def test_nearest_prototype_class_of_every_sample(self):
        nearest = nearest_prototype_class(self.storage, 0)

        self.assertEqual(nearest.tolist(), [0, 0, 0, 1, 1, 1, 1])
        self.assertEqual(int((nearest == 1).sum()), 4)

    def test_coverage_counts_the_samples_of_every_prototype_by_class(self):
        coverage = prototype_coverage(self.storage, 0)

        self.assertEqual(list(coverage.columns), ["class", "prototype", "sample_class", "n_samples"])
        counts = {(r["class"], r["prototype"], r["sample_class"]): r["n_samples"] for r in coverage.to_dict("records")}
        self.assertEqual(
            counts,
            {
                (0, 1, 0): 2,
                (0, 1, 1): 1,
                # (10, 10), the sample of class 0 beside it, and the sample between the two prototypes.
                (1, 1, 0): 1,
                (1, 1, 1): 2,
                # (10, 12) and, again, the sample at the same distance from both.
                (1, 2, 0): 0,
                (1, 2, 1): 2,
            },
        )

    def test_feature_statistics_of_the_prototypes(self):
        table = prototype_feature_statistics(self.storage, 0)

        self.assertEqual(list(table.columns), ["class", "feature", "mean", "std", "min", "max"])
        self.assertEqual(table[["class", "feature"]].to_numpy().tolist(), [[0, "a"], [0, "b"], [1, "a"], [1, "b"]])
        row = table[(table["class"] == 1) & (table["feature"] == "b")].iloc[0]
        self.assertEqual((row["mean"], row["std"], row["min"], row["max"]), (11.0, 1.0, 10.0, 12.0))

    def test_a_window_without_prototypes(self):
        storage = FullWindowStorage()
        storage.store_window(0, ({"a": 1.0},), (0,), {}, None, False)

        self.assertEqual(nearest_prototype_class(storage, 0).tolist(), [None])
        self.assertTrue(prototype_coverage(storage, 0).empty)
        self.assertTrue(prototype_feature_statistics(storage, 0).empty)
        self.assertEqual(summarize_windows(storage)["n_prototypes"].tolist(), [0])


@unittest.skipUnless(HAS_PLOTS, "matplotlib or seaborn not installed")
class TestWindowPlots(unittest.TestCase):
    def setUp(self):
        self.storage = _storage()

    def tearDown(self):
        plt.close("all")

    def test_class_shares_over_the_windows(self):
        fig = plot_class_shares(self.storage, drift_windows=[1])

        self.assertIsInstance(fig, Figure)
        ax = fig.axes[0]
        self.assertEqual(len(ax.lines), 3)
        np.testing.assert_allclose(ax.lines[0].get_ydata(), [3 / 7 * 100, 100.0])
        np.testing.assert_allclose(ax.lines[1].get_ydata(), [4 / 7 * 100, 0.0])
        self.assertEqual(ax.get_legend_handles_labels()[1], ["Class 0", "Class 1"])
        self.assertEqual(ax.get_ylabel(), "Percentage (%)")

    def test_prototype_counts_over_the_windows(self):
        fig = plot_prototype_counts(self.storage)

        ax = fig.axes[0]
        self.assertEqual(len(ax.lines), 2)
        self.assertEqual(list(ax.lines[1].get_ydata()), [2, 0])
        self.assertEqual(ax.get_ylabel(), "Number of Prototypes")

    def test_class_counts_of_one_window(self):
        both = plot_window_class_counts(self.storage, 0).axes[0]
        one = plot_window_class_counts(self.storage, 1).axes[0]

        self.assertEqual([patch.get_height() for patch in both.patches], [3, 4])
        self.assertEqual([patch.get_height() for patch in one.patches], [2])
        self.assertEqual(one.get_title(), "Class Distribution - Window 1")

    def test_prototypes_of_one_class(self):
        ax = plot_window_prototypes(self.storage, 0, 1).axes[0]

        self.assertEqual(len(ax.lines), 2)
        self.assertEqual(list(ax.lines[1].get_ydata()), [10.0, 12.0])
        self.assertEqual(ax.get_title(), "All Prototypes for Class 1")
        self.assertEqual(ax.texts[0].get_text(), "prototype count=2")
        # A class without prototypes in the window gives an empty panel, not an error.
        empty = plot_window_prototypes(self.storage, 1, 1).axes[0]
        self.assertEqual((len(empty.lines), empty.texts[0].get_text()), (0, "prototype count=0"))

    def test_the_single_panel_plots_draw_on_given_axes(self):
        for draw in (
            lambda ax: plot_class_shares(self.storage, ax=ax),
            lambda ax: plot_prototype_counts(self.storage, ax=ax),
            lambda ax: plot_window_class_counts(self.storage, 0, ax=ax),
            lambda ax: plot_window_prototypes(self.storage, 0, 0, ax=ax),
        ):
            fig, ax = plt.subplots()
            self.assertIs(draw(ax), fig)
            self.assertEqual(len(fig.axes), 1)

    def test_comparison_of_windows_with_different_classes(self):
        # Window 1 has no prototypes of class 1.
        fig = plot_prototype_comparison(self.storage, [0, 1])

        self.assertEqual(len(fig.axes), 4)
        self.assertEqual([len(ax.lines) for ax in fig.axes], [1, 1, 2, 0])
        self.assertEqual(fig.axes[2].get_ylabel(), "Class 1")
        # One window and one class still give a grid.
        self.assertEqual(len(plot_prototype_comparison(self.storage, [1]).axes), 1)

    def test_the_text_report_agrees_with_the_coverage_table(self):
        report = describe_window(self.storage, 0)

        self.assertIn("4 samples have their closest prototype from class 1", report)
        self.assertIn("Prototype 1: Closest to 3 samples (Class 0: 1, Class 1: 2)", report)
        self.assertIn("Prototype 2: Closest to 2 samples (Class 1: 2)", report)


if __name__ == "__main__":
    unittest.main()
