import pickle
import unittest

import matplotlib
import numpy as np
from matplotlib.figure import Figure

from stride.plotting import format_class_label, plot_class_share_over_time, plot_drift_schedule, plot_feature_over_time
from stride.plotting.stream import plot_data_stream


class TestStreamPlotting(unittest.TestCase):
    def setUp(self):
        np.random.seed(42)
        self.n_samples = 200
        self.n_features = 4
        self.feature_names = [f"f{i}" for i in range(self.n_features)]
        self.X = np.random.randn(self.n_samples, self.n_features)

    def test_plot_data_stream_binary(self):
        """Test plot_data_stream with binary targets (<= 2 classes)."""
        y = np.random.choice([0, 1], size=self.n_samples)
        figs = plot_data_stream(
            self.X,
            y,
            window_before_start=0,
            window_after_start=100,
            window_length=50,
            feature_names=self.feature_names,
        )
        self.assertEqual(len(figs), 3)
        for fig in figs:
            self.assertIsInstance(fig, Figure)
            matplotlib.pyplot.close(fig)

    def test_figures_can_be_pickled(self):
        """The dashboard caches the figures, and Streamlit pickles what it caches."""
        y = np.random.choice([0, 1], size=self.n_samples)
        for viz_type in ("violin", "box", "kde"):
            figs = plot_data_stream(self.X, y, 0, 100, 50, self.feature_names, viz_type=viz_type)
            for index, fig in enumerate(figs):
                with self.subTest(viz_type=viz_type, figure=index):
                    self.assertIsInstance(pickle.loads(pickle.dumps(fig)), Figure)
                matplotlib.pyplot.close(fig)

    def test_class_distribution_labels_the_bars_with_the_classes(self):
        y = np.random.choice([0, 1], size=self.n_samples)
        class_distribution = plot_data_stream(self.X, y, 0, 100, 50, self.feature_names)[1]

        for ax in class_distribution.axes:
            self.assertEqual([tick.get_text() for tick in ax.get_xticklabels()], ["Class 0", "Class 1"])
            self.assertEqual(len(ax.patches), 2)
        matplotlib.pyplot.close("all")

    def test_plot_data_stream_multiclass(self):
        """Test plot_data_stream with multiclass targets (> 2 classes, e.g. RBF multi-window)."""
        y = np.random.choice([0, 1, 2], size=self.n_samples)
        figs = plot_data_stream(
            self.X,
            y,
            window_before_start=0,
            window_after_start=100,
            window_length=50,
            feature_names=self.feature_names,
        )
        self.assertEqual(len(figs), 3)
        for fig in figs:
            self.assertIsInstance(fig, Figure)
            matplotlib.pyplot.close(fig)


class TestStreamOverTime(unittest.TestCase):
    def setUp(self):
        # Two segments of 100 samples; class "b" is absent from the second one and the feature jumps by 5.
        self.y = np.array(["a", "b"] * 50 + ["a"] * 100)
        self.values = np.concatenate([np.zeros(100), np.full(100, 5.0)])

    def tearDown(self):
        matplotlib.pyplot.close("all")

    def test_class_share_stacks_one_area_per_class_and_marks_change_points(self):
        fig, ax = matplotlib.pyplot.subplots()

        returned = plot_class_share_over_time(self.y, change_points=[100], n_bins=10, segment_labels=["S0", "S1"], ax=ax)

        self.assertIs(returned, fig)
        self.assertEqual(len(ax.collections), 2)
        self.assertEqual([line.get_xdata()[0] for line in ax.lines], [100])
        self.assertEqual([t.get_text() for t in ax.texts], ["S0", "S1"])
        # Class "a" holds half of the first bins and all of the last ones.
        top_of_a = ax.collections[0].get_paths()[0].vertices[:, 1].max()
        self.assertEqual(top_of_a, 1.0)

    def test_class_share_rejects_wrong_number_of_segment_labels(self):
        with self.assertRaises(ValueError):
            plot_class_share_over_time(self.y, change_points=[100], segment_labels=["S0"])

    def test_feature_over_time_draws_one_panel_per_class_with_segment_means(self):
        fig = plot_feature_over_time(self.values, self.y, change_points=[100], n_bins=10, min_count=1)

        self.assertEqual([ax.get_ylabel() for ax in fig.axes], ["a", "b"])
        segment_means = [seg[0][1] for coll in fig.axes[0].collections for seg in coll.get_segments()]
        self.assertEqual(segment_means, [0.0, 5.0])
        # Class "b" exists only in the first segment.
        self.assertEqual(len([seg for coll in fig.axes[1].collections for seg in coll.get_segments()]), 1)

    def test_feature_over_time_rejects_inputs_of_different_length(self):
        with self.assertRaises(ValueError):
            plot_feature_over_time(self.values[:-1], self.y)


class TestDriftSchedule(unittest.TestCase):
    def tearDown(self):
        matplotlib.pyplot.close("all")

    def test_the_curve_the_change_points_and_the_transitions_are_drawn(self):
        probabilities = np.linspace(0, 1, 101)

        fig = plot_drift_schedule(probabilities, change_points=[50], transitions=[(40, 60), (70, 70)], title="Gradual")

        self.assertIsInstance(fig, Figure)
        ax = fig.axes[0]
        np.testing.assert_array_equal(ax.lines[0].get_ydata(), probabilities)
        self.assertEqual(list(ax.lines[1].get_xdata()), [50, 50])
        # The transition without a width is left out.
        self.assertEqual(len(ax.patches), 1)
        self.assertEqual(ax.get_ylim(), (-0.05, 1.05))
        self.assertEqual(ax.get_title(), "Gradual")

    def test_it_draws_on_given_axes(self):
        fig, ax = matplotlib.pyplot.subplots()

        self.assertIs(plot_drift_schedule([0.0, 0.5, 1.0], ax=ax), fig)
        self.assertEqual(len(ax.lines), 1)


class TestClassLabels(unittest.TestCase):
    def test_whole_numbers_lose_their_decimals(self):
        for label, text in ((1, "1"), (1.0, "1"), (np.int64(2), "2"), (np.float64(3.0), "3"), (-1.0, "-1")):
            with self.subTest(label=label):
                self.assertEqual(format_class_label(label), text)

    def test_everything_else_is_kept(self):
        for label, text in ((0.5, "0.5"), ("cat", "cat"), (True, "True"), (np.bool_(False), "False"), (None, "None")):
            with self.subTest(label=label):
                self.assertEqual(format_class_label(label), text)

    def test_a_missing_label_does_not_fail(self):
        self.assertEqual(format_class_label(float("nan")), "nan")


if __name__ == "__main__":
    unittest.main()
