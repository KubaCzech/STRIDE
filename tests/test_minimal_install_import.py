"""Tests for verifying base minimal installation and optional dependency decoupling."""

import subprocess
import sys
import unittest
from unittest.mock import patch
import numpy as np
import pandas as pd

from stride.common import DataDimensionsReducer, ReducerType
from stride.datasets.sea_drift import SeaDriftDataset
from stride.drift import ErrorRateDriftDescriptor
from stride.exceptions import OptionalDependencyError
from stride.models import MLPModel, RandomForestModel
from stride.plotting.stream import plot_feature_space, plot_data_stream
from stride.boundary.analysis import DecisionBoundaryExplainer
from stride.boundary.ssnp import SSNP
from stride.clustering.xmeans import run_xmeans
from stride.importance.analysis import FeatureImportanceExplainer
from stride.importance.methods import calculate_feature_importance
from stride.recurrence.methods import cluster_windows
from stride.stats import (
    DescriptiveStatisticsDetector,
    StatisticalTestType,
    StatisticalTestsDetector,
    StatisticsType,
)


# Mapping of optional third-party modules to mock as absent
MOCKED_ABSENT_OPTIONAL_MODULES = {
    "shap": None,
    "lime": None,
    "lime.lime_tabular": None,
    "umap": None,
    "pyclustering": None,
    "pyclustering.cluster.xmeans": None,
    "hdbscan": None,
    "tensorflow": None,
    "plotly": None,
}


class TestMinimalInstallImport(unittest.TestCase):
    """Verify that importing and using core functionality succeeds in minimal base environment."""

    def test_top_level_stride_import_without_optional_dependencies(self):
        """Verify that 'import stride' succeeds when all optional libraries are uninstalled."""
        with patch.dict("sys.modules", MOCKED_ABSENT_OPTIONAL_MODULES):
            import stride

            self.assertIsNotNone(stride.__version__)
            self.assertTrue(hasattr(stride, "ErrorRateDriftDescriptor"))
            self.assertTrue(hasattr(stride, "RandomForestModel"))
            self.assertTrue(hasattr(stride, "MLPModel"))
            self.assertTrue(hasattr(stride, "DescriptiveStatisticsDetector"))
            self.assertTrue(hasattr(stride, "StatisticalTestsDetector"))
            self.assertTrue(hasattr(stride, "DecisionBoundaryExplainer"))
            self.assertTrue(hasattr(stride, "FeatureImportanceExplainer"))

    def test_core_algorithms_execute_without_optional_dependencies(self):
        """Verify that core models, datasets, statistics, and descriptors execute cleanly."""
        np.random.seed(42)
        X = np.random.rand(60, 4)
        y = np.random.randint(0, 2, 60)

        # 1. Core models
        rf = RandomForestModel(n_estimators=5, random_state=42)
        rf.fit(X, y)
        self.assertGreaterEqual(rf.score(X, y), 0.0)

        mlp = MLPModel(max_iter=20, random_state=42)
        mlp.fit(X, y)
        self.assertGreaterEqual(mlp.score(X, y), 0.0)

        # 2. Core dataset generation (powered by promoted river engine)
        sea = SeaDriftDataset()
        X_df, y_s = sea.generate(n_samples_before=50, n_samples_after=50, drift_width=20)
        self.assertEqual(len(X_df), 100)
        self.assertEqual(len(y_s), 100)

        # 3. Core drift descriptor
        descriptor = ErrorRateDriftDescriptor()
        self.assertIsNotNone(descriptor)

        # 4. Core statistical tests
        df_before = pd.DataFrame(X[:30], columns=[f"f{i}" for i in range(4)])
        df_after = pd.DataFrame(X[30:], columns=[f"f{i}" for i in range(4)])
        y_before = y[:30]
        y_after = y[30:]

        stats_result = DescriptiveStatisticsDetector(StatisticsType.Mean).detect(df_before, y_before, df_after, y_after)
        self.assertIsInstance(stats_result.drift, bool)

        test_result = StatisticalTestsDetector(StatisticalTestType.Wasserstein).detect(df_before, y_before, df_after, y_after)
        self.assertIsInstance(test_result.drift, bool)

        # 5. Core dimensionality reduction (PCA)
        pca_reducer = DataDimensionsReducer(ReducerType.PCA, n_components=2)
        X_reduced = pca_reducer.fit_transform(X)
        self.assertEqual(X_reduced.shape, (60, 2))

        # 6. Core feature importance (Permutation / PFI)
        pfi_res = calculate_feature_importance(rf, X, y, method="permutation", n_repeats=2, random_state=42)
        self.assertEqual(pfi_res.method, "PFI")
        self.assertEqual(len(pfi_res.mean), 4)

        # 7. Core 2D decision boundary explainer (no projection, no TF required)
        boundary = DecisionBoundaryExplainer(grid_size=50).explain(X[:30, :2], y[:30], X[30:, :2], y[30:])
        self.assertIn("map_before", boundary.details)
        self.assertIn("map_after", boundary.details)
        self.assertFalse(boundary.details["projected"])

        # 8. Core stream visualization (powered by matplotlib/seaborn in core dependencies)
        fig_feat = plot_feature_space(
            feature_names=["f0", "f1"],
            X_before=X[:30, :2],
            X_after=X[30:, :2],
            y_before=y[:30],
            y_after=y[30:],
            class_colors={0: "red", 1: "blue"},
        )
        self.assertIsNotNone(fig_feat)

        fig_stream = plot_data_stream(
            X=X,
            y=y,
            window_before_start=0,
            window_after_start=30,
            window_length=30,
            feature_names=["f0", "f1", "f2", "f3"],
        )
        self.assertIsNotNone(fig_stream)


# Imports every module of `stride` in a fresh interpreter in which the optional packages cannot be imported.
# The modules of the dashboard need Streamlit by design and are left out; the package itself and its start
# command are not, because the command has to report the missing extra.
_IMPORT_ALL_WITHOUT_OPTIONAL = """
import importlib, pkgutil, sys

for name in {blocked!r}:
    sys.modules[name] = None

import stride

failed = []
for module in pkgutil.walk_packages(stride.__path__, "stride."):
    if module.name.startswith("stride.dashboard.") and module.name != "stride.dashboard.cli":
        continue
    try:
        importlib.import_module(module.name)
    except Exception as error:
        failed.append(f"{{module.name}}: {{type(error).__name__}}: {{error}}")
print("\\n".join(failed))
"""


class TestFreshImportWithoutOptionalDependencies(unittest.TestCase):
    """A module that is already imported hides a missing guard, so these checks start a new interpreter."""

    BLOCKED = sorted({*MOCKED_ABSENT_OPTIONAL_MODULES, "plotly.graph_objects", "streamlit", "click", "keras"})

    def test_every_module_imports_without_optional_dependencies(self):
        result = subprocess.run(
            [sys.executable, "-c", _IMPORT_ALL_WITHOUT_OPTIONAL.format(blocked=self.BLOCKED)],
            capture_output=True,
            text=True,
            timeout=300,
        )

        self.assertEqual(result.returncode, 0, result.stderr[-2000:])
        self.assertEqual(result.stdout.strip(), "")

    def test_plotly_figures_raise_optional_dependency_error(self):
        from stride.drift import plot_drift_detection
        from stride.recurrence import visualization

        with patch.dict("sys.modules", {"plotly": None, "plotly.graph_objects": None}):
            with self.assertRaises(OptionalDependencyError) as ctx:
                plot_drift_detection([], [0.0] * 10, rate_calculation_sample_size=5)
            self.assertEqual(ctx.exception.package_name, "plotly")
            self.assertEqual(ctx.exception.extra_name, "vis")

        with patch.object(visualization, "go", None):
            with self.assertRaises(OptionalDependencyError) as ctx:
                visualization.plot_cluster_timeline([0, 0, 1])
            self.assertEqual(ctx.exception.package_name, "plotly")


class TestOptionalDependencyGuardrails(unittest.TestCase):
    """Verify that attempting to invoke optional features raises actionable OptionalDependencyError."""

    def setUp(self):
        np.random.seed(42)
        self.X = np.random.rand(40, 4)
        self.y = np.random.randint(0, 2, 40)
        self.rf = RandomForestModel(n_estimators=5, random_state=42)
        self.rf.fit(self.X, self.y)

    def test_shap_missing_raises_optional_dependency_error(self):
        with patch.dict("sys.modules", {"shap": None}):
            with self.assertRaises(OptionalDependencyError) as ctx:
                calculate_feature_importance(self.rf, self.X, self.y, method="shap")
            self.assertEqual(ctx.exception.package_name, "shap")
            self.assertEqual(ctx.exception.extra_name, "xai")
            self.assertIn("pip install stride-xai[xai]", str(ctx.exception))

    def test_lime_missing_raises_optional_dependency_error(self):
        with patch.dict("sys.modules", {"lime": None, "lime.lime_tabular": None}):
            with self.assertRaises(OptionalDependencyError) as ctx:
                calculate_feature_importance(self.rf, self.X, self.y, method="lime")
            self.assertEqual(ctx.exception.package_name, "lime")
            self.assertEqual(ctx.exception.extra_name, "xai")
            self.assertIn("pip install stride-xai[xai]", str(ctx.exception))

    def test_feature_importance_analyzer_shap_raises_optional_dependency_error(self):
        with patch.dict("sys.modules", {"shap": None}):
            explainer = FeatureImportanceExplainer(method="shap")
            with self.assertRaises(OptionalDependencyError) as ctx:
                explainer.explain(self.X[:20], self.y[:20], self.X[20:], self.y[20:])
            self.assertEqual(ctx.exception.package_name, "shap")
            self.assertIn("pip install stride-xai[xai]", str(ctx.exception))

    def test_umap_missing_raises_optional_dependency_error(self):
        with patch.dict("sys.modules", {"umap": None}):
            with self.assertRaises(OptionalDependencyError) as ctx:
                DataDimensionsReducer(ReducerType.UMAP, n_components=2)
            self.assertEqual(ctx.exception.package_name, "umap-learn")
            self.assertEqual(ctx.exception.extra_name, "clustering")
            self.assertIn("pip install stride-xai[clustering]", str(ctx.exception))

    def test_xmeans_missing_raises_optional_dependency_error(self):
        with patch.dict("sys.modules", {"pyclustering": None, "pyclustering.cluster.xmeans": None}):
            with self.assertRaises(OptionalDependencyError) as ctx:
                run_xmeans(self.X, k_init=2, k_max=4)
            self.assertEqual(ctx.exception.package_name, "pyclustering")
            self.assertEqual(ctx.exception.extra_name, "clustering")
            self.assertIn("pip install stride-xai[clustering]", str(ctx.exception))

    def test_hdbscan_missing_raises_optional_dependency_error(self):
        with patch.dict("sys.modules", {"hdbscan": None}):
            matrix = pd.DataFrame(np.zeros((5, 5)))
            with self.assertRaises(OptionalDependencyError) as ctx:
                cluster_windows(matrix)
            self.assertEqual(ctx.exception.package_name, "hdbscan")
            self.assertEqual(ctx.exception.extra_name, "clustering")
            self.assertIn("pip install stride-xai[clustering]", str(ctx.exception))

    def test_tensorflow_ssnp_missing_raises_optional_dependency_error(self):
        with patch.dict("sys.modules", {"tensorflow": None}):
            # 1. Direct SSNP class instantiation
            with patch("stride.boundary.ssnp._HAS_TF", False):
                with self.assertRaises(OptionalDependencyError) as ctx:
                    SSNP()
                self.assertEqual(ctx.exception.package_name, "tensorflow")
                self.assertEqual(ctx.exception.extra_name, "deeplearning")
                self.assertIn("pip install stride-xai[deeplearning]", str(ctx.exception))

            # 2. DecisionBoundaryExplainer on data with more than two features
            with self.assertRaises(OptionalDependencyError) as ctx:
                DecisionBoundaryExplainer().explain(self.X[:20], self.y[:20], self.X[20:], self.y[20:])
            self.assertEqual(ctx.exception.package_name, "tensorflow")
            self.assertEqual(ctx.exception.extra_name, "deeplearning")
            self.assertIn("pip install stride-xai[deeplearning]", str(ctx.exception))

    def test_matplotlib_stream_plotting_missing_raises_optional_dependency_error(self):
        with patch("stride.plotting.stream._HAS_MATPLOTLIB", False):
            with self.assertRaises(OptionalDependencyError) as ctx:
                plot_feature_space(
                    feature_names=["f1", "f2"],
                    X_before=self.X[:20, :2],
                    X_after=self.X[20:, :2],
                    y_before=self.y[:20],
                    y_after=self.y[20:],
                    class_colors={0: "red", 1: "blue"},
                )
            self.assertEqual(ctx.exception.package_name, "matplotlib")
            self.assertEqual(ctx.exception.extra_name, "vis")
            self.assertIn("pip install stride-xai[vis]", str(ctx.exception))

            with self.assertRaises(OptionalDependencyError) as ctx:
                plot_data_stream(
                    X=self.X,
                    y=self.y,
                    window_before_start=0,
                    window_after_start=20,
                    window_length=20,
                    feature_names=["f1", "f2", "f3", "f4"],
                )
            self.assertEqual(ctx.exception.package_name, "matplotlib")
            self.assertEqual(ctx.exception.extra_name, "vis")
            self.assertIn("pip install stride-xai[vis]", str(ctx.exception))


if __name__ == "__main__":
    unittest.main()
