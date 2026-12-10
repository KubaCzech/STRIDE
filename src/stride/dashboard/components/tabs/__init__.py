"""The tabs of the dashboard, one function per tab."""

from .clustering_analysis import render_clustering_analysis_tab  # noqa: F401
from .data_visualization import render_data_visualization_tab  # noqa: F401
from .dataset_overview import render_dataset_overview_tab  # noqa: F401
from .decision_boundary import render_decision_boundary_tab  # noqa: F401
from .drift_detection import render_drift_detection_tab  # noqa: F401
from .feature_importance_analysis import render_feature_importance_analysis_tab  # noqa: F401
from .prototype_analysis import render_prototype_analysis_tab  # noqa: F401
from .statistical_tests import render_statistical_tests_tab  # noqa: F401
