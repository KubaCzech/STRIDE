# STRIDE Architectural Overview

## 1. System Components

The STRIDE framework is architected into three distinct layers:
1. **Core Algorithmic Library (`src/stride/`)**: A clean, modular, PyPA-standard Python package (`stride-xai`) installable via pip/flit. It contains zero GUI/Streamlit code, uses typed exceptions, and returns pure data structures (`DataFrame`, `ndarray`, `dict`) or standard visualization handles (`Figure`, `Axes`).
2. **Dashboard Configuration Layer (`src/stride/dashboard/config/`)**: Decoupled UI schemas, widget state dictionaries, and interactive metadata that configure Streamlit controls without polluting the core API.
3. **Interactive Streamlit Application (`src/stride/dashboard/`, imported as `stride.dashboard`)**: The multi-tab web application (`app.py`, `components/`) consuming the public API of `stride.*` and `stride.dashboard.config.*`. It ships in the same wheel, needs the `dashboard` extra, and starts with the command `stride-dashboard`. Nothing outside this subpackage imports Streamlit or `stride.dashboard`; `tests/test_dashboard_package.py` enforces both directions. A tab only reads the settings, calls the library and renders: tables and figures come from `stride` (for example `summarize_cluster_changes`, `summarize_windows`, `plot_drift_detection`), and the same test file fails when a dashboard module draws a figure itself.

```
┌────────────────────────────────────────────────────────┐
│                   Streamlit Dashboard                  │
│                 (src/stride/dashboard/)                │
│  app.py ──► components/ (sidebar, data_gen, tabs...)   │
└──────────────┬───────────────────────────┬─────────────┘
               │ imports                   │ imports
┌──────────────▼─────────────┐ ┌───────────▼─────────────┐
│ Dashboard UI Config        │ │ STRIDE Core Package     │
│ (stride/dashboard/config/) │ │ (src/stride/)           │
│ ├─ model_schemas.py        │ │ ├─ common/              │
│ ├─ dataset_schemas.py      │ │ ├─ datasets/            │
│ └─ __init__.py             │ │ ├─ drift/               │
│                            │ │ ├─ models/              │
│                            │ │ ├─ plotting/            │
│                            │ │ ├─ stats/               │
│                            │ │ ├─ clustering/          │
│                            │ │ ├─ boundary/            │
│                            │ │ ├─ importance/          │
│                            │ │ └─ recurrence/          │
│                            │ │ └─ exceptions.py        │
└────────────────────────────┘ └─────────────────────────┘
```

## 2. Core Library Modules (`src/stride/`)

### 2.1 Synthetic Datasets (`stride.datasets`)
- **SEA Drift**: Simulates abrupt concept drift where the threshold boundary on $f_1 + f_2$ shifts.
- **Hyperplane Drift**: Simulates continuous gradual drift via rotating decision hyperplanes in $d$-dimensional space.
- **RBF Drift**: Non-linear drift shifting Gaussian cluster centroids.
- **Linear Weight Inversion (LWI)**: Shifts feature attribution signs to benchmark explainer sensitivity.
- **Semi-Synthetic Drift (Shaker Protocol)**: Slices and blends empirical datasets/cohorts (e.g. UCI Wine Quality Red -> White) via `FeatureMatcher` (exact, manual, statistical Wasserstein bipartite matching, PCA subspace projection) and `DriftBlender` (abrupt, gradual sigmoidal Bernoulli, incremental nearest-neighbor interpolation, recurring harmonic modulation) with ground-truth change-point annotations and drifting feature diagnostics.
- **Registry**: Stream registry providing standardized instantiation, metadata, and semi-synthetic recipe persistence.
- **Contract**: every dataset is a `BaseDataset`: parameters in the constructor, `generate(**overrides)` returns `(DataFrame, Series)`, an unknown parameter raises `ConfigurationError`. UI schemas and UI defaults of datasets belong to `src/stride/dashboard/config/dataset_schemas.py`, never to the dataset classes.

### 2.2 Drift Detection (`stride.drift`)
- Statistical tests and sequential error-rate monitors that track classification error over rolling windows and trigger warning/drift flags:
  - `ErrorRateDriftDescriptor`: Encapsulates sequential detectors, onset estimation algorithms (CUSUM, threshold, gradient), recovery peak detection, dynamic lookback bounding, and directional degradation filtering.
  - `DualADWIN`: Adaptive sliding window detector maintaining dual warning ($\delta_{\text{warn}}$) and drift ($\delta_{\text{drift}}$) instances with $O(\log W)$ memory and adaptive Hoeffding bounds.
  - River detector wrappers (DDM, EDDM, ADWIN).

### 2.3 Analysis Methods (one subpackage per method, directly under `stride`)
- **Decision Boundary (`stride.boundary`)**: Estimates and projects multidimensional decision boundaries (via grid sampling or SSNP) to visually depict how the separator evolves between reference and drift windows. SSNP and TensorFlow dependencies are lazily loaded.
- **Feature Importance (`stride.importance`)**: Quantifies per-feature attribution deltas before and after drift using permutation importance, SHAP values, and LIME. Supports selective discriminator abstention (`confidence_threshold` margin and `conformal` p-value hypothesis testing) to isolate localized drift loci ($S_{\text{drift}}$), preventing noise fitting and elevating selective accuracy.
- **Clustering Dynamics (`stride.clustering`)**: Analyzes feature-space topology, centroid movements, and cluster dispersion shifts across stream windows.
- **Recurring Concept Analysis (`stride.recurrence`)**: Extracts window prototypes (ProTree), computes pairwise concept distance matrices, and performs clustering to recognize reappearing concepts.
- **Descriptive Statistics (`stride.stats`)**: Computes univariate and multivariate distribution divergence metrics across windows.

### 2.4 Classifiers under Drift (`stride.models`)
- Lightweight Scikit-learn wrappers (`MLPModel`, `RandomForestModel`) with unified signatures, standard scikit-learn estimator compatibility, and model serialization support.

## 3. Packaging & Dependencies (`pyproject.toml`)

The package is packaged as `stride-xai` with minimal core dependencies (`numpy<2.0`, `pandas`, `scipy`, `scikit-learn`) and optional dependency extras:
- `vis`: Matplotlib, Seaborn, Plotly
- `drift`: River
- `clustering`: Pyclustering, HDBSCAN, UMAP-learn
- `xai`: SHAP, LIME
- `deeplearning`: TensorFlow >= 2.15.0 (for SSNP boundary reduction)
- `dashboard`: Streamlit, Icecream
- `dev`: Ruff, Pytest
- `all`: All combined extras
