# Public API inventory

Result of stage 0 of [ROADMAP.md](ROADMAP.md). Working document: it is the input of stages 1, 3 and 4 and is deleted when stage 3 is finished.

Baseline: version 0.4.0, commit `77400da` (2026-12-08).

**Method.** Static analysis of `src/stride`: every top-level class and function (252 definitions), the names imported by each package `__init__`, and a search for each name in the library, the dashboard, the tests, the tracked notebooks and the documentation. References are matched by name, so short generic names can be over-counted; the lists of unreferenced code below should be confirmed with a test run before anything is deleted.

## Summary per subpackage

"Public" means a top-level name without a leading underscore. "Exported" means imported by a package `__init__`. The usage columns give the number of public names referenced at least once.

| Subpackage | Public | Exported | Dashboard | Tests | Notebooks | Docs | No docstring | Not referenced outside own module |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `stride.datasets` | 61 | 23 | 5 | 18 | 9 | 12 | 48 | 29 |
| `stride.drift` | 6 | 6 | 3 | 3 | 4 | 3 | 2 | 0 |
| `stride.exceptions` | 5 | 4 | 0 | 1 | 0 | 5 | 0 | 0 |
| `stride.models` | 3 | 3 | 0 | 2 | 1 | 3 | 0 | 0 |
| `stride.plotting` | 6 | 6 | 1 | 4 | 3 | 6 | 0 | 0 |
| `stride.xai.boundary` | 7 | 5 | 4 | 3 | 4 | 4 | 2 | 1 |
| `stride.xai.clustering` | 26 | 18 | 5 | 21 | 8 | 16 | 0 | 3 |
| `stride.xai.importance` | 6 | 6 | 5 | 3 | 5 | 4 | 0 | 0 |
| `stride.xai.recurrence` | 70 | 9 | 8 | 2 | 19 | 5 | 49 | 25 |
| `stride.xai.stats` | 14 | 13 | 4 | 13 | 14 | 13 | 1 | 0 |

`stride.common` (`DataScaler`, `ScalingType`, `DataDimensionsReducer`, `ReducerType`) is defined in its `__init__.py` (163 lines) and is not covered by the scan.

Two subpackages hold most of the problem: `datasets` and `xai.recurrence` contain 131 of the 204 public names, 97 of the 102 names without a docstring and 54 of the 58 names that nothing else references.

## Contracts of the main classes

In 0.4.0 all five analysers took the two windows the same way, as the first constructor arguments (`X_before, y_before, X_after, y_after`), and everything after that differed. The first three rows are already on the contracts of stage 3.

| Class | Entry method | Returns | Results kept on the object |
| :--- | :--- | :--- | :--- |
| `DescriptiveStatisticsDetector` (moved in stage 3; was `DescriptiveStatisticsDriftDetector` with `detect(stat_type, thr=0.2, features=None)` returning `tuple[bool, dict]`) | `detect(X_before, y_before, X_after, y_after)` | `DetectionResult` | `result_` |
| `StatisticalTestsDetector` (moved in stage 3; was `StatisticalTestsDriftDetector` with `detect(test_type)` returning `bool`) | `detect(X_before, y_before, X_after, y_after)` | `DetectionResult` | `result_` |
| `ClusterDriftDetector` (moved in stage 3; was `ClusterBasedDriftDetector` with `detect()` returning `tuple[bool, dict[int, dict]]` and 44 public attributes) | `detect(X_before, y_before, X_after, y_after)`, `explain(X_before, y_before, X_after, y_after)` | `DetectionResult`, `Explanation` | `result_`, `explanation_` |
| `DecisionBoundaryExplainer` (moved in stage 3; was `DecisionBoundaryDriftAnalyzer` with `analyze(model_class, model_params, grid_size, ...)` returning `dict[str, Any]`) | `explain(X_before, y_before, X_after, y_after)` | `Explanation` | `ExplanationLayerMixin`, `WindowPairAnalyzer` |
| `FeatureImportanceExplainer` (moved in stage 3; was `FeatureImportanceDriftAnalyzer` with `compute_drift_importance(...)` and `compute_predictive_importance_shift(...)` returning `dict[str, Any]`) | `explain(X_before, y_before, X_after, y_after)` | `Explanation` | `ExplanationLayerMixin`, `WindowPairAnalyzer` |

Other contracts:

| Class | Contract |
| :--- | :--- |
| `BinaryErrorDriftDescriptor` | online: `update(x)`, then `describe_drift() -> DriftDescription \| None`; five public `find_drift_*` methods that are implementation steps; the module also holds `run_drift_detection`, `generate_error_stream` and `visualization_and_correction` (670 lines in one file). Moved in stage 3: `ErrorRateDriftDescriptor` on the stream contract, the `find_drift_*` methods as two functions, the module split in four. |
| `DualADWIN` | river-style: `update(x)`, `drift_detected`, `warning_detected` |
| `BaseModel` and subclasses | scikit-learn estimator (`fit`, `predict`, `predict_proba`, `score`) plus `name`, `display_name`, `get_settings_schema` for the dashboard |
| `BaseDataset` and its subclasses (moved in stage 3; was `generate(**kwargs)` with a different parameter list per class, plus `get_params` and `get_settings_schema` for the dashboard) | parameters in the constructor, `generate(**overrides) -> (DataFrame, Series)`, `get_params`, `set_params`, `default_params`, `name`, `display_name` |
| `FullWindowStorage` | `store_window(...)`, `compare_two_windows(...)`, `compute_distance_matrix(...)` |

## What the dashboard imports

18 import statements. Eight of them (in bold) reach below the subpackage level.

| Dashboard module | Imported from | Names |
| :--- | :--- | :--- |
| `app.py`, `sidebar.py` | `stride.datasets`, `stride.models` | `DATASETS`, `reload_datasets`, `DatasetRegistry`, `MODELS` |
| `modals/dataset_settings.py`, `modals/dataset_stitcher.py` | `stride.datasets` | `DatasetRegistry`, `DriftBlender`, `FeatureMatcher`, `SemiSyntheticDriftDataset`, `get_sample_wine_quality_data` |
| `tabs/data_visualization.py` | `stride.xai.stats`, `stride.plotting` | `class_statistics`, `visualize_data_stream` |
| `tabs/statistical_tests.py` | `stride.xai.stats`, `stride.results` | `StatisticalTestsDetector`, `DetectionResult` |
| `tabs/drift_detection.py` | `stride.drift` | `run_drift_detection`, `summarize_drifts` (its own copy of `generate_error_stream` with a progress bar is left for stage 4) |
| `tabs/feature_importance_analysis.py` | `stride.xai.importance` | `FeatureImportanceExplainer`, `FeatureImportanceMethod`, `AbstainStrategy` |
| `tabs/clustering_analysis.py` | `stride.xai.clustering`, `stride.results` | `ClusterDriftDetector`, `DetectionResult`, four plotting functions |
| `tabs/decision_boundary.py` | `stride.xai.boundary` (since stage 3; it reached into `.analysis` and `.visualization`) | `DecisionBoundaryExplainer` |
| `tabs/prototype_analysis.py` | **`stride.xai.recurrence.methods`**, **`.visualization`**, **`.full_window_storage`**, **`.protree.explainers`** | `cluster_windows`, `get_drift_from_clusters`, `median_mask`, `plot_cluster_timeline`, `FullWindowStorage`, `APete` |

Size of the tab modules: `prototype_analysis.py` 884 lines, `clustering_analysis.py` 631, `drift_detection.py` 608, the remaining five 72–258.

## Findings

1. **Three contracts for one job.** The three data-drift detectors differ in the arguments of `detect`, in what it returns and in the names of the result attributes. The two analysers return plain dictionaries and keep nothing. This is the main task of stage 3.
2. **The dashboard depends on private layout.** Eight imports name submodules (the two of the clustering tab were replaced in stage 3), and `prototype_analysis.py` uses `median_mask` and `plot_cluster_timeline`, which no package exports.
3. **`_class_name` exists four times:** in `xai/stats/visualization.py`, in `xai/clustering/visualization.py`, and copied into two dashboard tabs.
4. **Code that nothing references** (no use in the library, dashboard, tests, notebooks or documentation, and none inside its own module):
    - `datasets/protree_data/named_stream.py`: `NamedStreamGeneratorFactory`, `Sine1`, `Sine500`, `Plane100`, `Plane1000`, `Plane5000`, `RandomTree20`, `RandomTree500`, `Rbf1`, `Rbf3000`, `Sea1`, `Mixed1`, `Stagger1`
    - `datasets/protree_data/real_stream.py`: `RealStreamGeneratorFactory`, `Poker`, `Sensor`, `Pakdd`
    - `datasets/protree_data/stream_generators.py`: `StreamGeneratorFactory`
    - `datasets/protree_data/static.py`: `download_all` (exported)
    - `xai/recurrence/protree/detectors.py`: `RaceP`
    - `xai/recurrence/protree/explainers/tree_distance.py`: `G_KM`, `SM_WA`, `SG` (exported)
    - `xai/recurrence/protree/metrics/group.py`: `contribution`, `mean_in_distribution`, `mean_out_distribution`, `mean_entropy_hubness`, `vector_consistent_votes`, `vector_voting_frequency`, `vector_in_distribution`, `vector_out_distribution`
    - `xai/recurrence/protree/pruning.py`: `remove_univalued_columns`
    - `xai/recurrence/protree/utils.py`: `parse_int_float_str`
    - Outside the `protree` copies, stage 1 removed `RandomRBFDriftDataset`, `CSVDataset` and `show_distance_median`. An earlier version of this list named `ImportedCSVDataset` by mistake; `load_datasets` uses it.
5. **Public names used only inside their own module** (should become private): `DriftBlendResult`, `FeatureAlignmentResult`, `RiverDatasetType`, `StationaryDataset`, `INamedStream`, `IRealStream`, `Airline`, `get_disagreement_table`, `transform_labels_with_mapping`, `get_final_labels`, `reduce_dimensions`, `evaluate_threshold`, `KMeans`, `SM_A`, `IModelAdapter`, `SKLearnAdapter`, `RiverAdapter`, `get_euclidean_predictions`, `get_euclidean_prototype_assignment`, `vector_entropy_hubness`, `pprint_dict`. Result classes among them (`DriftBlendResult`, `FeatureAlignmentResult`) are returned to the user and should be exported instead.
6. **No `__all__`** in `stride.xai.stats` (added in stage 3; `stride.xai.clustering`, `stride.xai.boundary` and `stride.xai.importance` now list their plotting functions too), `stride.xai.recurrence.protree`, `stride.xai.recurrence.protree.explainers` and `stride.datasets.protree_data`. In the packages that have one, the plotting functions are imported but left out of it.
7. **Imports from the layout before 0.4.0.** Four tracked notebooks import from `src.*` and no longer run: `DDM.ipynb`, `common.ipynb`, `data_drift_with_desc_stats.ipynb`, `prototype_drift_analysis.ipynb`. `tests/test_adwin.py` imports from the legacy `DDM` package. Resolved in stage 1: the notebooks and the test import from `stride`.
8. **Unused compatibility aliases.** `stride/__init__.py` defines `DDM`, `clustering`, `decision_boundary`, `feature_importance`, `recurrence` and `descriptive_statistics`; nothing in the dashboard, the tests or the documentation uses them. Resolved in stage 1: the aliases are removed.
9. **The dashboard is not installable.** The wheel contains only `stride`; `dashboard/` sits in the repository root and starts with `streamlit run dashboard/app.py` from a clone. `DatasetRegistry` stores uploads in `data/imported_datasets` relative to the working directory.
10. **Third-party code.** `xai/boundary/ssnp.py` is adapted from `mespadoto/ssnp` (MIT). `xai/recurrence/protree/` and `datasets/protree_data/` are a copy of the package `protree` 0.1.2 (`jkarolczak/protree`): 17 of 22 files are identical after normalising the import paths, and the copy carries no attribution. The copy holds 85 of the 204 public names, 33 of the 36 unreferenced names of finding 4 and 72 of the 102 names without a docstring. See decision 3 of the roadmap. Stage 1 added `THIRD_PARTY_NOTICES.md`.
11. **Documentation gaps.** 48 of 61 public names in `datasets` and 49 of 70 in `xai.recurrence` have no docstring; the other subpackages are nearly complete.
12. **Behaviour recorded by the characterisation tests (stage 2).** The tests pin what the code does today, so these points are visible when stage 3 changes them. None of them is fixed yet.
    - *Model layer, `stride.drift`.*
        - `visualization_and_correction` calls `fig.show()` instead of returning the figure, returns a list of dictionaries although its input is a list of `DriftDescription`, and changes the descriptions it was given. Resolved in stage 3: `summarize_drifts` returns a data frame and changes nothing, `plot_drift_detection` returns the figure.
        - `run_drift_detection` raises a plain `Exception` for an unknown detector, lookback or lookforward method. Fixed in stage 3: `ConfigurationError`.
        - `summarize_drifts` (as `visualization_and_correction` before) places a drift on the curve of the error rate at its position in the stream plus `rate_calculation_sample_size`: the start index and the end index it reports are later than the positions of the description by the sample size. The dashboard draws the ground-truth change points at their positions in the stream, without that shift, so the "Ground Truth Latency" of the drift detection tab contains the sample size. Open: decide whether the shift is intended (owner).
        - Lookback and lookforward methods answer differently for the same detection: on a step from no errors to only errors at sample 300 (detection at 400) the onset is 301 with `cusum`, 280 with `gradient` and 250 with `threshold`; without a change they return the start of the lookback window, not "no onset".
        - On a degrading stream (error rate 5 % to 50 %) `FHDDM` with confidence 1e-6 reports nothing, and `EDDM` reports several drifts and raises a false alarm on a stable stream.
    - *Explanation layer, `stride.xai.recurrence`.*
        - `compute_distance_matrix` writes 0 on the diagonal and mirrors the upper triangle also for `mutual_information`, `rand_index`, `completeness` and `fowlkes_mallows`, which are similarities (the highest value means identical windows) and are not all symmetric. Open: `RecurringConceptAnalyzer` accepts only the three distances; the storage still builds the matrix this way for the similarities.
        - `threshold_test` loops over `range(i - 1)` and never compares neighbouring windows.
        - An unknown measure gives 0.0 instead of an error. Fixed in stage 3: `ConfigurationError`.
        - `plot_window_detail` prints and returns nothing; the other plots return a figure. Resolved in stage 3: `describe_window` returns the text.
        - `notebooks/data_drift.ipynb` still uses the cluster detector of 0.4.0 (`ClusterBasedDriftDetector` and its attributes) and stops at its import. It was missed when the detector was moved; its 65 cells need a migration of their own. The other notebooks that use the changed plots run.
        - `create_prototypes_for_stream` stores `explainer=None` and `drift=False` for every window. Still so: `RecurringConceptAnalyzer` therefore offers neither `distance="tree"` nor the four similarity measures.
    - *Explanation layer, `stride.xai.importance`.*
        - SHAP draws its sample with the global NumPy generator and ignores `random_state`; LIME reseeds the global generator. Fixed in stage 3.
        - The plot of the predictive importance shift says "NN" in its titles and legend for every model. Fixed in stage 3.
        - The result dictionaries of the two analyses share no key names (`importance_mean` against `fi_before["importances_mean"]`). Resolved in stage 3: both analyses return tables and `ImportanceScores`.
    - *Explanation layer, `stride.xai.boundary`.*
        - Each window gets its own grid around its samples, so the two panels of the boundary plot cover different areas of the projection.
        - `SSNP.fit` returns the Keras training history, not the estimator; `SSNP.save_model` needs a path ending in `.keras` although its argument is called `saved_model_folder`; an unfitted model raises a plain `Exception`.
    - *Models and shared code.*
        - `MLPModel` falls back to `(10, 10)` without a warning when `hidden_layer_sizes` is text that cannot be read.
        - `MLPModel` with the default `scale_features=True` returns a pipeline without `partial_fit`, so it cannot be used for test-then-train as it is (the dashboard builds it without the scaling step).
        - `DriftDetectionError`, `DimensionalityError` and `ConfigurationError` are defined and exported but raised by no analyzer (since stage 3 only by `stride.validation`): outside the `protree` copies the package raises `ValueError` 53 times, plain `Exception` 5 times and `RuntimeError` 3 times.
    - *Datasets.*
        - `stride/datasets/river_dataset.py` creates two `RiverDataset` objects at import and discards them; only the electricity dataset is registered, while the dashboard schemas also name `airlines_drift` and `forest_drift`. The two discarded objects are gone since stage 3; `RiverDatasetType` still lists `Airlines` and `Bikes`, whose streams `RiverDataset` cannot read (their features are not keyed by position), so `generate` raises `ConfigurationError` for them.
        - `RiverDataset.generate` downloads Elec2 on the first call, so it is the only registered dataset without a test of `generate`.
        - `DATASETS = load_datasets()` runs at import and reads `data/imported_datasets` in the working directory.
        - `HyperplaneDriftDataset` builds the concept before and the concept after the drift with the same seed, so the second concept replays the feature values of the first (with 1000 + 1000 samples, 996 values of `X1` occur twice). The marginal distribution of the features cannot change; only the labelling does. Found in stage 3 while checking the data-layer detectors. `SeaDriftDataset` shows the same sign (identical class-wise minima of a feature in both windows) and should be checked with it.
        - Open after the dataset contract (stage 3), for the owner to decide:
            - The column names differ between the families: `X1, X2, ...` and `Y` for the streams with one drift (`RBFDriftDataset`: `x1, ...` and `target`), `x0, x1, ...` and `target` for the streams with several drifts. Unifying them changes the labels in every stored figure.
            - The seed of a dataset is `random_seed`, that of an analyzer `random_state`.
            - A multi-window dataset without `drift_positions` has one drift at sample 500 (the default of the `protree` generators), while the dashboard form says that an empty field means no drift.
            - `SeaDriftDataset` yields boolean labels, the other datasets integers.
            - A comment in `HyperplaneDriftDataset` claimed that `mag_change` has no effect. It has: with 500 + 500 samples, `mag_change=0.9` changes 368 labels against `mag_change=0.0`. The comment is removed and the parameter documented.
    - *Reproducibility (stage 3).*
        - `notebooks/xai_api_usage.ipynb`, executed in a fresh environment built from `uv.lock`, gave other results than the ones stored in the notebook for cells this stage did not touch: the window clustering of the recurrence section found drift windows `[1, 2, 20, 22, 29]` instead of `[10, 20]`, the prototype counts per class were 2 instead of 6 to 16, and the decision boundary rules had other bounds. The stored outputs were kept. Whether the cause is a library version or a missing seed is open; check it when the recurrence analysis moves to the contracts.
        - `uv.lock` pins `h5py` 3.14.0, which has no wheel for Python 3.14, so `uv sync` on 3.14 builds it from source and fails without the HDF5 library. CI installs with `pip` and is not affected.
    - *Dashboard.*
        - The widget key `prototype_fix_outliers` is used by two different checkboxes ("Get max value sample as peak" in Drift Detection and "Fix Outlier Labels" in Prototype Analysis), so the two settings share one value.
        - The settings, stitching and import dialogs are not reached by the smoke test (5 to 10 % covered).
