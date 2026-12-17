# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [1.0.0] - 2026-12-17

### Migration from 0.4.0

Version 1.0.0 moves every analyzer to one contract: the parameters go to the constructor, the data go to the method, and the method returns a result object. The old names have no aliases. This table lists every change of a name or a signature.

| 0.4.0 | Now |
| :--- | :--- |
| `from stride.xai.stats import ...`, `stride.xai.clustering`, `stride.xai.boundary`, `stride.xai.importance`, `stride.xai.recurrence` | `from stride.stats import ...`, `stride.clustering`, `stride.boundary`, `stride.importance`, `stride.recurrence`: the package `stride.xai` is gone |
| `from stride.xai import ClusterDriftDetector` | `from stride import ClusterDriftDetector` or `from stride.clustering import ClusterDriftDetector` |
| `DescriptiveStatisticsDriftDetector(X_before, y_before, X_after, y_after, decision_thr)` | `DescriptiveStatisticsDetector(statistics, thr, drift_thr, decision_thr)` |
| `detector.detect(stat_type, thr=0.2)` returning `(drift_flag, drift_details)` | `detector.detect(X_before, y_before, X_after, y_after)` returning a `DetectionResult` |
| `detector.detect(..., features=[...])` | Pass the columns to compare: `detector.detect(X_before[features], y_before, X_after[features], y_after)` |
| `detector.drift_flag` | `result.drift` (the last result is also kept as `detector.result_`) |
| `detector.stat_shifts[label][feature][stat]` | `result.evidence`: one row per class, feature and statistic, with the relative change in `value` and the statistic in `before` and `after` |
| `detector.drift_details[label][feature][stat]` | The column `flagged` of `result.evidence`; `result.flagged()` returns the flagged rows |
| Imbalance ratio under the feature `"__class_ratio__"` | Rows of the measure `"imbalance_ratio"` without a feature |
| `detector.calculate_stats_before_after()` | `class_statistics(X_before, y_before, X_after, y_after)`: one row per class, feature and statistic |
| `StatisticalTestsDriftDetector(X_before, y_before, X_after, y_after, alpha=..., ...)` | `StatisticalTestsDetector(tests, alpha=..., ...)` |
| `detector.detect(test_type)` returning `bool` | `detector.detect(X_before, y_before, X_after, y_after)` returning a `DetectionResult` |
| `detector.drift_flags[test]` | `result.details["measures"]`: one row per test with the evaluated and flagged pairs and its signal |
| `detector.drift_details[test][label][feature]` with the keys `stat`, `p_value`, `wd`, `js_div`, `kl_div`, `drift` | `result.evidence`: one row per test, class and feature with the columns `value` (statistic or distance), `p_value`, `threshold` and `flagged` |
| `StatisticalTestType.AD`, `StatisticalTestType.WassersteinDistance` | `StatisticalTestType.AndersonDarling`, `StatisticalTestType.Wasserstein` |
| `StatisticalTestType.Spearman`, `spearman_thr` | Removed (see "Removed") |
| `plot_statistic_shift_heatmap(detector.stat_shifts, statistic="mean")` | `plot_statistic_shift_heatmap(result, statistic="mean")` |
| `plot_test_heatmap(detector.drift_details["kolmogorov_smirnov"], value="stat")` | `plot_test_heatmap(result, "kolmogorov_smirnov", value="value")` |
| `ClusterBasedDriftDetector(X_before, y_before, X_after, y_after, k_max=..., ...)` | `ClusterDriftDetector(k_max=..., ...)`; the parameters keep their names and defaults |
| `detector.detect()` returning `(drift_flag, drift_details)` | `detector.detect(X_before, y_before, X_after, y_after)` returning a `DetectionResult`; `detector.explain(X_before, y_before, X_after, y_after)` returns an `Explanation` without running the permutation test |
| `detector.drift_flag`, `detector.strength_of_drift`, `detector.p_value`, `detector.null_strengths` | `result.drift`, `result.strength`, `result.p_value`, `result.details["null_strengths"]` |
| `detector.cluster_labels_old`, `detector.cluster_labels_new` | `result.details["cluster_labels_before"]`, `result.details["cluster_labels_after"]` |
| `detector.cluster_shifts`, `detector.avg_distance_old`, `detector.avg_distance_new`, `detector.avg_distance_shift`, `detector.number_of_clusters_old`, `detector.number_of_clusters_new` | `result.details["clusters"]`: one row per cluster with `class`, `status` (`tracked`, `appeared`, `disappeared`), `n_before`, `n_after`, `centroid_shift`, `spread_before`, `spread_after`, `spread_change` |
| `detector.centers_old`, `detector.centers_new` | `result.details["centroids"]`: one row per cluster and window |
| `detector.drift_details[label]` with the keys `nr_of_clusters`, `centroid_shift`, `desc_stats_changes`, `avg_distance_to_center` | The column `flagged` of `result.evidence`, with the measures `cluster_count`, `centroid_shift`, `mean` / `median` / `std` and `spread` |
| `detector.stats_shifts[cluster][feature][stat]`, `detector.stats_combined` | Rows of `result.evidence` with the measure `mean`, `median` or `std`: the change in `value`, the statistic in `before` and `after` |
| `detector.shift_significance` | The column `p_value` of `result.evidence` (filled when `alpha` is set) |
| `detector.effective_weights` | The column `effective_weight` of `result.details["criteria"]` |
| `detector.X_old`, `detector.X_new` (standardised features) | `detector.explanation_.details["X_before_scaled"]`, `["X_after_scaled"]` |
| `compute_desc_stats_for_clusters(...)`, `compare_desc_stats_for_clusters(...)` | `cluster_statistics(X_before, X_after, cluster_labels_before, cluster_labels_after)`: one row per cluster, feature and statistic |
| `plot_feature_shift_heatmap(detector.stats_shifts, threshold)`, `plot_clustering_heatmap(detector.stats_shifts, threshold)` | `plot_feature_shift_heatmap(result)`, `plot_clustering_heatmap(result)`; the threshold is read from the result |
| `plot_permutation_tests({name: detector})`, `plot_cluster_fate({name: detector})` | `plot_permutation_tests({name: result})`, `plot_cluster_fate({name: result})` |
| `DecisionBoundaryDriftAnalyzer(X_before, y_before, X_after, y_after, random_state=42)` | `DecisionBoundaryExplainer(model, grid_size, ssnp_epochs, ssnp_patience, random_state)` |
| `analyzer.analyze(model_class=Model, model_params={...}, grid_size=..., feature_names=[...])` returning a dictionary | `explainer.explain(X_before, y_before, X_after, y_after)` returning an `Explanation`; the classifier is an instance, `model=Model(...)`, and the feature names are the columns of the windows |
| `results["pre"]`, `results["post"]` with the keys `clf`, `X_2d`, `y_train`, `grid_labels`, `grid_probs`, `grid_bounds` | `explanation.details["map_before"]`, `["map_after"]`: a `DecisionMap` with `model`, `X_2d`, `y`, `labels`, `confidence`, `bounds` |
| `results["disagreement"]["drift_rate"]`, `["viz_tree"]` | `explanation.details["disagreement_rate"]`, `["tree"]` |
| `results["disagreement"]["disagreement_table"]` with the text columns `Rule Label`, `Rule`, `Drift Conf.`, `Samples`, `Coverage`, `Visual Area`, `Leaf_ID` | `explanation.to_frame("rules")` with the columns `rule`, `region`, `confidence`, `samples`, `coverage`, `area`, `leaf`; the shares are numbers between 0 and 1 |
| `results["disagreement"]["drift_leaf_ids"]` | `explanation.to_frame("rules")["leaf"]` |
| `results["ssnp_model"]`, `results["is_2d"]` | `explanation.details["projector"]`, `not explanation.details["projected"]` |
| `DummyProjector` | `IdentityProjector` |
| `visualize_decision_boundary(results, title=...)` | `plot_decision_boundary(explanation, title=...)` or `explanation.plot("boundaries", title=...)` |
| `plot_categorical_drift_map(ssnp_model, viz_tree, drift_leaf_ids, grid_bounds, grid_size, is_2d)` | `plot_categorical_drift_map(explanation)` or `explanation.plot("drift_map")` |
| `compute_disagreement_analysis(clf_pre, clf_post, X_eval_raw, X_eval_scaled, X_grid_high_scaled, ...)` returning a dictionary | `compute_disagreement_analysis(model_before, model_after, X, X_scaled, X_grid, ...)` returning a `DisagreementAnalysis` with `rate`, `rules`, `tree` and `leaves` |
| `get_disagreement_table(tree, feature_names, X_raw, X_scaled, scaler)` returning `(table, leaf_ids)` | `disagreement_rules(tree, feature_names, X, X_scaled, scaler)` returning the table |
| `FeatureImportanceDriftAnalyzer(X_before, y_before, X_after, y_after, feature_names)` | `FeatureImportanceExplainer(method, model, analyses, include_target, abstain_strategy, tau, alpha, min_samples, n_bootstraps, n_repeats, random_state)` |
| `analyzer.compute_drift_importance(importance_method=..., model_class=Model, model_params={...}, ...)` | `FeatureImportanceExplainer(method=..., model=Model(...), analyses="drift", ...).explain(X_before, y_before, X_after, y_after)` |
| `analyzer.compute_predictive_importance_shift(...)` | The same call with `analyses="predictive"`; by default `explain` runs both analyses |
| `result["importance_mean"]`, `["importance_std"]`, `["feature_names"]` | `explanation.to_frame("drift_importance")` with the columns `feature`, `importance`, `std` |
| `result["importance_result"]` | `explanation.details["drift_scores"]`: an `ImportanceScores` with `mean`, `std` and `scores` |
| `result["model"]`, `["accuracy"]`, `["drifting_mask"]` | `explanation.details["discriminator"]`, `["discriminator_accuracy"]`, `["drift_locus"]`; `drift_coverage`, `selective_accuracy`, `rejection_rate` and `drift_locus_fallback` keep their names |
| `result["fi_before"]["importances_mean"]`, `result["fi_after"]["importances_mean"]` | `explanation.to_frame("predictive_importance")` with `importance_before`, `importance_after`, their standard deviations and `change`; the scores are `explanation.details["scores_before"]`, `["scores_after"]` |
| `calculate_feature_importance(...)` returning a dictionary with `importances_mean`, `importances_std`, `importances`, `method` | The same call returning an `ImportanceScores` with `mean`, `std`, `scores`, `method` and `feature_names` |
| `visualize_drift_importance(result, feature_names, plot_type, include_target)` | `plot_drift_importance(explanation, plot_type)` or `explanation.plot("drift_importance", plot_type=...)` |
| `visualize_predictive_importance_shift(result, feature_names, plot_type)` | `plot_predictive_importance_shift(explanation, plot_type)` or `explanation.plot("predictive_importance", plot_type=...)` |
| `BinaryErrorDriftDescriptor(warning_grace_period, rate_calculation_sample_size, ddm, lookback_method, lookforward_method, degradation_only)` | `ErrorRateDriftDescriptor(detector, warning_grace_period, rate_calculation_sample_size, lookback_method, lookforward_method, degradation_only, burn_in)`: `ddm` is `detector` and comes first; pass the parameters by keyword |
| `descriptor.describe_drift()`, `descriptor.last_detected_drift` | `descriptor.describe()` |
| `descriptor.post_process_drift_ends(descriptions)` | `descriptor.describe_all()`: every drift since the last reset with its end estimated, as new objects |
| `descriptor.complete_error_history`, `descriptor.current_index`, `descriptor.ddm` | `descriptor.errors_`, `descriptor.n_seen_`, `descriptor.detector_` |
| `descriptor.assume_warning` | `descriptor.warning_detected` |
| `descriptor.find_drift_start_cusum(idx, lookback_window)`, `find_drift_start_threshold`, `find_drift_start_gradient` | `estimate_drift_start(errors, idx, method, lookback_window, window_size)` |
| `descriptor.find_drift_end_peak(idx, lookforward_window)`, `find_drift_end_recovery` | `estimate_drift_end(errors, idx, method, lookforward_window, window_size)` |
| `visualization_and_correction(descriptions, error_rate, size, visualize=False)` returning a list of dictionaries | `summarize_drifts(descriptions, error_rate, size)` returning a data frame with the same columns and `detected_at` |
| `visualization_and_correction(descriptions, error_rate, size, visualize=True)` | `plot_drift_detection(descriptions, error_rate, size)`, which returns the figure; call `.show()` on it |
| `from stride.drift.binary_descriptor import ...`, `from stride.drift._types import DriftDescription` | `from stride.drift import ...` |
| `prepare_dataset_from_generator`, `create_prototypes_for_stream`, `storage.compute_distance_matrix`, `cluster_windows` and `get_drift_from_clusters` called one after the other | `RecurringConceptAnalyzer(window_size, measure, ...).explain(X, y)`; the single functions remain |
| `visualize_distance_matrix(matrix, drift_positions, title)` | `plot_distance_matrix(matrix, drift_positions, title)` or `explanation.plot("distance_matrix")` |
| `from stride.xai.recurrence.methods import create_prototypes_for_stream, ...` | `from stride.recurrence import ...` |
| `visualize_data_stream(X, y, ...)` | `plot_data_stream(X, y, ...)`; `feature_names` is optional |
| `plot_feature_target_relationship(X, n_features, feature_names, X_before, X_after, y_before, y_after, class_colors, ...)` | `plot_feature_target_relationship(X_before, y_before, X_after, y_after, feature_names=None, class_colors=None, ...)` |
| `plot_feature_space(n_features, feature_names, X_before, X_after, y_before, y_after, class_colors, ...)` | `plot_feature_space(X_before, y_before, X_after, y_after, feature_names=None, class_colors=None, ...)` |
| `plot_class_distribution(class_dist_before, class_dist_after, class_colors, ...)` with dictionaries of class shares | `plot_class_distribution(y_before, y_after, class_colors=None, ...)` with the labels |
| `plot_clusters_by_class(X_before, X_after, y_before, y_after, labels_before, labels_after, show, save, classes)` | `plot_clusters_by_class(X_before, y_before, X_after, y_after, labels_before, labels_after, classes, save)` |
| `plot_cluster_changes_by_class(X_before, X_after, y_before, y_after, ...)` | `plot_cluster_changes_by_class(X_before, y_before, X_after, y_after, ...)` |
| `plot_drift_clustered(X_before, X_after, y_before, y_after, labels_before, labels_after, show, save)`, `plot_centers_shift(...)` with the same arguments | `plot_drift_clustered(X_before, X_after, cluster_labels_before, cluster_labels_after, save)`, `plot_centers_shift(X_before, X_after, cluster_labels_before, cluster_labels_after, ax, save)`: the class labels were not used |
| `plot_cluster_timeline(labels, drift_locations)`, `plot_distance_to_all_windows(storage, window, drift_locations)`, `plot_distance_matrix(matrix, drift_positions)` | The same calls with `drift_windows` |
| `plot_window_detail(storage, window)`, which printed | `print(describe_window(storage, window))` |
| `dataset.generate(1000, 1000, 3)` with positional arguments | `dataset.generate(n_samples_before=1000, n_samples_after=1000, n_features=3)`, or the same names in the constructor: `HyperplaneDriftDataset(n_features=3).generate()` |
| `dataset.generate(random_state=42)`: a name the dataset does not have was ignored | `ConfigurationError`; the seed of every dataset is `random_seed` |
| `dataset.get_params()` returning the defaults of the dashboard (`n_windows_before`, `drift_positions=[28000, 52000, 70000]`) | `dataset.get_params()` returns the parameters of the object, `type(dataset).default_params()` the defaults of the class; the dashboard keeps its own defaults in `dashboard.config.dataset_schemas.DATASET_DEFAULT_PARAMS` |
| `dataset.get_settings_schema()`, `dataset.get_available_settings()` (deprecated in 0.4.0) | `dashboard.config.dataset_schemas.get_dataset_schema(name)` and `get_dataset_available_settings(name)` |
| `generate(drift_positions="28000, 52000")` | `generate(drift_positions=[28000, 52000])` |
| `get_dataset("unknown")` returning `None` | raises `ConfigurationError` with the registered names |
| `streamlit run dashboard/app.py` from a clone | `stride-dashboard` (or `python -m stride.dashboard`) after `pip install "stride-xai[dashboard]"` |
| `from dashboard.config import ...`, `dashboard.utils`, `dashboard.components` | `from stride.dashboard.config import ...`, `stride.dashboard.utils`, `stride.dashboard.components` |
| `DatasetRegistry()` storing uploads in `data/imported_datasets` of the working directory | `DatasetRegistry()` uses `default_data_dir()`; set `STRIDE_DATA_DIR=data/imported_datasets` to keep the old place, or pass `data_dir` |
| `model.get_settings_schema()`, `model.get_available_settings()` (deprecated in 0.4.0) | `stride.dashboard.config.get_model_schema(name)` and `get_model_available_settings(name)` |
| `dashboard.components.tabs.drift_detection.build_online_estimator` | `stride.models.build_online_estimator` |
| `dashboard.components.tabs.drift_detection.generate_error_stream` (with a Streamlit progress bar) | `stride.drift.generate_error_stream(X, y, model, progress=callback)` |
| Session keys `prototype_storage`, `prototype_matrix`, `prototype_labels`, `prototype_drift_locations` of the dashboard | `prototype_explanation`, the `Explanation` of `RecurringConceptAnalyzer` |
| Progress of `create_prototypes_for_stream(..., verbose=True)` and `FullWindowStorage.compute_distance_matrix(verbose=True)` printed to the standard output | The same messages through `logging` at level `INFO` (loggers `stride.recurrence.methods`, `stride.recurrence.full_window_storage`); call `logging.basicConfig(level=logging.INFO)` to see them |

### Changed
- **The library reports through `logging` and does not print** (see the migration table). `import stride` adds a `NullHandler` to the logger `stride`, so nothing is shown until the application configures logging.
- **Every function of `stride` carries complete type annotations**, checked by `mypy` in CI. Annotations that were wrong or too narrow were corrected; no behaviour depends on them:
    - the plots of `stride.clustering` and `summarize_drifts`/`plot_drift_detection` annotate labels and error rates as `ArrayLike` (they were `Sequence[...]`, which excludes the arrays they are called with); `plot_drift_clustered` and `plot_centers_shift` now also accept plain lists of cluster labels;
    - `FullWindowStorage` annotates `measure`, `strategy` and `distance` as `str` (the values are checked when a comparison runs), its prototypes as `stride.recurrence.full_window_storage.Prototypes` and the explainer of a window as optional, which is how `create_prototypes_for_stream` stores it;
    - `MODELS` is annotated `dict[str, type[BaseModel]]`; `resolve_measures` returns members of the enum it was given.
- `plot_permutation_strengths` and `plot_permutation_histogram` raise `DataValidationError` for a result without a drift strength instead of failing inside Matplotlib.
- `SSNP.transform`, `inverse_transform` and `predict` are annotated and documented; `SSNP` has a class docstring with all its parameters.
- **Data-layer detectors follow the core contracts** (breaking; see the migration table). `DescriptiveStatisticsDriftDetector` is now `DescriptiveStatisticsDetector` and `StatisticalTestsDriftDetector` is `StatisticalTestsDetector`:
    - The statistics or tests to evaluate and all thresholds are constructor parameters (`get_params`, `set_params`, `clone`, `default_params`); `detect(X_before, y_before, X_after, y_after)` takes the windows as data frames, arrays or lists and returns a `DetectionResult`, also kept as `result_`.
    - Statistics and tests are given as enum members or as their text values (`"mean"`, `"kolmogorov_smirnov"`), one or several.
    - Both detectors decide in the same three steps: a measurement is flagged, a statistic or test signals drift when more than `drift_thr` (0.2) of its measurements are flagged, and the detector reports drift when more than `decision_thr` (0.4) of them signal it. `result.details["measures"]` lists the second step.
    - Wrong parameters raise `ConfigurationError` and wrong windows `DimensionalityError` or `DataValidationError`; windows without a common class raise `DriftDetectionError`.
    - A class without samples in one of the windows keeps its rows in the evidence with a missing value; `StatisticalTestsDetector` lists such classes in `result.details["skipped_classes"]`.
- **The cluster detector follows the core contracts** (breaking; see the migration table). `ClusterBasedDriftDetector` is now `ClusterDriftDetector`, an analyzer of the data and explanation layers:
    - All settings are constructor parameters with their previous names and defaults; `detect(X_before, y_before, X_after, y_after)` returns a `DetectionResult` and `explain(...)` an `Explanation`. The windows may be data frames, arrays or lists (data frames were required).
    - The 44 result attributes of the detector are replaced by tables: `result.evidence` (one row per measurement of the four criteria), and `clusters`, `centroids` and `criteria` in `result.details`. The criteria are named `cluster_count`, `statistics` (measures `mean`, `median`, `std`), `centroid_shift` and `spread`.
    - A cluster that appeared or disappeared keeps its measurements in the evidence with a missing value, so its statistics in the window where it exists can still be read.
    - The method is unchanged. On 85 recorded comparisons (17 window pairs, 5 configurations) the new class gives the same decision, strength, p-value, permutation strengths, cluster IDs and flags as the old one; centroid shifts, statistics and spreads agree to 1e-15.
    - Wrong parameters raise `ConfigurationError` when `detect` or `explain` runs (they raised `ValueError` or `AssertionError` in the constructor). `weights` must be four numbers that are not negative; its default is a tuple.
    - `plot_feature_shift_heatmap`, `plot_clustering_heatmap`, `plot_permutation_tests` and `plot_cluster_fate` take results of the detector instead of detector attributes. `plot_feature_shift_heatmap` leaves out clusters that appeared or disappeared and lists the features in the order of the data.
    - Dashboard: the Clustering Analysis tab reads the result tables; what it shows is unchanged.
- `plot_statistic_shift_heatmap` and `plot_test_heatmap` take the result of the detector (or its evidence table); `plot_test_heatmap` takes the test as its second argument.
- `plot_boxplot`, `plot_histogram`, `plot_violin`, `plot_qq`, `plot_kde` and `plot_ecdf` have explicit signatures `(X_before, y_before, X_after, y_after, ..., sharey=True, save=None)`. They were built by a decorator, so `help()` and the API reference showed the arguments of an internal drawing function. `sharey` was accepted and ignored before; it now works.
- `StatisticalTestsDetector` computes the Jensen-Shannon and Kullback-Leibler divergences on the features as given instead of min-max scaled ones (the new estimate does not depend on the unit) and no longer emits the SciPy warnings of the Anderson-Darling test.
- Dashboard: the Statistical Tests and Data Comparison tabs use the new detectors; the statistics table of the Data Comparison tab has one row per class, feature and statistic.
- `DimensionalityError` and `ConfigurationError` are also `ValueError`, so they can replace the plain `ValueError`s of the package without breaking code that catches those.
- `DriftDescription` is defined in `stride.results`; it is still importable from `stride.drift`.
- **Cluster-Based Drift Detection** (`ClusterBasedDriftDetector`):
    - New defaults `matching="reference"` and `n_permutations=50`: the detection window is assigned to the X-Means clusters of the reference window, so both windows are compared on the same partition, and drift is decided by a permutation test (`p_value < permutation_alpha`) instead of the fixed `decision_thr`. On synthetic benchmarks (SEA, Hyperplane, LWI, RBF; 20 seeds) the false-alarm rate drops from up to 0.20 to 0.00 and SEA detection rate rises from 0.85 to 1.00. Detection takes about 1-2 s; pass `matching="independent", n_permutations=0` for the previous behaviour.
    - Per-cluster statistic changes are absolute differences in standard deviations of the standardised feature instead of relative changes, which were unstable for values near zero.
    - Appeared and disappeared clusters count only towards the cluster-count criterion; missing statistics are no longer counted as drift; criteria without evaluations are excluded from the weighted score (`effective_weights`).
- **Cluster IDs**: clusters of the reference window are numbered `0 … n-1` and clusters found only in the detection window from `n` on, instead of interleaving new clusters with the reference clusters of the following classes.
- `stride.clustering.plot_clusters_by_class`: the before and after panels of a class share their axes, so a displacement of the class is visible directly instead of being hidden by two different scales; the new `classes` argument plots selected classes only.
- Dashboard Data Comparison tab: removed the relative change column of the descriptive statistics, which exploded for values near zero.
- Notebooks `DDM`, `common`, `data_drift_with_desc_stats` and `prototype_drift_analysis` import from `stride` instead of the removed `src` layout.
- **Python 3.11 is the minimum** (breaking). Python 3.10 reached its end of life in October 2026, and `river` 0.23 publishes no wheels for it, so installing on 3.10 needed a Rust compiler. Supported versions: 3.11 to 3.14.
- **NumPy 2 is required** (breaking): `numpy>=2.0` replaces `numpy<2.0`. The old limit excluded Python 3.13 and 3.14, kept `river` at 0.23 and `pandas` at 2.3, and crashed with the newest TensorFlow. The extras require `tensorflow>=2.18`, the first release that supports NumPy 2.
- Development: the tests run with `pytest` (`pip install -e ".[dev]"` installs it with `pytest-cov`); CI runs on every branch, on Python 3.11 to 3.14, and once without optional dependencies.
- Packaging: the licence is declared as the SPDX expression `MIT`, and `THIRD_PARTY_NOTICES.md` is shipped in the wheel and the source distribution next to `LICENSE`.
- **Datasets**: multi-window datasets use string feature names (`x0, x1, ...`) instead of integer column names.
- **Decision Boundary Analysis** (`DecisionBoundaryDriftAnalyzer`): the SSNP projection is trained on the before and after windows together instead of the before window alone; both maps still share one projection. On Linear Weight Inversion the post-drift map now matches the post-drift classifier on 92% of points instead of 52%, and the boundary rotation becomes visible. On SEA the post-drift match rises from 91% to 97%; on Random Tree it falls from 96–97% to 75–79%; RBF is unchanged and Hyperplane (2 features, no SSNP) is unaffected.
- **The explanation-layer analyzers for two windows follow the core contracts** (breaking; see the migration table). `DecisionBoundaryDriftAnalyzer` is now `DecisionBoundaryExplainer` and `FeatureImportanceDriftAnalyzer` is now `FeatureImportanceExplainer`:
    - All settings are constructor parameters; `explain(X_before, y_before, X_after, y_after)` takes the windows and returns an `Explanation` with tables, details and figures. One configured explainer is reused for any number of window pairs.
    - The classifier is given as an unfitted instance (`model=RandomForestModel(n_estimators=50)`) in place of a class with a dictionary of parameters. It is copied for every fit and keeps its own `random_state`; `DecisionBoundaryDriftAnalyzer` replaced that seed with its own.
    - `FeatureImportanceExplainer.explain` runs the drift importance and the predictive importance; `analyses` selects one of them. The two result dictionaries with different key names are replaced by the tables `drift_importance` and `predictive_importance` and by `ImportanceScores` objects.
    - The rules of the decision boundary analysis hold numbers: `confidence`, `coverage` and `area` are shares between 0 and 1 instead of text such as `"12.3%"`. Without disagreement the table is empty with its usual columns (it was `None`, or a frame with the single column `No Drift Regions Found`).
    - The methods are unchanged. On 56 recorded analyses (decision maps for two and for more features with three classifiers; drift importance with six settings and predictive importance on three window pairs with two classifiers; LIME) the new classes give the same grids, rules, disagreement rates, drift loci and importance scores as the 0.4.0 classes, to 2e-15.
    - Wrong parameters raise `ConfigurationError` when `explain` runs; an unknown `abstain_strategy`, `tau` or `alpha` out of range raised a plain `ValueError`.
    - `visualize_decision_boundary`, `visualize_drift_importance` and `visualize_predictive_importance_shift` are renamed to `plot_decision_boundary`, `plot_drift_importance` and `plot_predictive_importance_shift`, and all four figures take the explanation as their only data argument. The panels of the boundary figure are titled "Before drift" and "After drift"; for two features its axes carry the names of the features instead of `x1` and `x2`.
    - The conformal drift locus gives every bootstrap copy of a classifier with a seed a new seed. Before, this happened only when `random_state` was written out in `model_params`.
    - Arrays without column names get the feature names `x0, x1, ...` (they were `Feature 0, ...` in the rules and `Feature_0, ...` in the importance), as in the other analyzers.
- **The error-rate descriptor follows the core contracts** (breaking; see the migration table). `BinaryErrorDriftDescriptor` is now `ErrorRateDriftDescriptor`, an analyzer of the model layer for a stream, like `DualADWIN`:
    - All settings are constructor parameters (`get_params`, `set_params`, `clone`, `default_params`); `update(x)` takes the next error, `drift_detected` and `warning_detected` describe the last element, `reset()` starts anew and `process(stream)` feeds a whole stream and returns the positions of the detections. Setting a parameter resets the descriptor.
    - The detector passed to the constructor is a template. The descriptor works on a copy (`detector_`), made again at every reset, and leaves the given object untouched. Before, it used the object itself, so a descriptor could not be reused for a second stream and two descriptors could share one detector.
    - `describe()` returns the last drift as known at its detection; `describe_all()` returns every drift since the last reset with its end estimated from the errors that followed. Both replace a loop that collected `last_detected_drift` and passed the list to `post_process_drift_ends`, which changed the descriptions in place.
    - `burn_in` is a parameter of the descriptor; it existed only in `run_drift_detection`.
    - The five `find_drift_*` methods are the functions `estimate_drift_start` and `estimate_drift_end`, which take any sequence of errors.
    - `visualization_and_correction` is split into `summarize_drifts` (a data frame; the descriptions are not changed) and `plot_drift_detection` (returns the Plotly figure and no longer calls `show()`).
    - An unknown detector, lookback or lookforward method raises `ConfigurationError` when the descriptor is created; `run_drift_detection` raised a plain `Exception`, and the class accepted any text and failed at the first detection.
    - `generate_error_stream` accepts data frames and series as well as arrays.
    - The module `stride.drift.binary_descriptor` (690 lines) is split into `descriptor`, `detection`, `visualization` and `_changepoints`.
    - The method is unchanged. 1057 recorded comparisons (seven error streams with six detectors, four lookback and three lookforward methods, both directions of change, burn-in and ADWIN parameters; the drift and warning flags of every element with `DualADWIN`; the summary tables; the error stream of a classifier) give the same descriptions and flags as before.
- **The recurring concept analysis has an analyzer** (see the migration table). `RecurringConceptAnalyzer` is the analyzer of the explanation layer for a stream cut into windows:
    - `explain(X, y)` takes the stream as a data frame or an array, cuts it into windows of `window_size`, trains a copy of the online forest, selects the prototypes of every window, computes the distances between the windows and clusters them. It returns an `Explanation` with the tables `windows` (concept of every window, where it changes and where an earlier concept returns), `concepts` (windows and occurrences of every concept) and `distances`, the figures `timeline`, `distance_matrix` and `prototypes`, and the `FullWindowStorage` under `details["storage"]`.
    - The parameters (`measure`, `strategy`, `alpha`, `fallback_alpha`, `min_cluster_size`, `fix_outliers`, `median_filter_width`, the model) are constructor parameters and are validated when `explain` runs. The analyzer accepts the three distances; the four similarity measures of `FullWindowStorage` are not offered because a similarity is not a distance to cluster on.
    - The method is unchanged: on 248 recorded comparisons (four streams, two forests, frames and arrays, three distances, two strategies, three clustering settings) the prototypes, the distance matrices, the concepts and the drift windows are the same as with the functions called by hand.
    - The prototype analysis tab of the dashboard runs the analyzer. It no longer repeats the pipeline in its own code and shows one progress message instead of a bar per window.
- `visualize_distance_matrix` is renamed to `plot_distance_matrix`.
- `create_prototypes_for_stream` takes `alpha` and `fallback_alpha` (they were fixed at 0.01 and 0.05) and `cluster_windows` takes `min_cluster_size` (fixed at 3).
- `FullWindowStorage` raises `ConfigurationError` for an unknown measure. It returned the distance 0.0, so a misspelled measure gave a matrix of zeros. An unknown window number raises `ConfigurationError` as well (a `ValueError` as before).
- **One convention for the plotting functions** (breaking; see the migration table and `docs/api/plotting.md`). Every function is named `plot_<what>`, takes the data first (a result object, or the windows in the order of the analyzers: `X_before, y_before, X_after, y_after`), then the options, then `ax` and `save`, takes no `show` argument and returns its figure:
    - The scatter plots of the clusters take the windows in the order of the analyzers; `plot_drift_clustered` and `plot_centers_shift` no longer take the class labels, which they did not use. The unused `show` argument is gone.
    - The stream plots of `stride.plotting` take the two windows instead of a mix of the stream, the number of features and the windows; feature names and class colours are optional, and data frames are accepted. `plot_class_distribution` takes the labels and computes the shares. `visualize_data_stream` is `plot_data_stream`.
    - The three figures of the recurring concept analysis that mark drifts name the argument `drift_windows`; it was `drift_locations` in two and `drift_positions` in one.
    - `plot_window_detail` printed a report and returned nothing. It is `describe_window` and returns the text.
    - The figures are unchanged: 88 recorded images of the stream, cluster and recurrence plots are identical byte for byte, and the report text is the same. The six images of the scatter variant differ only in the jitter (see Fixed).
- **One contract for the datasets** (breaking; see the migration table and `docs/api/datasets.md`). A dataset follows the convention of the analyzers: the parameters are arguments of the constructor, `generate()` returns the stream, and `get_params`, `set_params` and `default_params` describe the parameters.
    - `generate(**overrides)` still takes parameters, as keyword arguments only; they apply to that call and leave the object unchanged, so `get_dataset(name).generate(...)` works as before.
    - A parameter the dataset does not have raises `ConfigurationError` instead of being ignored. Values outside their range (a stream length below 1, more SEA features than three, a negative drift position) raise it too; the checks that existed raised a plain `ValueError`, of which `ConfigurationError` is a subclass.
    - `generate` returns a data frame with string column names and a series, both indexed `0, 1, ...`, for every dataset; a dataset that produces anything else raises `DataValidationError`.
    - The seven streams with several drifts share the base class `MultiWindowDataset`; each was a copy of the same 60 lines. `drift_positions` is a sequence of positions; the comma-separated text of the dashboard form is parsed by the dashboard.
    - `dataset.get_params()` returned defaults of the dashboard that `generate` did not have (`n_windows_before`, three drift positions for a stream of any length). They moved to `dashboard.config.dataset_schemas.DATASET_DEFAULT_PARAMS`, and `dashboard.utils.generation_params` translates the settings of the dashboard into parameters of a dataset in one place instead of three.
    - `get_dataset` raises `ConfigurationError` for an unknown name instead of returning `None`.
    - `display_name` stays on the datasets as a plain label, as on the analyzers and the models; `BaseDataset` builds it from `name` unless a class sets it.
    - The generated data are unchanged: 92 recorded streams (every built-in dataset with several parameter sets, the semi-synthetic schedules with their ground truth, imported files, and the streams the dashboard generates by default) are identical.
- **Package layout by method** (breaking; see the migration table). The subpackages of `stride.xai` moved one level up: `stride.stats`, `stride.clustering`, `stride.boundary`, `stride.importance` and `stride.recurrence`, next to `stride.drift`. Half of what `stride.xai` held are detectors of the data layer and not explanations, so the name described the package wrongly; the layer of an analyzer is given by its base class and by `layers()`. `stride.xai` has no alias. The distribution is still named `stride-xai`, and the optional dependency groups `xai` and `xai-full` keep their names.
- **Errors of arguments and data use the exceptions of `stride.exceptions` everywhere.** The 30 places that still raised a plain `ValueError` (feature matching, drift blending, the scaler and the reducer of `stride.common`, the plots of the statistics and of the clusters, X-means) raise `ConfigurationError` for a parameter and `DataValidationError` for data. Both are subclasses of `ValueError`, so code that catches `ValueError` works as before. `SSNP` raised a plain `Exception` for a model that is not fitted and for missing labels; it raises scikit-learn's `NotFittedError` and `ConfigurationError`. Wrong use of an object (a scaler or reducer that is not fitted) still raises `RuntimeError`.
- **The dashboard is part of the package** (breaking; see the migration table). `dashboard/` moved to `src/stride/dashboard/` and is imported as `stride.dashboard`, so the wheel contains it together with its style sheet, and one release carries the framework and the GUI.
    - It starts with the command `stride-dashboard` (or `python -m stride.dashboard`) from any directory; options are passed on to `streamlit run`. The script no longer changes `sys.path`.
    - Its dependencies stay optional: `import stride` works without the `dashboard` extra and does not import Streamlit. No module outside `stride.dashboard` imports Streamlit or the dashboard, and the dashboard imports only names that `stride` and its subpackages list in `__all__`; `tests/test_dashboard_package.py` checks both rules.
    - `dashboard/app.py` in the repository is now a few lines that run the packaged script, so that a hosted deployment whose main file is `dashboard/app.py` (Streamlit Community Cloud) keeps working. It is not part of the package.
- **Saved datasets live in a user data directory** (breaking). `DatasetRegistry()` kept uploaded and stitched datasets in `data/imported_datasets` relative to the working directory, which does not exist for an installed package. The default is now `default_data_dir()`: the directory named by the environment variable `STRIDE_DATA_DIR`, or the data directory of the user. Reading a registry no longer creates a directory (`import stride.datasets` created `data/imported_datasets` in whatever directory Python was started from); it is created when the first dataset is saved.
- **The dashboard computes nothing itself** (stage 4). The Drift Detection, Prototype Analysis and Clustering tabs and the dataset stitcher read the settings, call the library and render; what they computed moved to `stride` (see Added). The tabs shrank from 534, 810 and 637 lines to 358, 362 and 521, and every figure of the dashboard comes from a plotting function of the library. Recorded tables of the Clustering tab (7 scenarios) and the report and figures of the recurring concept analysis are unchanged.
    - Prototype Analysis draws its figures with the functions of `stride.recurrence`, so some details of their look follow the library: the comparison of windows shares one value axis, and the lines for drifts in "Distance to All Windows" sit between the windows.
    - The preview of the drift schedule in the dataset stitcher is drawn from `DriftBlender` itself; it was a second copy of the formulas. For a recurring drift it now marks every change point, not the unused inflection point.
    - The error-rate figure of Drift Detection is `plot_drift_detection`; a single drift is named "Drift" in the legend.
- `plot_drift_detection` takes `ground_truth_points`, `ground_truth_intervals`, `shade_drifts`, `title` and `style` (`"paper"`, the look it had, or `"plain"`, which leaves size, colors and fonts to the Plotly template).
- `generate_error_stream` takes an optional `progress` callback.
- `plot_prototype_comparison` draws windows that do not have prototypes of the same classes (it raised `KeyError`) and a single class or window.
- `DriftBlender.blend` takes its probabilities and change points from the new `schedule_probabilities` and `ground_truth`; the 92 recorded streams are unchanged.

### Added
- **Documentation and images** (stage 6 of the roadmap):
    - A gallery of the figures of every layer (`docs/gallery.md`), written by `scripts/generate_gallery.py`: the script runs the code shown on the page and saves what it draws, and the documentation workflows run it before the site is built, so the published images are the ones the current code draws.
    - An architecture diagram (`docs/assets/architecture.png`), drawn by `scripts/draw_architecture.py`; a test checks that it names every public package.
    - Screenshots of the dashboard (`docs/assets/dashboard/`), taken by `scripts/take_screenshots.py` from a running dashboard.
    - `CONTRIBUTING.md` in the repository root (the page of the documentation includes it; it gained sections on reporting bugs and on the figures of the documentation) and `CODE_OF_CONDUCT.md` (Contributor Covenant 2.1).
    - Tests (`tests/test_documentation.py`): the gallery page is the one the script writes and every figure can be drawn; the README has only absolute links, and the files, documentation pages and extras it names exist.
- **Quality tooling** (stage 5 of the roadmap):
    - `ruff` checks imports (`I`), likely bugs (`B`), outdated syntax (`UP`), simplifications (`SIM`), the complete Google docstring convention (`D`) and `print` calls (`T20`), in addition to `E`, `W` and `F`. The global exceptions for long lines, unused imports and unused variables are gone; what is switched off is listed with its reason in `pyproject.toml`.
    - `mypy` checks `src/stride` in a new CI job, against the versions of `uv.lock`, with `disallow_untyped_defs`: a function without complete annotations fails the build.
    - `.pre-commit-config.yaml` runs the same three checks (`ruff check`, `ruff format --check`, `mypy`) before a commit; `pre-commit install` enables it.
    - Docstrings for every public module, class, function and method that had none (`SSNP`, the model wrappers, `DatasetRegistry`, the `name` and `display_name` of the datasets, the modules of the dashboard).
- **Core contracts for the analyzers** (first step of the unified API for 1.0.0):
    - `stride.base`: `DriftAnalyzer` (name, layers, and parameters as in scikit-learn: `get_params`, `set_params`, `clone`, `default_params`), one base class per shape of input (`WindowPairAnalyzer`, `StreamAnalyzer`, `WindowSequenceAnalyzer`) and one mixin per layer (`DataLayerMixin` with `detect`, `ModelLayerMixin` with `drift_detected`, `warning_detected` and `describe`, `ExplanationLayerMixin` with `explain`).
    - `stride.results`: `DetectionResult` (decision, strength, p-value and one evidence table with the columns class, feature, measure, value, flagged) and `Explanation` (named tables, figures drawn on request with `plot`); both convert to a data frame with `to_frame()`.
    - `stride.validation`: `check_window_pair`, `check_window_sequence`, `check_features`, `check_labels`, `check_option` and `check_in_range`. Inputs may be data frames, arrays or lists and are never changed.
    - `stride.exceptions.DataValidationError` for inputs with wrong content (text features, missing values, different feature names in the two windows).
- `DualADWIN` follows the new contracts: `process(stream)` returns the positions of the detections, `reset()` starts anew, `describe()` returns the last detection, `n_seen_` counts the observations, and the parameters are available through `get_params`/`set_params`. `update`, `drift_detected`, `warning_detected`, `width` and `estimation` behave as before.
- `stride.stats`: `class_statistics` (table of the class-wise statistics of both windows), `relative_change` and `binned_divergences` (Jensen-Shannon and Kullback-Leibler divergences that do not depend on the sample size); the subpackage defines `__all__`.
- `THIRD_PARTY_NOTICES.md`: origin, licence and changes of the adapted third-party code (`ssnp.py`, the `protree` copy).
- Cluster detector: a permutation test of the drift strength (`n_permutations`, `permutation_alpha`; p-value and permutation strengths in the result), `alpha` (optional size-aware significance tests), `xmeans_repeat`, `novelty_quantile` and `n_jobs` (parallel permutations).
- `ClusterDriftDetector.explain`: the description of the cluster changes without the permutation test, as an `Explanation` with the tables `clusters`, `evidence`, `centroids` and `criteria` and the figures `changes`, `clusters`, `centroids` and `feature_shifts`. `detect` fills the same explanation as `explanation_`.
- `stride.clustering.cluster_statistics`: mean, median and standard deviation per cluster and feature in both windows, and their change, as one table.
- `stride.clustering.__all__` lists the plotting functions.
- `stride.clustering`: `assign_to_reference`, `calculate_shift_significance`, `bic_score`; `run_xmeans(repeat=...)` keeps the run with the best BIC.
- Dashboard clustering tab, focused on explaining the change instead of deciding whether drift occurred: a table of changes per cluster (disappeared, appeared, moved, statistics changed, wider/narrower, grew/shrank; sizes and share of the class; key features in standard deviations), the class-wise cluster plots, centroid shifts and a feature × cluster heatmap shown together, and detailed tables in expanders. Detector settings (cluster range, matching mode, per-cluster significance tests); the permutation check is hidden behind `SHOW_PERMUTATION_CHECK`; results cached per pair of windows.
- Summary plots for comparing many detections and for streams with known change points, used in `notebooks/insects_drift_analysis.ipynb`:
    - `stride.plotting`: `plot_class_share_over_time` (stacked class shares along the stream) and `plot_feature_over_time` (class-wise mean of a feature along the stream with segment means).
    - `stride.stats`: `plot_statistic_shift_heatmap` (class × feature relative change of a descriptive statistic) and `plot_test_heatmap` (class × feature test statistic with the drifting pairs marked).
    - `stride.clustering`: `plot_permutation_tests` (observed drift strength against the permutation distribution), `plot_cluster_fate` (tracked, disappeared and appeared clusters) and `plot_cluster_changes_by_class` (both windows per class with centroid shifts and cluster fates).
- `stride.clustering.plot_feature_shift_heatmap`: signed change of a per-cluster statistic for every feature and cluster, with changes beyond the threshold outlined.
- Dashboard Statistical Tests tab: Kolmogorov-Smirnov, Anderson-Darling, Wasserstein and Jensen-Shannon per feature and class with configurable significance level and thresholds, the share of flagged pairs per test, and a feature table with highlighted flags. The tab explains which features changed; it does not report a drift decision.
- `DecisionMap`, `DisagreementAnalysis`, `RULE_COLUMNS` and `IdentityProjector` in `stride.boundary`; `ImportanceScores` (with `to_frame()`), `confidence_locus` and `conformal_locus` in `stride.importance`. The two ways to find a drift locus were private static methods.
- `explanation.details["rule_map"]` of the decision boundary analysis: the number of the rule of every grid point, so the drift map is drawn without running the projection again.
- `explanation.details["target_importance"]` of the feature importance analysis: the importance of the label for the discriminator, which was computed and thrown away.
- `n_repeats` and `random_state` of `FeatureImportanceExplainer` reach the importance method; they were fixed at 30 and 42.
- `__all__` in `stride.boundary` and `stride.importance` lists the plotting functions when Matplotlib is installed.
- `stride.drift.create_detector` builds a detector of river by its name; `DETECTOR_TYPES`, `LOOKBACK_METHODS`, `LOOKFORWARD_METHODS` and `DRIFT_SUMMARY_COLUMNS` list the accepted names and the columns of the drift summary.
- `__all__` of `stride.drift` lists `run_drift_detection`, `generate_error_stream` and the other functions; they could be imported but were not listed.
- `stride.recurrence` exports `create_prototypes_for_stream`, `prepare_dataset_from_generator`, `median_mask`, `median_mask_2d`, `threshold_test` and `clustered_labels_accuracy`, which had to be imported from `stride.recurrence.methods`, and lists the plotting functions in `__all__` when Matplotlib is installed. `MEASURES`, `STRATEGIES` and `WINDOW_MEASURES` list the accepted names.
- An optional `ax` for the single-panel figures that lacked it: `plot_centers_shift`, `plot_clustering_heatmap`, `plot_feature_shift_heatmap`, `plot_categorical_drift_map`, `plot_drift_importance`, `plot_predictive_importance_shift`, `plot_distance_matrix`, `plot_distance_to_all_windows` and `plot_threshold_analysis_results`. They draw into a figure of the caller and leave its layout alone.
- `tests/test_plotting_conventions.py` checks the conventions on every public plotting function, so a new function that breaks them fails the tests.
- `BaseDataset.default_params()`, `set_params()` and a `get_params()` that reports the parameters of the object; `MultiWindowDataset` as the base of the streams with several drifts.
- `tests/test_dataset_contract.py` runs every built-in dataset against the contract; `tests/test_dashboard_dataset_params.py` checks that every field of a dashboard form is a parameter of its dataset.
- Docstrings for every dataset class and for the registry functions of `stride.datasets`.
- `__all__` in every module of STRIDE that defines public names, and `DriftBlendResult` (the result of `DriftBlender.blend`) exported from `stride.datasets`. `tests/test_public_api.py` keeps the lists complete: every package and module lists its public names, and every listed name exists.
- `docs/api/base.md` states the package layout and what the public API is.
- The console command `stride-dashboard`, `stride.dashboard.cli.main` and `app_path`, `default_data_dir()` and `DATA_DIR_VARIABLE` in `stride.datasets`.
- `stride.plotting.format_class_label`: the text of a class label in figures and tables. It replaces four private copies of the same function in the library and the dashboard.
- `stride.clustering`: `summarize_cluster_changes` (one row per cluster: what changed, sizes, shares, shift, spread and the key features), `statistic_shifts`, `applied_threshold`, `plot_permutation_histogram`, and the constants `CLUSTER_CHANGE_COLUMNS` and `STATISTICS`.
- `stride.drift`: `rolling_error_rate` (the error rate that `summarize_drifts` and `plot_drift_detection` expect), `compare_with_ground_truth` (delay of every detected drift from the known change points) with `GROUND_TRUTH_COLUMNS`, and `PLOT_STYLES`.
- `stride.models.build_online_estimator`: the estimator of a model wrapper that learns one sample at a time.
- `stride.recurrence`: `RecurringConceptAnalyzer.recluster` (repeat the distances and the clustering on the prototypes of an earlier explanation, without training again); the tables `summarize_windows`, `class_counts`, `prototype_counts`, `nearest_prototype_class`, `prototype_coverage` and `prototype_feature_statistics`; the figures `plot_class_shares`, `plot_prototype_counts`, `plot_window_class_counts` and `plot_window_prototypes`.
- `stride.datasets.DriftBlender.schedule_probabilities` and `ground_truth`: the schedule and the change points of a blend without the data; `stride.plotting.plot_drift_schedule` draws them.
- CI: the packaging job checks that the built wheel holds the dashboard, its style sheet and the command `stride-dashboard`.
- Tests: `tests/test_cluster_summary.py`, `tests/test_recurrence_summary.py`, `tests/test_dashboard_dialogs.py` (the dataset stitcher dialog opens, previews every schedule and registers a stream), and three rules of the thin client in `tests/test_dashboard_package.py`.

- The README is rewritten around its first screen: what STRIDE is, a picture of the dashboard, an example of 15 lines that the tests run, and the installation. It no longer lists models and benchmark datasets that the package does not have (support vector machines, logistic regression, Covertype, NOAA), and the tree of the source files gave way to the architecture diagram.

### Removed
- The check for a missing Matplotlib in `stride.plotting.stream` (`OptionalDependencyError` naming the extra `vis`): Matplotlib is a core dependency, so the branch could not be reached.
- **`StatisticalTestType.Spearman` and the parameter `spearman_thr`** (breaking). The option correlated the samples of the two windows paired by their position, which has no meaning for two independent windows, and it truncated the longer window.
- The `features` argument of the descriptive statistics detector; pass the columns to compare instead.
- `stride.clustering`: `compute_desc_stats_for_clusters` and `compare_desc_stats_for_clusters` (replaced by `cluster_statistics`), the unused `show` argument of `plot_clustering_heatmap`, and the helpers of `stride.clustering.statistics` that only the detector used (`assess_statistics_shifts`, `calculate_centroid_shifts`, `calculate_avg_distances`, `calculate_avg_distance_from_centroid`).
- **Imports from the layout before 0.4.0** (breaking): the `src` and `DDM` compatibility packages and the aliases `stride.DDM`, `stride.clustering`, `stride.decision_boundary`, `stride.feature_importance`, `stride.recurrence` and `stride.descriptive_statistics`. Use `stride.drift`, `stride.clustering`, `stride.boundary`, `stride.importance`, `stride.recurrence` and `stride.stats`; three of these names are packages again, with the contents that 0.4.0 had under `stride.xai`.
- `stride.xai.recurrence.visualisation` (alias of `stride.xai.recurrence.visualization`).
- `RandomRBFDriftDataset` and `CSVDataset`, which were no longer registered in `DATASETS` (`RBFDriftDataset` and imported CSV datasets replace them), and `stride.recurrence.visualization.show_distance_median`.
- `requirements.txt`: `pyproject.toml` is the only place where dependencies are declared. Install with `pip install -e ".[all]"`, or `uv sync --extra all` for the locked versions.
- The `drift` extra (`river` is a core dependency). `icecream` is no longer installed by the `dashboard` and `all` extras, and `ruff` only by `dev`.
- `DecisionBoundaryDriftAnalyzer`, `FeatureImportanceDriftAnalyzer`, `DummyProjector`, `get_disagreement_table`, `visualize_decision_boundary`, `visualize_drift_importance` and `visualize_predictive_importance_shift` under these names (see the migration table).
- `BinaryErrorDriftDescriptor` with `describe_drift`, `post_process_drift_ends`, the `find_drift_*` methods and the attributes `error_history`, `complete_error_history`, `current_index`, `last_detected_drift`, `assume_warning`, `previous_was_warning`, `warning_grace_period_left` and `ddm`; `visualization_and_correction`; the modules `stride.drift.binary_descriptor` and `stride.drift._types` (see the migration table).
- `BaseDataset.get_settings_schema()` and `get_available_settings()`: deprecated in 0.4.0, and they made the package import `dashboard`.
- Four helpers that were used only inside their own module are private: `transform_labels_with_mapping` and `get_final_labels` (`stride.clustering.matching`), `reduce_dimensions` (`stride.clustering.visualization`) and `evaluate_threshold` (`stride.recurrence.methods`). None was exported by a package.
- `BaseModel.get_settings_schema()` and `get_available_settings()`: deprecated in 0.4.0, and they imported the dashboard from the core package.

### Fixed
- Dashboard on macOS: the Data Comparison tab stopped with `RuntimeError: Cannot create a GUI FigureManager outside the main thread`. Streamlit runs the application in a worker thread and, since it no longer selects a Matplotlib backend itself, the window backend of macOS was used. The application selects the `Agg` backend. Found while taking the screenshots; the test suite always ran with `MPLBACKEND=Agg` and could not see it.
- Descriptive statistics detector (found in the INSECTS analysis):
    - only increases of a statistic were flagged; a decrease now counts like an increase (the absolute relative change is compared with `thr`);
    - a statistic signalled drift as soon as a single (class, feature) pair was flagged, so with many classes and features the detector always reported drift; it now needs more than `drift_thr` of the pairs;
    - the relative change was divided by `|before + 1e-10|`, which gave a meaningless large number for a statistic of exactly 0; it is now 0 for an unchanged value and infinite otherwise;
    - classes missing from one window were compared against a statistic of 0.
- Statistical tests detector (found in the INSECTS analysis): the histogram estimates of the Jensen-Shannon and Kullback-Leibler divergences grew as the windows shrank (two samples of 100 values from one distribution gave a Jensen-Shannon divergence of 0.08 on 30 bins, above the threshold of 0.05, and Kullback-Leibler flagged most unchanged pairs). `binned_divergences` limits the number of bins by the sample size, bins both samples on their common range, adds half a count to every bin and subtracts the value expected without a change.
- `import stride` failed after `pip install stride-xai` without extras: `plotly` was imported unconditionally by `stride.drift` and `stride.recurrence.visualization`, and `typing-extensions`, which `river` imports, was not declared. `visualization_and_correction` and `plot_cluster_timeline` now raise `OptionalDependencyError` when `plotly` is missing.
- `pip install "stride-xai[deeplearning]"` selected TensorFlow 2.22, which needs NumPy 2 and crashed in `SSNP.fit` with the `numpy<2.0` that the package required; the package now requires NumPy 2.
- `plot_boxplot` required the `show_` argument although its documentation gave `PlotOptions.Median` as the default.
- `plot_violin` required the `show_` argument although its documentation gave `PlotOptions.Median` as the default, and rejected `PlotOptions.Both`.
- Statistical tests detector: a class with a single sample per window made the Anderson-Darling test fail or return `nan` with a warning; such a pair now has a missing value and does not take part in the decision.
- `run_xmeans` was not reproducible for a given `random_state` and changed the global `random` state (#31).
- Cluster labels were mixed up between classes when class labels were not sorted in set order (e.g. text labels), and the detector crashed on classes missing from a window or smaller than `k_init` (#32).
- Dashboard clustering tab: the "average distance to center change" table and the per-class contribution table (3+ classes) raised errors; the centroid-shift plot failed with more than 20 clusters; class-wise plots failed for text labels.
- Feature Importance tab failed with LIME on RBF, Mixed and SEA multi-window datasets (integer feature names).
- Prototype Analysis failed on NumPy 2.4 (`np.in1d` removed).
- `stride.boundary` did not export `visualize_decision_boundary`.
- Documentation: code examples that did not run with the current API.
- `notebooks/xai_api_usage.ipynb`: was partly unexecuted and contained a debugging cell, raw NumPy reprs and nested dictionaries in the outputs, and an outdated description of cluster matching; it now runs end to end with tables instead of raw dictionaries and uses only the four dashboard tests; added the class-wise cluster plot of both blocks.
- Statistical tests detector: Wasserstein and Anderson-Darling raised errors and KS/JS/KL returned meaningless values for a class missing from one window (such classes are now skipped and excluded from the share of flagged pairs); Anderson-Darling raised an error for a feature with a single value in both windows.
- `plot_qq` drew both windows against a normal distribution with the y-axis clipped to [0, 1]; it is now a two-sample Q-Q plot. `plot_kde` failed on a constant feature; distribution plots failed for text class labels.
- Documentation: the dashboard guide described the six-tab layout used before the redesign.
- `plot_clustering_heatmap` showed changes within the threshold in red and drifted ones in green; cluster plots labelled the axes "Component 1/2" also for 2D data instead of using the feature names.
- Dashboard: after choosing a dataset other than the first, the next dataset choice was ignored and had to be made twice.
- `run_drift_detection` failed for `HDDM_A` and `HDDM_W` with `river` 0.27, which renamed the detectors to `HDDMA` and `HDDMW`; both spellings of `river` are supported.
- `BinaryErrorDriftDescriptor`: every descriptor created without a `ddm` argument used the same detector object, so descriptors influenced each other; each one now creates its own.
- Dashboard Drift Detection tab could not be used with the default model: since `MLPModel` standardizes its features, the tab reported that the model does not support online learning and stopped. The model is now built without the scaling step for test-then-train.
- Dashboard Data Comparison tab failed on Python 3.14: the class distribution figure of `visualize_data_stream` used a categorical axis, which Matplotlib cannot pickle there, and Streamlit pickles the figures it caches. `plot_class_distribution` now draws the bars at numeric positions with the same labels.
- Dashboard Decision Boundary tab kept the result of the previous windows when another "Before" or "After" window of the same length, or another dataset of the same shape, was selected.
- `stride.recurrence`: comparing windows with the `minimal_distance` measure replaced the stored prototypes with data frames, after which `plot_prototype_comparison` and `plot_window_detail` failed.
- `stride.recurrence` exported no plotting function, because its import list named two functions that do not exist.
- `stride.ConfigurationError` was missing from the top-level package, unlike the other exceptions.
- The decision boundary analysis reported every error of the SSNP projection as a missing `tensorflow`. Only a failed import is reported that way now; an error during training reaches the caller.
- Creating a `DecisionBoundaryDriftAnalyzer` imported TensorFlow and reseeded the global random generators of Python and NumPy even for data with two features. The explainer does both only when it trains a projection.
- The `model_params` dictionary passed to the decision boundary analysis was changed in place (`random_state` was written into it).
- Rules of disagreement with the same coverage were ordered by their area as text, so `9.5%` came before `12.3%`. They are ordered by the numbers.
- SHAP importance drew its samples from the global NumPy generator and gave different scores on every run; it uses `random_state`. LIME importance no longer reseeds the global generator.
- The legend of the boundary figure listed only the classes of the reference window.
- The figure of the predictive importance said "NN" for every classifier.
- The drift detection tab of the dashboard changed the stored drift descriptions while drawing: the end of every drift moved by `rate_calculation_sample_size` between the figure and the details, and again every time the page was redrawn. Figure, statistics and details now come from one `summarize_drifts` table and agree.
- "Avg Error Rate Change" of the same tab read the error rate at the start of a drift `rate_calculation_sample_size` positions too early, and from the end of the curve for a drift in the first samples.
- `notebooks/DDM.ipynb` kept its own copies of `generate_error_stream`, `run_drift_detection` and `visualization_and_correction`; it uses the library. Its comparison table summarised descriptions that an earlier cell had already corrected, which moved the end a second time.
- The scatter variant of `plot_feature_target_relationship` drew its jitter from the global NumPy generator: the figure differed on every call and the call changed the random state of the caller. It uses a generator of its own.
- Datasets ignored arguments they did not know, so a misspelt parameter had no effect and no message. Four notebooks passed `random_state=42` to generators whose seed is `random_seed`; they got the default seed, which happened to be 42.
- `SeaDriftDataset.generate(n_features=4)` printed a warning and returned two empty arrays; it raises `ConfigurationError`.
- `import stride.datasets` created two River dataset objects and discarded them.
- Dashboard: the dataset settings dialog generated the whole stream of a multi-window dataset (100 windows by default) only to read its column names; it generates one window.
- The feature importance guide showed the 0.4.0 class in one example, which no longer ran.
- Dashboard: the checkboxes "Get max value sample as peak" (Drift Detection) and "Fix Outlier Labels" (Prototype Analysis) shared the widget key `prototype_fix_outliers`, so changing one changed the other. The first has its own key now.
- Dashboard: the Local Analysis view of Prototype Analysis read the concept of a window from a variable that only the Global View defined.

## [0.4.0] - 2026-10-17

### Added
- **Core Visualization & Dependency Restructuring**:
    - Promoted `matplotlib` and `seaborn` to core `dependencies` in `pyproject.toml`, ensuring out-of-the-box stream visualization and feature distribution plotting upon `pip install stride-xai` without requiring optional extras (#29).
    - Introduced the `xai-full` optional dependency extra (`pip install "stride-xai[xai-full]"`) packaging all analytical engines (`shap`, `lime`, `pyclustering`, `hdbscan`, `umap-learn`, `tensorflow>=2.15.0`, `plotly`) for headless pipelines and automated notebooks without installing Streamlit web server dependencies (#29).
    - Refined the `vis` optional extra to focus exclusively on `plotly` for interactive web plotting (#29).
    - Updated minimal base installation guardrail tests in `tests/test_minimal_install_import.py` to assert native execution of stream visualizations in the core library (#29).
    - Updated installation guides across `README.md` and documentation with the tiered installation model (#29).

### Fixed
- **Plotting**:
    - Resolved multiclass colormap indexing by adopting `plt.get_cmap` for categorical stream visualizations (#28).

## [0.3.0] - 2026-10-16

### Added
- **ADWIN Drift Detection & Adaptive Characterization**:
    - `stride.drift.DualADWIN`: Dual-threshold ADWIN wrapper providing simultaneous warning ($\delta_{\text{warn}}$) and confirmed drift ($\delta_{\text{drift}}$) signals with Hoeffding confidence bounds and $O(\log W)$ memory.
    - Directional degradation filtering in `BinaryErrorDriftDescriptor` ensuring drift and warning alarms only fire upon performance deterioration.
    - Adaptive lookback window calibration bounded dynamically by ADWIN subwindow width ($W$).
    - Streamlit dashboard integration: added ADWIN to detector selection dropdown with dedicated confidence and window tuning widgets.
- **Documentation Infrastructure**:
    - Hosted documentation framework powered by Material for MkDocs (`mkdocs-material`), `mkdocstrings[python]`, and KaTeX math rendering (`pymdownx.arithmatex`).
    - Narrative documentation guides across all framework analytical layers: Getting Started, User Guide, and Theoretical Drift Taxonomy.
    - Autogenerated API reference manual covering all public subpackages (`stride.datasets`, `stride.drift`, `stride.models`, `stride.plotting`, `stride.xai.*`, and `stride.exceptions`).
    - GitHub Actions documentation workflow (`.github/workflows/docs.yml`) with automated strict PR build validation and continuous deployment to GitHub Pages.
- **Codebase Docstring Standardization**:
    - Systematic standardization across all public modules in `src/stride/` to Google style.
    - Dedicated parameter types in Python 3.10+ signatures and deduplicated docstrings.
    - Formal LaTeX mathematical formulations for statistical tests, loss functions, divergences, and clustering dynamics.
    - Ruff `D417` docstring quality gate and `convention = "google"`.
- **Deterministic AI Agent Documentation Standards**:
    - Codified rules in `.agents/rules/documentation_standards.md` governing all future agent-generated code.

### Changed
- **Documentation Refinement & Professionalization**:
    - Eliminated promotional tropes, conversational filler, and decorative emojis across the documentation suite.
    - Expanded user guides, mathematical derivations, and architecture overviews into publication-grade technical prose.
    - Enriched all API reference pages with module architectures, exported component matrices, and standard import workflows.

## [0.2.0] - 2026-10-07

### Added
- **Shaker Semi-Synthetic Concept Drift Protocol**:
    - Implemented the empirical dataset splicing protocol (*Shaker & Hüllermeier, Neurocomputing 2015*).
    - `stride.datasets.FeatureMatcher`: Statistical distribution alignment (Wasserstein distance with optimal bipartite assignment via Hungarian algorithm), exact column mapping, manual translation dictionary, shared PCA latent subspace projection, and feature scaling (`StandardScaler` / `MinMaxScaler`).
    - `stride.datasets.DriftBlender`: Deterministic stream blending supporting abrupt, gradual (Shaker sigmoidal Bernoulli trials), incremental (nearest-neighbor linear interpolation), and recurring (harmonic periodic oscillation) transition schedules.
    - `stride.datasets.SemiSyntheticDriftDataset`: Full `BaseDataset` compliance carrying ground-truth change-point timestamps, transition intervals, binary concept indicators, and statistical drifting feature diagnostics (KS test, Wasserstein distance).
    - Canonical UCI Wine Quality benchmark (Red $\to$ White wine) offline loader and generator (`load_wine_quality_drift`).
- **Interactive Streamlit Dataset Stitcher**:
    - Modal dialog `open_dataset_stitcher_modal()` allowing visual concept selection, feature mapping inspection, schedule tuning, interactive transition curve preview, and instant registry persistence.
    - Ground-truth change-point markers, shaded transition regions, and detector latency metrics in the Drift Detection tab.
    - Ground-truth drifting features banner in the Feature Importance Analysis tab.
- **Agentic Release Governance**:
    - Release management standards (`.agents/rules/release_standards.md`) and autonomous deployment skill (`.agents/skills/release-management/SKILL.md`).

## [0.1.0] - 2026-10-05

### Added
- **Core Package Architecture**: PyPA `src/stride/` modular package layout with PEP 621 metadata under `stride-xai`.
- **Synthetic Stream Generators**:
    - Rotating Hyperplane drift (`HyperplaneDriftDataset`).
    - SEA benchmark generator with abrupt shift (`SeaDriftDataset`).
    - Random Basis Function cluster movement (`RbfDriftDataset`).
    - Linear Weight Inversion drift (`LinearWeightInversionDriftDataset`).
    - Multi-window generators (Mixed, Sine, Plane, STAGGER, Random Tree).
    - Registry adapters for external and streaming datasets (`river`, CSV).
- **Sequential Drift Detection**:
    - Online drift monitoring and error characterization (`BinaryErrorDriftDescriptor`) leveraging River's Drift Detection Method (DDM).
- **Explainable AI (xAI) Modules**:
    - Supervised Decision Boundary Maps (SDBM) and Self-Supervised Neural Projection (SSNP) for 2D boundary shift forensics (`stride.xai.boundary`).
    - Feature importance attribution via model-agnostic SHAP and Permutation Feature Importance (`stride.xai.importance`).
    - Selective drift discriminator with conformal p-value thresholding and abstention for localized feature attribution.
    - X-means clustering dynamics and centroid tracking via Hungarian bipartite assignment (`stride.xai.clustering`).
    - Prototype-based recurring concept detection using ProTree and HDBSCAN density clustering (`stride.xai.recurrence`).
    - Non-parametric hypothesis testing (Kolmogorov-Smirnov, Anderson-Darling) and 1D Wasserstein distance tracking (`stride.xai.stats`).
- **Headless Visualization Pipeline**:
    - Plotting routines in `stride.plotting` returning `matplotlib.figure.Figure` without blocking execution.
- **Interactive Streamlit Dashboard**:
    - Multi-tab forensic application (`dashboard/app.py`) spanning Data, Model, and Explanation analytical layers.
    - Decoupled UI configuration schemas under `dashboard/config/`.
- **Package Release Engineering**:
    - Automated CI/CD release workflow using PyPI OpenID Connect (OIDC) Trusted Publishing (`.github/workflows/release.yml`).
    - Dynamic version extraction from `src/stride/__init__.py`.
    - PyPI discoverability metadata and navigation URLs.
