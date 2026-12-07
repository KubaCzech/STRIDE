# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Migration from 0.4.0

Version 1.0.0 moves every analyzer to one contract: the parameters go to the constructor, the data go to the method, and the method returns a result object. The old names have no aliases. This table grows as the analyzers are moved.

| 0.4.0 | Now |
| :--- | :--- |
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
| `plot_categorical_drift_map(ssnp_model, viz_tree, drift_leaf_ids, ...)` | Removed (see "Removed"); the rules are in `result["disagreement"]["disagreement_table"]` |
| `result["disagreement"]["drift_leaf_ids"]`, the table column `Leaf_ID` | `result["disagreement"]["rule_node_ids"]`, the column `Node_ID`: the tree node of each rule, which can be an inner node when several drift leaves merge |

### Changed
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
- `stride.xai.clustering.plot_clusters_by_class`: the before and after panels of a class share their axes, so a displacement of the class is visible directly instead of being hidden by two different scales; the new `classes` argument plots selected classes only.
- Dashboard Data Comparison tab: removed the relative change column of the descriptive statistics, which exploded for values near zero.
- Notebooks `DDM`, `common`, `data_drift_with_desc_stats` and `prototype_drift_analysis` import from `stride` instead of the removed `src` layout.
- **Python 3.11 is the minimum** (breaking). Python 3.10 reached its end of life in October 2026, and `river` 0.23 publishes no wheels for it, so installing on 3.10 needed a Rust compiler. Supported versions: 3.11 to 3.14.
- **NumPy 2 is required** (breaking): `numpy>=2.0` replaces `numpy<2.0`. The old limit excluded Python 3.13 and 3.14, kept `river` at 0.23 and `pandas` at 2.3, and crashed with the newest TensorFlow. The extras require `tensorflow>=2.18`, the first release that supports NumPy 2.
- Development: the tests run with `pytest` (`pip install -e ".[dev]"` installs it with `pytest-cov`); CI runs on every branch, on Python 3.11 to 3.14, and once without optional dependencies.
- Packaging: the licence is declared as the SPDX expression `MIT`, and `THIRD_PARTY_NOTICES.md` is shipped in the wheel and the source distribution next to `LICENSE`.
- **Datasets**: multi-window datasets use string feature names (`x0, x1, ...`) instead of integer column names.
- **Decision Boundary Analysis** (`DecisionBoundaryDriftAnalyzer`): the SSNP projection is trained on the before and after windows together instead of the before window alone; both maps still share one projection. On Linear Weight Inversion the post-drift map now matches the post-drift classifier on 92% of points instead of 52%, and the boundary rotation becomes visible. On SEA the post-drift match rises from 91% to 97%; on Random Tree it falls from 96–97% to 75–79%; RBF is unchanged and Hyperplane (2 features, no SSNP) is unaffected.
- **Disagreement rules** (`compute_disagreement_analysis`) follow DeltaXplainer (Rida et al., 2023): the rule tree is trained on the real points of both windows instead of the decoded map grid, is unweighted with no depth limit and only a minimum leaf size (`min_samples_leaf=0.025`), and its leaves where most points disagree are the drift regions, instead of the leaves whose disagreement is above the overall rate. A subtree whose leaves all predict disagreement is one rule, so one region is no longer cut into several rules (on the dashboard defaults: Hyperplane 11 leaves → 7 rules, Linear Weight Inversion 13 → 11, Random Tree 7 → 1). Every rule is a conjunction of intervals on the original features, and **Drift Conf.** is the real disagreement share inside it. On SEA the grid-trained tree split on the noise feature `X3`. Held-out precision / recall of the rules: Hyperplane 89% / 98%, Linear Weight Inversion 60% / 56%, SEA 64% / 29%, Random Tree 98% / 100%, RBF 100% / 100%; single-feature intervals describe a drift that tilts the boundary across many features only roughly. The rules no longer depend on the SSNP projection. `drift_rate` is measured on both windows.

### Added
- **Core contracts for the analyzers** (first step of the unified API for 1.0.0):
    - `stride.base`: `DriftAnalyzer` (name, layers, and parameters as in scikit-learn: `get_params`, `set_params`, `clone`, `default_params`), one base class per shape of input (`WindowPairAnalyzer`, `StreamAnalyzer`, `WindowSequenceAnalyzer`) and one mixin per layer (`DataLayerMixin` with `detect`, `ModelLayerMixin` with `drift_detected`, `warning_detected` and `describe`, `ExplanationLayerMixin` with `explain`).
    - `stride.results`: `DetectionResult` (decision, strength, p-value and one evidence table with the columns class, feature, measure, value, flagged) and `Explanation` (named tables, figures drawn on request with `plot`); both convert to a data frame with `to_frame()`.
    - `stride.validation`: `check_window_pair`, `check_window_sequence`, `check_features`, `check_labels`, `check_option` and `check_in_range`. Inputs may be data frames, arrays or lists and are never changed.
    - `stride.exceptions.DataValidationError` for inputs with wrong content (text features, missing values, different feature names in the two windows).
- `DualADWIN` follows the new contracts: `process(stream)` returns the positions of the detections, `reset()` starts anew, `describe()` returns the last detection, `n_seen_` counts the observations, and the parameters are available through `get_params`/`set_params`. `update`, `drift_detected`, `warning_detected`, `width` and `estimation` behave as before.
- `stride.xai.stats`: `class_statistics` (table of the class-wise statistics of both windows), `relative_change` and `binned_divergences` (Jensen-Shannon and Kullback-Leibler divergences that do not depend on the sample size); the subpackage defines `__all__`.
- `THIRD_PARTY_NOTICES.md`: origin, licence and changes of the adapted third-party code (`ssnp.py`, the `protree` copy).
- Cluster detector: a permutation test of the drift strength (`n_permutations`, `permutation_alpha`; p-value and permutation strengths in the result), `alpha` (optional size-aware significance tests), `xmeans_repeat`, `novelty_quantile` and `n_jobs` (parallel permutations).
- `ClusterDriftDetector.explain`: the description of the cluster changes without the permutation test, as an `Explanation` with the tables `clusters`, `evidence`, `centroids` and `criteria` and the figures `changes`, `clusters`, `centroids` and `feature_shifts`. `detect` fills the same explanation as `explanation_`.
- `stride.xai.clustering.cluster_statistics`: mean, median and standard deviation per cluster and feature in both windows, and their change, as one table.
- `stride.xai.clustering.__all__` lists the plotting functions.
- `compute_disagreement_analysis` returns `fidelity` (held-out precision, recall and accuracy; number of rules, mean length, mean coverage) and accepts `min_samples_leaf`, `test_size` and `random_state`; the rule table gains a **Length** column. The dashboard shows the fidelity and says when the disagreement is too scattered for rules.
- `stride.xai.clustering`: `assign_to_reference`, `calculate_shift_significance`, `bic_score`; `run_xmeans(repeat=...)` keeps the run with the best BIC.
- Dashboard clustering tab, focused on explaining the change instead of deciding whether drift occurred: a table of changes per cluster (disappeared, appeared, moved, statistics changed, wider/narrower, grew/shrank; sizes and share of the class; key features in standard deviations), the class-wise cluster plots, centroid shifts and a feature × cluster heatmap shown together, and detailed tables in expanders. Detector settings (cluster range, matching mode, per-cluster significance tests); the permutation check is hidden behind `SHOW_PERMUTATION_CHECK`; results cached per pair of windows.
- Summary plots for comparing many detections and for streams with known change points, used in `notebooks/insects_drift_analysis.ipynb`:
    - `stride.plotting`: `plot_class_share_over_time` (stacked class shares along the stream) and `plot_feature_over_time` (class-wise mean of a feature along the stream with segment means).
    - `stride.xai.stats`: `plot_statistic_shift_heatmap` (class × feature relative change of a descriptive statistic) and `plot_test_heatmap` (class × feature test statistic with the drifting pairs marked).
    - `stride.xai.clustering`: `plot_permutation_tests` (observed drift strength against the permutation distribution), `plot_cluster_fate` (tracked, disappeared and appeared clusters) and `plot_cluster_changes_by_class` (both windows per class with centroid shifts and cluster fates).
- `stride.xai.clustering.plot_feature_shift_heatmap`: signed change of a per-cluster statistic for every feature and cluster, with changes beyond the threshold outlined.
- Dashboard Statistical Tests tab: Kolmogorov-Smirnov, Anderson-Darling, Wasserstein and Jensen-Shannon per feature and class with configurable significance level and thresholds, the share of flagged pairs per test, and a feature table with highlighted flags. The tab explains which features changed; it does not report a drift decision.

### Removed
- **The categorical drift map** (breaking): `plot_categorical_drift_map` and the map in the dashboard's Decision Boundary tab. The map painted each rule through the SSNP decoder, which reaches only a 2D sheet of the feature space, so rules that hold real points could be missing from it and the painted regions did not match the two decision maps. The rules are shown as a table next to the decision maps. `compute_disagreement_analysis` drops `X_grid_high_scaled`, and the rule table drops **Visual Area**.
- **`StatisticalTestType.Spearman` and the parameter `spearman_thr`** (breaking). The option correlated the samples of the two windows paired by their position, which has no meaning for two independent windows, and it truncated the longer window.
- The `features` argument of the descriptive statistics detector; pass the columns to compare instead.
- `stride.xai.clustering`: `compute_desc_stats_for_clusters` and `compare_desc_stats_for_clusters` (replaced by `cluster_statistics`), the unused `show` argument of `plot_clustering_heatmap`, and the helpers of `stride.xai.clustering.statistics` that only the detector used (`assess_statistics_shifts`, `calculate_centroid_shifts`, `calculate_avg_distances`, `calculate_avg_distance_from_centroid`).
- **Imports from the layout before 0.4.0** (breaking): the `src` and `DDM` compatibility packages and the aliases `stride.DDM`, `stride.clustering`, `stride.decision_boundary`, `stride.feature_importance`, `stride.recurrence` and `stride.descriptive_statistics`. Use `stride.drift`, `stride.xai.clustering`, `stride.xai.boundary`, `stride.xai.importance`, `stride.xai.recurrence` and `stride.xai.stats`.
- `stride.xai.recurrence.visualisation` (alias of `stride.xai.recurrence.visualization`).
- `RandomRBFDriftDataset` and `CSVDataset`, which were no longer registered in `DATASETS` (`RBFDriftDataset` and imported CSV datasets replace them), and `stride.xai.recurrence.visualization.show_distance_median`.
- `requirements.txt`: `pyproject.toml` is the only place where dependencies are declared. Install with `pip install -e ".[all]"`, or `uv sync --extra all` for the locked versions.
- The `drift` extra (`river` is a core dependency). `icecream` is no longer installed by the `dashboard` and `all` extras, and `ruff` only by `dev`.

### Fixed
- Descriptive statistics detector (found in the INSECTS analysis):
    - only increases of a statistic were flagged; a decrease now counts like an increase (the absolute relative change is compared with `thr`);
    - a statistic signalled drift as soon as a single (class, feature) pair was flagged, so with many classes and features the detector always reported drift; it now needs more than `drift_thr` of the pairs;
    - the relative change was divided by `|before + 1e-10|`, which gave a meaningless large number for a statistic of exactly 0; it is now 0 for an unchanged value and infinite otherwise;
    - classes missing from one window were compared against a statistic of 0.
- Statistical tests detector (found in the INSECTS analysis): the histogram estimates of the Jensen-Shannon and Kullback-Leibler divergences grew as the windows shrank (two samples of 100 values from one distribution gave a Jensen-Shannon divergence of 0.08 on 30 bins, above the threshold of 0.05, and Kullback-Leibler flagged most unchanged pairs). `binned_divergences` limits the number of bins by the sample size, bins both samples on their common range, adds half a count to every bin and subtracts the value expected without a change.
- `import stride` failed after `pip install stride-xai` without extras: `plotly` was imported unconditionally by `stride.drift` and `stride.xai.recurrence.visualization`, and `typing-extensions`, which `river` imports, was not declared. `visualization_and_correction` and `plot_cluster_timeline` now raise `OptionalDependencyError` when `plotly` is missing.
- `pip install "stride-xai[deeplearning]"` selected TensorFlow 2.22, which needs NumPy 2 and crashed in `SSNP.fit` with the `numpy<2.0` that the package required; the package now requires NumPy 2.
- `plot_boxplot` required the `show_` argument although its documentation gave `PlotOptions.Median` as the default.
- `plot_violin` required the `show_` argument although its documentation gave `PlotOptions.Median` as the default, and rejected `PlotOptions.Both`.
- Statistical tests detector: a class with a single sample per window made the Anderson-Darling test fail or return `nan` with a warning; such a pair now has a missing value and does not take part in the decision.
- `run_xmeans` was not reproducible for a given `random_state` and changed the global `random` state (#31).
- Cluster labels were mixed up between classes when class labels were not sorted in set order (e.g. text labels), and the detector crashed on classes missing from a window or smaller than `k_init` (#32).
- Dashboard clustering tab: the "average distance to center change" table and the per-class contribution table (3+ classes) raised errors; the centroid-shift plot failed with more than 20 clusters; class-wise plots failed for text labels.
- Feature Importance tab failed with LIME on RBF, Mixed and SEA multi-window datasets (integer feature names).
- Prototype Analysis failed on NumPy 2.4 (`np.in1d` removed).
- `stride.xai.boundary` did not export `visualize_decision_boundary`.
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
- `stride.xai.recurrence`: comparing windows with the `minimal_distance` measure replaced the stored prototypes with data frames, after which `plot_prototype_comparison` and `plot_window_detail` failed.
- `stride.xai.recurrence` exported no plotting function, because its import list named two functions that do not exist.
- `stride.ConfigurationError` was missing from the top-level package, unlike the other exceptions.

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
    - Release management standards ([`.agents/rules/release_standards.md`](.agents/rules/release_standards.md)) and autonomous deployment skill ([`.agents/skills/release-management/SKILL.md`](.agents/skills/release-management/SKILL.md)).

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
