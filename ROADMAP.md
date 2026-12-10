# Roadmap to the SoftwareX submission

Plan for bringing STRIDE to publication quality. The package has two uses that every stage must keep working: a **framework** that is imported and used in code, and the **base of the GUI** (the Streamlit dashboard).

Baseline: version 0.4.0, commit `77400da` (2026-12-08).

## Status

| # | Stage | Status |
| :-- | :--- | :--- |
| 0 | Decisions and API inventory | done |
| 1 | Repository cleanup | done |
| 2 | Test and CI safety net | done |
| 3 | Unified public API | done on the branches `refactor/stage-3-*`; the points left for the owner are under [Open findings](#open-findings) |
| 4 | Dashboard as a thin client | done on `refactor/stage-4-dashboard-package` and `refactor/stage-4-thin-tabs` (local branches, to be merged in this order after the stage 3 branches) |
| 5 | Quality tooling | done on `refactor/stage-5-quality-tooling` (local branch, to be merged after the stage 4 branches) |
| 6 | Documentation, README and images | done on `refactor/stage-6-docs` (local branch, to be merged after the stage 5 branch); two decisions are left for the owner: the agent instructions and the notebooks |
| 7 | Release 1.0.0 | not started |
| 8 | Paper materials | not started |

The order matters: tests come before the refactoring they protect, the API is settled before the dashboard and the documentation are rebuilt on it, and the documentation is written once, at the end.

## Workflow

- One branch per task, created from an up-to-date `main`: `git checkout main && git pull && git checkout -b refactor/stage-<n>-<short-name>`.
- Every branch of this roadmap is named `refactor/stage-<n>-<short-name>`, so the whole effort is easy to find and sorts by stage. The commit messages keep the Conventional Commits type that fits the change (`chore`, `test`, `ci`, `docs`, `refactor`, `fix`).
- No pull requests. The repository owner merges with a merge commit: `git merge --no-ff <branch>`, then `git push origin main`.
- A branch is ready to merge when CI is green on it: push the branch (`git push -u origin <branch>`), wait for the run, then merge. CI runs on every push to every branch (since stage 2). The same checks, locally:
    - `ruff check .`
    - `ruff format --check .`
    - `pytest --cov`
    - `mkdocs build --strict`
- Every stage ends with `main` green, the changelog updated and the status table above updated.

## Stage 0 — Decisions and API inventory

**Goal.** Decide what the refactoring may break and what the paper will describe, before any code changes.

- [x] Inventory of the public API: `API_INVENTORY.md`. It was the working list of stage 3 and was deleted when the stage ended (it is in the git history up to the branch `refactor/stage-3-layout`); what it left open is listed under [Open findings](#open-findings) in stage 3.
- [x] Decision on backward compatibility.
- [x] Decision on the place of the dashboard.
- [x] Requirements of the journal, from the official article template.
- [x] Scope of the paper (confirmed 2026-12-08).
- [x] Origin and licence of the third-party code.
- [x] Copyright line of `LICENSE`.

### Decision 1: version 1.0.0 breaks compatibility with 0.4.0, once and without a deprecation layer

- The layout before 0.4.0 is already broken inside the repository: four tracked notebooks and one test still import from `src.*` and `DDM`.
- The compatibility aliases in `stride/__init__.py` (`DDM`, `clustering`, `decision_boundary`, ...) are used by nothing in the dashboard, the tests or the documentation.
- A deprecation layer would have to map three different detector contracts onto the new one, which is about as much work as the refactoring itself.
- Version 0.4.0 stays on PyPI for anyone who depends on it. The changelog of 1.0.0 gets a migration table (old name, new name).
- Not checked: download statistics of the package. If there are known external users, tell them before the release.

### Decision 2: the dashboard moves into the package as `stride.dashboard`

- Today the dashboard cannot be installed: the wheel contains only `stride`, and the GUI starts with `streamlit run dashboard/app.py` from a clone.
- One package means one version, one release and one repository, which is also what the journal archives.
- Installation becomes `pip install stride-xai[dashboard]`, and one console command starts the GUI.
- Its dependencies stay optional, so the framework installs without Streamlit and TensorFlow.
- Consequence: uploaded datasets can no longer be stored in `data/imported_datasets` relative to the working directory; the location becomes a user data directory that can be configured.

### Decision 3: no submodules; `protree` becomes a dependency if the published version passes the tests, `ssnp.py` stays as one attributed file

Both are third-party code (confirmed by the team). A git submodule was considered and is not recommended:

- A submodule holds the upstream code unchanged, and both copies were changed: every import in the `protree` copy points at `stride.*`, and `ssnp.py` grew from 148 to 252 lines. A submodule would need a fork of each upstream.
- The wheel and the journal's fork must contain the code. A submodule is a pointer to another repository, so the archived repository would be incomplete, and every build and CI job would have to check it out.
- It does not change the licence question: the wheel would redistribute the code either way.

What the comparison with upstream shows:

| Code | Upstream | Licence | Difference from upstream |
| :--- | :--- | :--- | :--- |
| `xai/recurrence/protree/`, `datasets/protree_data/` (2588 lines) | `protree` 0.1.2 on PyPI, `jkarolczak/protree` | no `LICENSE` file; the package metadata declares MIT | 17 of 22 files identical after normalising the import paths; 37 logical lines differ in the other five |
| `xai/boundary/ssnp.py` | `mespadoto/ssnp`, one file, not a package | MIT | adapted: optional TensorFlow import and STRIDE exceptions |

Plan (revised 2026-12-08: the author of `protree` is not asked for a new release now, to save time):

- **`protree`: try the published version 0.1.2 as a dependency** in stage 3, once the stage 2 tests of the recurring-concept analysis exist. Deleting the copy removes 2588 lines from STRIDE: 85 of its 204 public names, 33 of the 36 unreferenced names and 72 of the 102 names without a docstring. STRIDE then no longer redistributes the code.
- What the published version costs, because the five changed files are fixes that upstream does not have:
    - it imports `icecream` without declaring it, so STRIDE has to keep `icecream` as a dependency;
    - it calls `np.in1d`, removed in NumPy 2.4. Since stage 2 STRIDE requires `numpy>=2.0` without an upper limit and `pip` installs 2.4 or newer, so the published version would force `numpy<2.4` on the whole package. This makes the fallback below the likely outcome;
    - the other differences (two bare `except` clauses, `click` not optional, one missing import of a type name) are not expected to matter; the stage 2 tests decide.
- **Fallback: keep the copy**, with a notice naming the origin and the version, if the tests fail with the published package.
- **`ssnp.py`: keep the single file**, with the upstream copyright notice and MIT licence text in the repository and a list of the changes in the file header.

### Layers

Confirmed by the team as the structure of the project and of the paper:

| Layer | Question it answers | Methods | Input |
| :--- | :--- | :--- | :--- |
| Data | did the data change? | descriptive statistics, statistical tests | two windows, no model |
| Model | does the error rate rise over time? | DDM, ADWIN, error-rate descriptor | a stream |
| Explanation | what changed for the classifier? | decision boundary, feature importance, recurring concepts | two windows (or a sequence of windows) and a model |

Clustering belongs to both the data and the explanation layer: it decides on drift without a model and it describes what changed.

The recurring-concept analysis (prototypes selected by A-PETE, window distances, HDBSCAN) stays in the explanation layer, as in the README: it needs a trained model and it works on a sequence of windows, not on the error rate. A-PETE therefore moves out of the model row above.

### Requirements of the journal

From the SoftwareX article template, version 6 (March 2026). The Guide for Authors could not be read automatically; the list of pre-approved licences and the software sharing criteria still have to be read there.

- The main text (sections 1–5) has at most **4000 words** and six pages, not counting metadata, tables, figures and references. The word limit has priority over the page count.
- At most **six figures**.
- Abstract of about 100 words, at most six keywords.
- Five mandatory sections: Motivation and significance; Software description (architecture, functionalities, optional code snippets); Illustrative examples; Impact; Conclusions. The template calls **Impact** the main section, weighted accordingly by the reviewers.
- A **GitHub repository is mandatory**; it is forked to the journal's repository on publication.
- The repository must contain a well-documented `README.md` and a licence file, which the template names `Licence.txt`. The paper is returned if either is missing.
- Supporting information belongs in the README, not in the paper.
- Code metadata table:

| Nr | Field | Value today |
| :-- | :--- | :--- |
| C1 | Current code version | 0.4.0 (1.0.0 at submission) |
| C2 | Permanent link to the repository used for this version | GitHub repository; a tagged release |
| C3 | Legal code licence | MIT |
| C4 | Code versioning system | git |
| C5 | Languages, tools and services | Python; to be listed |
| C6 | Compilation requirements, operating environments and dependencies | Python 3.11–3.14; to be listed |
| C7 | Link to developer documentation | documentation site |
| C8 | Support email | to be decided |

- Optional: one video (MP4, at most 150 MB) shown next to the article.

### Scope of the paper

Confirmed by the team.

- STRIDE is presented as one pipeline in three layers (data, model, explanation) with two front ends: the Python API and the dashboard.
- One illustrative example passes through all three layers on a single stream, within the six figures.
- State of the code per layer, as the starting point (details in the inventory):

| Layer | Subpackages | State |
| :--- | :--- | :--- |
| Data | `xai.stats`, `xai.clustering` | best tested and documented; analysed on the INSECTS streams |
| Model | `drift`, `models` | small and tested; one 670-line module to split |
| Explanation | `xai.boundary`, `xai.importance` | tested; return plain dictionaries |
| Recurring concepts | `xai.recurrence` | 70 public names, 53 of them in the `protree` copy; 49 without a docstring; one test file |
| Data generation | `datasets` | 61 public names, 32 of them in the `protree` copy; 48 without a docstring; 21 never referenced |

### Answers of the team (2026-12-08)

1. Scope of the paper: accepted.
2. `protree` and `ssnp` are third-party code: see decision 3.
3. Copyright line of `LICENSE`: corrected to the four authors of the package metadata.
4. Evidence for the Impact section: collected at the end (stage 8); the project is young and has no usage numbers yet.

## Stage 1 — Repository cleanup

**Goal.** One package, one source of dependencies, no leftovers of the old layout.

Branch: `refactor/stage-1-repo-cleanup`

- [x] Remove `src/DDM/` (640 lines duplicating `src/stride/drift/binary_descriptor.py`) and point `tests/test_adwin.py` at `stride.drift`.
- [x] Remove `src/__init__.py` and the empty legacy directories under `src/`.
- [x] Remove the alias module `src/stride/xai/recurrence/visualisation.py`.
- [x] Remove the compatibility aliases in `src/stride/__init__.py` (decision 1).
- [x] Notebooks that imported from `src.*` (`DDM.ipynb`, `common.ipynb`, `data_drift_with_desc_stats.ipynb`, `prototype_drift_analysis.ipynb`): imports ported to `stride`; all four run from top to bottom on the current API. Their stored outputs were left as they were.
- [x] Delete the code that nothing references. Removed: `RandomRBFDriftDataset` and `CSVDataset` (both unregistered since the semi-synthetic engine was added) with their dashboard schemas, and `show_distance_median`. `ImportedCSVDataset` stays: the inventory listed it by mistake, `load_datasets` builds it for every imported dataset. The `protree` copies were left alone (decision 3).
- [x] Third-party notices: `THIRD_PARTY_NOTICES.md` (origin, licence, list of changes), a header in `ssnp.py` and in both `protree` packages; the file is shipped in the wheel and the sdist.
- [x] Single source of dependencies: `requirements.txt` is deleted (owner's decision). `pyproject.toml` declares the dependencies, `uv.lock` locks them, CI installs `.[dashboard,dev]`, and the installation instructions use the extras. Streamlit Community Cloud takes the first dependency file it finds, and `uv.lock` comes before `requirements.txt`, so the file was not what a deployment from this repository reads.
- [x] Fix the extras: the `drift` extra is gone, `ruff` is only in `dev`, `icecream` (used nowhere) is no longer installed, and the extras no longer repeat core dependencies.
- [x] `scripts/datasets_generator.py` deleted (a standalone prototype from November 2025 that nothing used). `benchmarks/` is untracked and belongs to the branch `feat/benchmark-harness`, so it is not part of this stage. The remaining notebooks stay until stage 6, where they become tutorials or are removed.
- Moved to stage 6 (owner's decision): whether the agent instructions (`AGENTS.md`, `CLAUDE.md`, `.agents/`, `docs/developer/agent-standards.md`) stay in the published repository.

**Done when** `pip install stride-xai` and `pip install -e .[all]` in a clean environment install and import, and nothing imports from outside `stride`.

**Result.** Both installations were tried in new Python 3.12 environments; all 81 modules import in each. The trial found three defects that 0.4.0 on PyPI also has, all fixed in this stage:

- `import stride` failed without extras, because `plotly` was imported unconditionally in two modules and `typing-extensions` (imported by `river` 0.23) was not declared. The existing test for the minimal installation could not see this: it patched `sys.modules` after `stride` was already imported. A new test imports every module in a fresh interpreter.
- With all extras `pip` selected TensorFlow 2.22, which is built against NumPy 2; with the required `numpy<2.0` the process crashed in `SSNP.fit`. The extras now require `tensorflow<2.22`. TensorFlow 2.21 with NumPy 1.26.4 was checked.
- `plot_boxplot` required `show_`, although its documentation gave a default.

**Python 3.11 is the minimum** (owner's decision, to keep `river` 0.23). `river` 0.23 has wheels for Python 3.11 to 3.13 but none for 3.10, where `pip` builds it from source and needs a Rust compiler; Python 3.10 reached its end of life in October 2026. Checked in new environments: Python 3.11 and 3.12 with `river` 0.23.0, TensorFlow 2.21 and NumPy 1.26.4 pass the 145 tests and an `SSNP` fit. `pyproject.toml`, the three workflows, the lock file and the installation instructions were updated.

**Carried over.**

- Stage 2: the pin `numpy<2.0` now limits TensorFlow; test the package with NumPy 2 and lift the pin if the suite passes.
- Stage 6: `docs/changelog.md` is a copy of `CHANGELOG.md` that was last updated for 0.3.0; include the root file instead of copying it.

## Stage 2 — Test and CI safety net

**Goal.** Refactoring in stages 3 and 4 cannot silently change behaviour.

Branches: `refactor/stage-2-ci-matrix`, `refactor/stage-2-tests`

- [x] Run the tests with `pytest` and measure coverage; the baseline per subpackage is in the table below.
- [x] CI matrix for Python 3.11, 3.12, 3.13 and 3.14.
- [x] CI job for the minimal installation: a regular `pip install .` without extras, a check that no optional package is present, then the test suite (107 tests run, 30 skip).
- [x] `numpy<2.0` is replaced by `numpy>=2.0`, and the limit `tensorflow<2.22` from stage 1 is gone (`tensorflow>=2.18`). Checked with NumPy 2.4 and 2.5, `pandas` 3.1, `river` 0.27 and TensorFlow 2.22: the test suite, an `SSNP` fit, all nine notebooks and the dashboard on three datasets.
- [x] CI runs on pushes to every branch; a new push cancels the run of the previous one on the same branch.
- [x] GitHub Actions versions: `checkout@v7` and `setup-python@v7` in the three workflows. The artifact and Pages actions of `docs.yml` and `release.yml` were left as they are, because the release workflow cannot be tried before a release; see stage 7.
- [x] Coverage threshold in CI: `fail_under = 60` in `pyproject.toml` at first (measured 61.2 %), raised to 78 after the characterisation tests (measured 80.2 % on Python 3.12 and 80.0 % on 3.14).
- [x] Characterisation tests for the modules with the least coverage: `xai/recurrence`, `xai/importance`, `drift`, `xai/boundary`, `models` and `common`, plus the base classes, the exceptions and the datasets read from a registry. They use small seeded data with a known change, assert exact values where only STRIDE decides and ranges where a detector of `river` or a trained model decides. The suite grew from 145 to 305 tests; without optional dependencies 232 run and 52 skip.
- [x] Smoke test of the dashboard (`tests/test_dashboard_smoke.py`): the real `dashboard/app.py` runs on a stream of 2400 samples registered for the test, every one of the eight tabs renders without an exception or error, and the two tabs that compute on a button (Drift Detection, Prototype Analysis) are clicked through. It takes about a minute.
- [x] Raise `fail_under` to the level reached by the new tests.

**Done when** CI is green on every supported Python version and every public class has at least one test that runs it end to end. The second condition holds for the classes of STRIDE with one exception, `RiverDataset.generate`, which downloads its data; the classes of the `protree` copies are tested only where STRIDE uses them.

**Coverage** (statements; "before" is the baseline of the 145 tests at the start of the stage, "after" is measured with the 305 tests on Python 3.12; the total is 80.0 % on 3.14):

| Subpackage | Statements | Before | After |
| :--- | ---: | ---: | ---: |
| `stride.common` | 101 | 79.2 % | 100.0 % |
| `stride.xai.recurrence` | 469 | 13.9 % | 96.6 % |
| `stride.xai.clustering` | 814 | 96.2 % | 96.6 % |
| `stride.drift` | 351 | 61.2 % | 96.0 % |
| `stride.xai.boundary` | 467 | 61.9 % | 94.6 % |
| `stride.models` | 98 | 73.5 % | 92.9 % |
| `stride.xai.stats` | 454 | 85.9 % | 90.3 % |
| `stride.datasets` | 1105 | 83.1 % | 89.7 % |
| `stride.xai.importance` | 380 | 56.6 % | 88.7 % |
| `stride.plotting` | 253 | 87.2 % | 94.1 % |
| `stride.datasets.protree_data` (copy) | 634 | 44.5 % | 44.5 % |
| `stride.xai.recurrence.protree` (copy) | 885 | 16.0 % | 39.1 % |
| **`stride`, all** | **6041** | **61.2 %** | **80.2 %** |
| `stride` without the `protree` copies | 4522 | 72.4 % | 93.2 % |
| `dashboard` (not in the package yet) | 2212 | 11.8 % | 68.1 % |

**Found on the way.**

- One test depended on a single borderline detection: the Wine benchmark with 250 samples per concept gave one DDM detection, which disappeared with `river` 0.27 because its Naive Bayes classifier predicts two of 500 samples differently. The detector itself behaves the same in both versions. The test now uses 500 samples per concept and checks where the detection falls.
- The three dashboard test modules stopped the whole run when Streamlit was missing; they now skip.
- The new tests found eight defects, all fixed on the branch of the tests:
    - `run_drift_detection` failed for `HDDM_A` and `HDDM_W` with `river` 0.27, which renamed the two detectors.
    - Every `BinaryErrorDriftDescriptor` created without a detector shared one detector object (a default argument evaluated once).
    - The Drift Detection tab of the dashboard could not be used with the default model since `MLPModel` standardizes its features: a pipeline has no `partial_fit`, and the tab stopped with the advice to select the model that was already selected.
    - The Data Comparison tab failed on Python 3.14, where a Matplotlib figure with a categorical axis cannot be pickled for Streamlit's cache; only the run on 3.14 showed it, which is what the matrix is for.
    - The Decision Boundary tab kept the result of the previous windows when another window of the same length was selected, because its cache was keyed on the shape of the data.
    - The `minimal_distance` measure replaced the stored prototypes with data frames, after which two prototype plots failed.
    - `stride.xai.recurrence` exported no plotting function, and `stride.ConfigurationError` was missing from the top-level package.
- `tests/conftest.py` sets the `Agg` backend of Matplotlib for every test. On macOS the smoke test failed or passed depending on which test module imported Matplotlib first.
- Behaviour that looks wrong but belongs to the redesign of stage 3 was recorded and not changed; the list was finding 12 of the inventory; what is still open is listed under [Open findings](#open-findings) in stage 3.

## Stage 3 — Unified public API

**Goal.** A user learns one contract and can use every method. Classes where there is state, functions where there is none.

Branches: `refactor/stage-3-<topic>`, one per bullet group. Done so far: `refactor/stage-3-core`, `refactor/stage-3-data-layer`, `refactor/stage-3-clustering`, `refactor/stage-3-explainers`, `refactor/stage-3-error-rate`, `refactor/stage-3-recurrence`, `refactor/stage-3-plotting`, `refactor/stage-3-datasets`, `refactor/stage-3-layout`.

- [x] Implement the class hierarchy described under "Class hierarchy" below. Today the entry methods are `detect(stat_type, thr)`, `detect(test_type)`, `detect()`, `analyze(...)` and two `compute_*` methods, returning `tuple[bool, dict]`, `bool` or `dict[str, Any]`.
    - [x] The contracts: `stride.base` (`DriftAnalyzer`, the three input shapes, the three layer mixins), `stride.results` (`DetectionResult`, `DriftDescription`, `Explanation`) and `stride.validation`.
    - [x] `DualADWIN` (model layer, stream). It was moved first because nothing in its behaviour had to change.
    - [x] `DescriptiveStatisticsDetector` and `StatisticalTestsDetector` (data layer, window pair; formerly `DescriptiveStatisticsDriftDetector` and `StatisticalTestsDriftDetector`), together with the detector issues listed below. Their plots, the two dashboard tabs, the documentation and the four notebooks use the new API.
    - [x] `ClusterDriftDetector` (data and explanation layers; formerly `ClusterBasedDriftDetector`). `detect` returns a `DetectionResult`, `explain` an `Explanation` without the permutation test. The method did not change: 85 recorded comparisons give the same decisions, strengths, p-values, cluster IDs and flags. The dashboard tab, the documentation and three notebooks use the new API.
    - [x] `DecisionBoundaryExplainer` and `FeatureImportanceExplainer` (explanation layer; formerly `DecisionBoundaryDriftAnalyzer` and `FeatureImportanceDriftAnalyzer`). `explain` returns an `Explanation`; the classifier is an unfitted instance that is copied for every fit. The methods did not change: 56 recorded analyses give the same grids, rules, drift loci and importance scores. The localization of the drift locus became two functions (`confidence_locus`, `conformal_locus`). The two dashboard tabs, the documentation and the notebook use the new API.
    - [x] `ErrorRateDriftDescriptor` (model layer, stream; formerly `BinaryErrorDriftDescriptor`). The detector is a template that is copied at every reset; `describe` and `describe_all` replace the loop with `post_process_drift_ends`; the onset and end estimates are functions; the table and the figure of the drifts are separate and change nothing. The method did not change: 1057 recorded comparisons give the same descriptions and flags. The dashboard tab, the documentation and two notebooks use the new API.
    - [x] `RecurringConceptAnalyzer` (explanation layer, window sequence): one call for the steps that the dashboard and the notebook repeated by hand (windows, prototypes, distances, clusters). The steps stay public functions. The method did not change: 248 recorded comparisons give the same prototypes, distances, concepts and drift windows.
- [x] Decide whether the package layout follows the layers (for example `stride.data`, `stride.model`, `stride.explain` instead of `xai.stats`, `drift`, `xai.boundary`, ...). Version 1.0.0 is the one moment to rename. Decided by the owner: by method, without `xai`. Done: `stride.stats`, `stride.clustering`, `stride.boundary`, `stride.importance` and `stride.recurrence` next to `stride.drift`; `stride.xai` is removed without an alias.
- [x] Try the published `protree` as a dependency in place of the copy (decision 3). Result: the copy stays. `protree` 0.1.2 (the newest release, November 2025) installs next to NumPy 2.4 and 2.5 because it declares no version limits, but its prototype selection calls `np.in1d`, which NumPy 2.4 removed, and it has the defect in `_l2_distance_matrix` that stage 2 fixed in the copy. `THIRD_PARTY_NOTICES.md` lists the seven changes of the copy; if the author releases a fixed version, the copy can be replaced by the dependency without touching the public API.
- [x] Result objects (dataclasses) instead of nested dictionaries under different names (`stat_shifts`, `drift_details`, `drift_flag`, `drift_flags`), with a conversion to a data frame. `ClusterBasedDriftDetector` alone exposed 44 public attributes. Done for the two statistics detectors, the cluster detector and the decision boundary and feature importance explainers (`DecisionMap`, `DisagreementAnalysis`, `ImportanceScores`); open for the error rate and recurrence analyzers. Done for the last two as well: the error-rate descriptor returns `DriftDescription` objects and `summarize_drifts` gives their table; the recurring concept analyzer returns an `Explanation` with the tables `windows`, `concepts` and `distances`.
- [x] Stateless code as functions: statistics, metrics, matching, plotting. Done: `class_statistics`, `relative_change` and `binned_divergences` (statistics), the criteria of the cluster detector in `clustering/_comparison.py`, `clustering/matching.py`, the onset and end estimates in `drift/_changepoints.py`, the window clustering in `recurrence/methods.py`, and every plot are module-level functions; the analyzer classes hold parameters and results only.
- [x] One signature convention for the plotting functions: the same argument order, an optional `ax`, no unused `show` parameter, always returning a `Figure`. Done: the convention is written down in `docs/api/plotting.md` and checked on every public plotting function by `tests/test_plotting_conventions.py`.
- [x] One `generate` contract for the dataset classes (14 since stage 1), and the dashboard-only methods separated from the generators. Done: parameters in the constructor, `generate(**overrides)` returning a frame and a series, unknown parameters rejected, `default_params`/`get_params`/`set_params`; `get_settings_schema` and `get_available_settings` are removed and the dashboard defaults live in `dashboard/config/dataset_schemas.py`. `display_name` stays as a plain label, as on the analyzers and the models. The contract is documented in `docs/api/datasets.md` and checked for every built-in dataset by `tests/test_dataset_contract.py`.
- [x] Input validation in one place, raising the exceptions of `stride.exceptions`. The place exists (`stride.validation`, used through `WindowPairAnalyzer._validate_windows` and `WindowSequenceAnalyzer._split_windows`); every analyzer uses it once it is moved to the contracts. Done: every analyzer and every dataset validates through `stride.validation`, and no module of STRIDE raises a plain `ValueError` or `Exception` any more (the copies of third-party code are left as they are).
- [x] Split the long modules (`clustering/clustering.py` 607 lines, `drift/binary_descriptor.py` 670 lines) along their responsibilities. Done for clustering: the class (`clustering.py`, of which two thirds are documentation) holds validation, the permutation test and the result objects; the four criteria and the drift strength are stateless functions in `_comparison.py`. Done for the descriptor: `descriptor.py` (the class), `_changepoints.py` (onset and end estimates), `detection.py` (detectors by name, error stream, one call for a whole stream) and `visualization.py` (table and figure).
- [x] Fix the detector issues found in the INSECTS analysis:
    - `DescriptiveStatisticsDriftDetector` flags only increases of a statistic: the absolute relative change is compared with `thr`;
    - its decision rule fires when a single (class, feature) pair exceeds the threshold: a statistic signals drift when more than `drift_thr` of the pairs are flagged, the rule the statistical tests already used;
    - binned KL and JS divergences react to the sample size: `binned_divergences` limits the bins by the sample size and subtracts the value expected without a change;
    - the Spearman option pairs samples by position: removed.
- [x] `__all__` in every subpackage is the definition of the public API, including the plotting functions; the names used only inside their own module become private (finding 5 of the inventory). Done: every package and every module with public names has `__all__`, four helpers became private, the result and enum types stay public, and `tests/test_public_api.py` checks the lists. The copies of `protree` are declared not to be public API instead of being edited.
- [x] Migration table from 0.4.0 in the changelog (decision 1). Started with the data-layer detectors; every moved analyzer adds its rows. Complete: 81 rows cover every analyzer, the plots, the datasets and the package layout.

### Class hierarchy

One base class, the three layers as mixins, and one intermediate level for the shape of the input. The pattern is the one scikit-learn uses (`BaseEstimator` with `ClassifierMixin`, `TransformerMixin`, ...), which `stride.models.BaseModel` already follows.

```text
DriftAnalyzer (abstract base)
├── WindowPairAnalyzer            two windows
│   ├── DescriptiveStatisticsDetector    + DataLayerMixin
│   ├── StatisticalTestsDetector         + DataLayerMixin
│   ├── ClusterDriftDetector             + DataLayerMixin, ExplanationLayerMixin
│   ├── DecisionBoundaryExplainer        + ExplanationLayerMixin
│   └── FeatureImportanceExplainer       + ExplanationLayerMixin
├── StreamAnalyzer                one element at a time
│   ├── ErrorRateDriftDescriptor         + ModelLayerMixin
│   └── DualADWIN                        + ModelLayerMixin
└── WindowSequenceAnalyzer        many windows
    └── RecurringConceptAnalyzer         + ExplanationLayerMixin
```

The class names are proposals; the present names map onto them in the migration table.

| Class | Responsibility |
| :--- | :--- |
| `DriftAnalyzer` | Identity and configuration: name, the layers of the class (collected from its mixins), parameters with `get_params`/`set_params` and a readable `repr` (inherited from scikit-learn's `BaseEstimator`), and `default_params()`, from which the dashboard builds its forms. The core holds no form schema, in line with the rule that it contains no UI code. No data handling. |
| `WindowPairAnalyzer` | Everything that five classes repeat today: validation of the two windows, conversion to data frames, feature names, the list of classes including classes missing from one window and non-numeric labels. |
| `StreamAnalyzer` | Online processing: `update(x)`, `reset()`, and a loop over a whole stream. |
| `WindowSequenceAnalyzer` | Splitting a stream into windows and keeping results per window. |
| `DataLayerMixin` | Contract `detect(...) -> DetectionResult`: decision, strength, optional p-value, and one evidence table (class, feature, measure, value, flagged). |
| `ModelLayerMixin` | Contract `drift_detected`, `warning_detected` and `describe() -> DriftDescription`, as in river. |
| `ExplanationLayerMixin` | Contract `explain(...) -> Explanation`: tables and figures, and no drift decision. |

Rules:

- **Parameters in the constructor, data in the method** (confirmed by the owner): `Detector(alpha=0.05).detect(X_before, y_before, X_after, y_after)`. Today the data go into the constructor, so every comparison needs a new object and the dashboard cannot describe a detector before it has data. A configured object is reused for any number of window pairs.
- **Results are objects**, returned by the method and kept as `result_` (detection) or `explanation_` (explanation). They replace the nested dictionaries and convert to a data frame with `to_frame()`. An `Explanation` draws its figures on request with `plot(name)`, so the plotting functions stay stateless functions.
- **Entry methods name their inputs.** A concrete class writes `detect(X_before, y_before, X_after, y_after)` itself and starts it with `self._validate_windows(...)`; the mixins only declare the method. The signature is then visible in the documentation and in an editor, at the cost of three repeated lines per class.
- **Validation errors are `ValueError`s.** `DimensionalityError` (shape), `DataValidationError` (content) and `ConfigurationError` (parameter) derive from `StrideError` and from `ValueError`, so replacing the 53 plain `ValueError`s does not break code that catches them.
- **A class can belong to two layers.** `ClusterDriftDetector` implements `detect` and `explain`; its explanation (which clusters were tracked, appeared or disappeared) comes from the same computation as its decision.
- **Mixins are listed first**, as in scikit-learn: `class ClusterDriftDetector(DataLayerMixin, ExplanationLayerMixin, WindowPairAnalyzer)`.
- **Three levels at most.** The mixins define the contract of a layer; the intermediate classes hold the code that depends on the shape of the input. Stateless helpers (statistics, matching, plotting) stay functions.
- The dashboard builds its tabs from the layers of the registered classes instead of a hard-coded list.

**Done when** the quickstart for every layer has the same shape, the stage 2 tests pass with changes only where the API changed deliberately, and `API_INVENTORY.md` is deleted.

### Open findings

Stage 3 recorded behaviour that looks wrong or undecided and did not change it, because the change is a decision about the method and not about the interface. The owner decides each point; the stage that would carry the change is named where there is one.

*Model layer (`stride.drift`)*

- `summarize_drifts` places a drift on the error-rate curve at its position in the stream plus `rate_calculation_sample_size`, while the dashboard draws the ground-truth change points without that shift. The "Ground Truth Latency" of the drift detection tab therefore contains the sample size. Decide whether the shift is intended.
- The lookback methods answer differently for one detection: on a step from no errors to only errors at sample 300 (detected at 400) the onset is 301 with `cusum`, 280 with `gradient` and 250 with `threshold`. Without a change they return the start of the lookback window, not "no onset".
- On a degrading stream (error rate 5 % to 50 %) `FHDDM` with confidence 1e-6 reports nothing, and `EDDM` reports several drifts and raises a false alarm on a stable stream.

*Data layer (`stride.stats`)*

- The default `decision_thr` of `StatisticalTestsDetector` is 0.4, taken over from 0.4.0 without a justification.

*Explanation layer*

- **To do next: apply PR #44 again on the new layout** (disagreement rules as in DeltaXplainer, fidelity metrics, the drift map removed). It was merged to `main` against the layout of 0.4.0 while the stage 3 to 6 branches were local, and it was reverted on `refactor/stage-6-sync-main` so that they merge without conflicts. The original commit `cbc336b` stays in the history as the reference (`git show cbc336b`). It cannot be merged again as it is; the change has to be written into the new files, on a new branch from `main`:
    - `src/stride/xai/boundary/disagreement.py`, `analysis.py`, `__init__.py` → `src/stride/boundary/` (the result is an `Explanation` now: the rules are `explanation.to_frame("rules")`, the fidelity belongs in its `details`);
    - the removal of the drift map: `plot("drift_map")` of `DecisionBoundaryExplainer`, `src/stride/boundary/visualization.py`, the figure `boundary_drift_map` in `scripts/generate_gallery.py` (run the script again), `docs/api/boundary.md`, `docs/user-guide/boundary-analysis.md`, `docs/user-guide/dashboard.md`, and the screenshot `docs/assets/dashboard/decision-boundary.png`, which shows the heading of the map;
    - `dashboard/components/tabs/decision_boundary.py` → `src/stride/dashboard/components/tabs/decision_boundary.py`, which may only read settings, call the library and render (`tests/test_dashboard_package.py`);
    - `tests/test_disagreement.py` (new in the PR), `tests/test_decision_boundary.py` and `tests/test_decision_boundary_outputs.py`, with the imports of the new layout;
    - its entries of `CHANGELOG.md`, in the terms of the new API, and `notebooks/xai_api_usage.ipynb`.
- `FullWindowStorage.compute_distance_matrix` writes 0 on the diagonal and mirrors the upper triangle also for `mutual_information`, `rand_index`, `completeness` and `fowlkes_mallows`, which are similarities and are not all symmetric. `RecurringConceptAnalyzer` accepts only the three distances for that reason.
- `threshold_test` loops over `range(i - 1)` and never compares neighbouring windows.
- `create_prototypes_for_stream` stores `explainer=None` and `drift=False` for every window, so the analyzer offers neither the tree distance nor the four similarity measures.
- `DecisionBoundaryExplainer` gives each window its own grid around its samples, so the two panels of the boundary plot cover different areas of the projection.
- `SSNP.fit` returns the Keras training history, not the estimator, and `SSNP.save_model` needs a path ending in `.keras` although its argument is called `saved_model_folder`.

*Models*

- `MLPModel` falls back to `(10, 10)` without a warning when `hidden_layer_sizes` is text that cannot be read.
- `MLPModel` with the default `scale_features=True` returns a pipeline without `partial_fit`, so it cannot be used for test-then-train as it is (the dashboard builds it without the scaling step).

*Datasets*

- `HyperplaneDriftDataset` and `SeaDriftDataset` build both concepts with the same seed, so the stream after the drift replays the feature values of the stream before it (with 1000 + 1000 samples, 996 values of `X1` occur twice). The marginal distribution of the features cannot change; only the labelling does. The docstrings say so; decide whether it should stay.
- The column names differ between the families: `X1, X2, ...` and `Y` for the streams with one drift (`RBFDriftDataset`: `x1, ...` and `target`), `x0, x1, ...` and `target` for the streams with several drifts. Unifying them changes the labels in every stored figure.
- The seed of a dataset is `random_seed`, that of an analyzer `random_state`.
- A multi-window dataset without `drift_positions` has one drift at sample 500 (the default of the `protree` generators), while the dashboard form says that an empty field means no drift.
- `SeaDriftDataset` yields boolean labels, the other datasets integers.
- `RiverDatasetType` lists `Airlines` and `Bikes`, whose streams `RiverDataset` cannot read, and the dashboard schemas name `airlines_drift` and `forest_drift`, which are not registered. `RiverDataset.generate` downloads Elec2 and is the only registered dataset without a test of `generate`.
- `DATASETS = load_datasets()` runs at import and reads `data/imported_datasets` in the working directory (stage 4 moves the directory).

*Dashboard (stage 4)*

- The plots of `stride.stats.visualization` carried two notes that were never done: legends in the histogram, KDE and ECDF plots, and names of the axes. They were removed from the code in stage 5 and are kept here.
- The dataset and model settings dialogs and the import of a CSV file are not reached by a test; the stitching dialog is (`tests/test_dashboard_dialogs.py`).
- `compare_with_ground_truth` compares the start of a drift on the axis of the error-rate curve (moved by the sample size of the rate) with change points that are not moved; this is the first finding of this list seen from the dashboard, and both should be decided together.

*Notebooks and reproducibility (stage 6)*

- `notebooks/data_drift.ipynb` still uses the cluster detector of 0.4.0 (`ClusterBasedDriftDetector` and its attributes) and stops at its import; its 65 cells need a migration of their own. The other notebooks run.
- `notebooks/xai_api_usage.ipynb`, executed in a fresh environment built from `uv.lock`, gave other results than the stored ones for cells stage 3 did not touch (the window clustering of the recurrence section, the prototype counts per class, the bounds of the decision boundary rules). The stored outputs were kept; whether the cause is a library version or a missing seed is open.
- `uv.lock` pins `h5py` 3.14.0, which has no wheel for Python 3.14, so `uv sync` on 3.14 builds it from source and fails without the HDF5 library. CI installs with `pip` and is not affected.

## Stage 4 — Dashboard as a thin client

**Goal.** The dashboard contains presentation only and proves that the public API is sufficient.

Branches: `refactor/stage-4-dashboard-<tab>`

- [x] Move `dashboard/` to `src/stride/dashboard/` (decision 2), ship `styles.css` as package data, remove the `sys.path` manipulation in `app.py`. Done on `refactor/stage-4-dashboard-package`: the wheel holds `stride/dashboard/` with `assets/styles.css`, and the app script runs from an installed wheel outside the repository.
- [x] One console command to start it after `pip install stride-xai[dashboard]`. Done: `stride-dashboard` (also `python -m stride.dashboard`).
- [x] User data directory for uploaded datasets instead of `data/imported_datasets` relative to the working directory. Done: `default_data_dir()`, configurable with `STRIDE_DATA_DIR`; reading the registry creates nothing.
- [x] Move the computation out of the tab modules into `stride`: `prototype_analysis.py` (884 lines), `clustering_analysis.py` (631), `drift_detection.py` (608). Done on `refactor/stage-4-thin-tabs`: the three tabs are 358, 362 and 521 lines; the tables went to `stride.clustering.summary`, `stride.recurrence.summary` and `stride.drift`, the dashboard's own `generate_error_stream` and `build_online_estimator` are gone, and Prototype Analysis keeps one `Explanation` in the session state.
- [x] Replace the eight imports that reach below the subpackage level and the two copies of `_class_name`. Done: no import reaches below a subpackage, and the four copies of `_class_name` (two in the library, two in the tabs) are one public function, `stride.plotting.format_class_label`.
- [x] Rule enforced by a test: the dashboard imports only public names of `stride`. Done: `tests/test_dashboard_package.py`, which also checks that nothing outside the dashboard imports Streamlit.
- [x] Every figure of the dashboard comes from a library plotting function. Done: the last three were the error-rate figure, the figures of Prototype Analysis and the schedule preview of the stitcher; `tests/test_dashboard_package.py` fails when a dashboard module imports Plotly or seaborn or draws on axes.

**Done when** each tab module only reads the state, calls the library and renders, the dashboard starts from an installed wheel, and the smoke test from stage 2 passes.

## Stage 5 — Quality tooling

**Goal.** The standards are enforced by tools, not by review.

Branch: `refactor/stage-5-quality-tooling`, then one branch per rule family if the fixes are large

- [x] Wider `ruff` rule set: `E`, `W`, `F`, `I` (imports), `B` (bugbear), `UP` (pyupgrade), `SIM` (simplify), `D` (complete pydocstyle, Google convention) and `T20` (no `print`). Four rules are switched off globally, each with its reason in `pyproject.toml`; the two vendored directories are exempt.
- [x] Static type checking of `stride` in CI: `mypy` with `disallow_untyped_defs`, in its own job, against the versions of `uv.lock`. 103 type errors were fixed and 109 functions annotated (the dashboard included).
- [x] Docstrings for the public names that had none (66 after stage 3 and 4).
- [x] The `print` calls of the library (6 were left, in `stride.recurrence`) replaced with `logging`; `T20` keeps them out.
- [x] `.pre-commit-config.yaml` with the same checks as CI (`ruff check`, `ruff format --check`, `mypy`), with the same pinned versions.
- [x] Debugging helpers removed (`icecream` went in stage 1) and the two remaining `TODO` comments moved to [Open findings](#open-findings).

**Done when** CI fails on a missing type annotation, a missing docstring or an unformatted file.

Checked with a throwaway module: `ruff check` reports the missing docstring and the `print`, `ruff format --check` the unformatted file, `mypy` the missing annotation. The type check does not use type information for pandas and scikit-learn (neither ships it), so calls into them are not checked.

## Stage 6 — Documentation, README and images

**Goal.** A new user installs the package and gets a result in five minutes, in code or in the dashboard.

Branch: `refactor/stage-6-docs`

- [x] README rewritten around the first screen: what STRIDE is, a picture of the dashboard, a 15-line example, installation, links; the supporting material (layers, extras, streams and models) is below it. The example and the links are checked by `tests/test_documentation.py`. The old README listed models and benchmarks that the package does not have; they are gone.
- [x] One tutorial per layer, written against the stage 3 API: the seven pages of the user guide and the end-to-end quickstart. Every code block of them runs in the tests.
- [x] Gallery of the visualisations, generated from code: `scripts/generate_gallery.py` writes `docs/gallery.md` and its 23 figures; the documentation workflows run it before `mkdocs build`, and a test compares the committed page with the one the script writes.
- [x] Code examples of the documentation executed in CI (`TestExamples`: the README, the overview, the getting-started pages, the user guide and the API pages).
- [x] API reference complete: every public name documented (`TestApiReference`).
- [x] Screenshots of the dashboard and an architecture diagram. They are in `docs/assets/` and not in `assets/`, so that the site and the README use one copy (the README links to it with an absolute address, which PyPI needs). `assets/pipeline.png` stays, because the page of version 0.4.0 on PyPI links to it.
- [x] `CONTRIBUTING.md` and `CODE_OF_CONDUCT.md` in the repository root. The code of conduct names the authors as the contact; the owner may want to add a dedicated address.
- [x] `docs/changelog.md` includes the root `CHANGELOG.md` instead of an outdated copy (found in stage 1).
- [ ] Decide whether the agent instructions (`AGENTS.md`, `CLAUDE.md`, `.agents/`, `docs/developer/agent-standards.md`) stay in the published repository (moved from stage 1). Owner's decision. They are not part of the wheel. A middle way is to keep the files in the repository and take the page `agent-standards.md` out of the published site.
- [ ] Decide what happens to the notebooks: they are working material, not tutorials. Seven of the eight run; `notebooks/data_drift.ipynb` still stops at an import of 0.4.0 (see the open findings). Owner's decision: migrate, move out of the repository, or delete.

Found on the way: the dashboard failed on macOS in the Data Comparison tab, because Streamlit no longer selects a Matplotlib backend and the application did not either. Fixed in this stage (`matplotlib.use("Agg")` in the application, with a test).

**Done when** a person outside the team can follow the quickstart on a clean machine without asking a question.

## Stage 7 — Release 1.0.0

**Goal.** A citable, archived version that the paper refers to.

Branch: `refactor/stage-7-release-1.0.0`

- [ ] Licence file under the name the journal expects (`LICENSE` today; the template asks for `Licence.txt`), and a licence from the journal's pre-approved list.
- [ ] Third-party notices complete and matching what the wheel contains (decision 3).
- [ ] `CITATION.cff`.
- [ ] Version 1.0.0, tag, changelog section with the migration notes from 0.4.0.
- [ ] Publication to PyPI from the tag (the release workflow exists; verify it on TestPyPI first). Update the artifact and Pages actions of `release.yml` and `docs.yml` at the same time (left untouched in stage 2).
- [ ] Archive with a DOI (for example Zenodo) linked to the GitHub release, cited in the references of the paper.
- [ ] Test of the published package: installation from PyPI in a clean environment on every supported Python version, including the dashboard.

**Done when** `pip install stride-xai==1.0.0` works and the DOI resolves.

## Stage 8 — Paper materials

**Goal.** Everything the manuscript needs comes out of the repository reproducibly.

Branch: `refactor/stage-8-paper-materials`

- [ ] Illustrative example for the paper as a script that regenerates its figures (the INSECTS analysis in `notebooks/insects_drift_analysis.ipynb` is a candidate).
- [ ] At most six figures, one of them the architecture overview that the template asks for.
- [ ] Code metadata table C1–C8 (stage 0).
- [ ] Impact section: collect the evidence here (users, theses and publications, downloads); deferred by the team to the end.
- [ ] Comparison with related software, with references.
- [ ] Manuscript in the SoftwareX template: five sections, at most 4000 words, abstract of about 100 words, at most six keywords.
- [ ] Optional: a screencast of the dashboard as the article video.

**Done when** the manuscript, the tagged release and the archived DOI refer to the same version.
