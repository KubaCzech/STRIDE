# Python Package & API Architecture Standards

> [!IMPORTANT]
> **Trigger Paths**: `src/stride/**`, `src/**`, `pyproject.toml`
> **When to Read**: MUST be read before implementing, modifying, or refactoring package modules, API interfaces, estimators, or algorithmic pipelines.

---

## 1. Package Architecture & Layout

The STRIDE framework follows the standard PyPA `src`-layout:

```
STRIDE/
├── pyproject.toml              # Build backend, metadata, core & optional dependencies (PEP 621)
├── src/
│   └── stride/                 # The ONLY installable package root ('import stride')
│       ├── __init__.py         # Curated public API exports (__all__) and __version__
│       ├── py.typed            # PEP 561 typing marker
│       ├── exceptions.py       # Domain exception hierarchy
│       ├── common/             # Preprocessing, scalers, dimensionality reducers
│       ├── datasets/           # Synthetic stream generators (SEA, Hyperplane, RBF, LWI)
│       ├── drift/              # Drift detection methods and descriptors (DDM, etc.)
│       ├── stats/              # Data layer: descriptive statistics and statistical tests
│       ├── clustering/         # Data and explanation layers: cluster dynamics
│       ├── boundary/           # Explanation layer: decision boundary maps
│       ├── importance/         # Explanation layer: feature importance
│       ├── recurrence/         # Explanation layer: recurring concepts
│       ├── models/             # Estimator wrappers (MLP, RandomForest)
│       ├── plotting/           # Visualization generators (return Figure/Axes, NO plt.show)
│       └── dashboard/          # Streamlit application (consumer of the public API; needs the 'dashboard' extra)
└── tests/                      # Automated test suite importing 'stride'
```

### Architectural Tiers & Separation Invariants
1. **Zero UI Code in Core Engine**: Core algorithms, estimators, and stream generators must have ZERO knowledge of Streamlit, HTML, or UI schemas (`get_settings_schema()`). All UI code lives in the subpackage `stride.dashboard` (`src/stride/dashboard/`), and all UI widget configurations in `src/stride/dashboard/config/`. No module outside `stride.dashboard` imports Streamlit or `stride.dashboard`, and `import stride` must work without the `dashboard` extra.
2. **Headless Execution**: Library visualization functions in `stride.plotting` or a `visualization` module of a method subpackage (`stride.stats.visualization`, ...) must NEVER call `plt.show()` or block execution. They must return `matplotlib.figure.Figure` or `Axes` objects to the caller. Plotting functions are named `plot_<what>`; their first arguments are the data (a result object, or the windows as `X_before, y_before, X_after, y_after`), then the options, then `ax` (single-panel figures) and `save` last; no `show` argument; no draw from the global random generator. See `docs/api/plotting.md`.
3. **No Brittle Deep Imports**: Public entities must be importable from the top-level package or subpackages (e.g. `from stride.drift import ErrorRateDriftDescriptor`, `from stride.datasets import SeaDriftDataset`).

---

## 2. Typing & Interface Conventions

1. **Python 3.10+ Modern Type Annotations**:
   - Use built-in generics (`list[str]`, `dict[str, Any]`, `tuple[int, int]`) instead of `typing.List`, `typing.Dict`, `typing.Tuple`.
   - Use union operator syntax (`int | None`, `float | np.ndarray`) instead of `Optional` or `Union`.
2. **Complete Annotations**: Every function and method of `stride`, private ones and those of the dashboard included, annotates all parameters and the return type (e.g. `-> np.ndarray:`, `-> tuple[pd.DataFrame, pd.Series]:`). `mypy` enforces it in CI (`disallow_untyped_defs`); an input that may be an array, a list or a pandas object is annotated `ArrayLike` and converted with `np.asarray`.
3. **Interface Contracts**:
   - **Data Generators**: Must accept `random_state: int | None = 42` and return `(X, y)` tuples where `X` is a 2D DataFrame/array and `y` is a 1D Series/array.
   - **Estimators**: Must implement Scikit-learn estimator interface (`fit(X, y)`, `predict(X)`, `predict_proba(X)`, `score(X, y)`).
   - **Transformers**: Must implement `fit(X)`, `transform(X)`, `fit_transform(X)`.

---

## 3. Exception Hierarchy

All custom domain exceptions must inherit from `StrideError` defined in `stride.exceptions`:

```python
class StrideError(Exception):
    """Base exception for all STRIDE errors."""


class OptionalDependencyError(StrideError):
    """Raised when an optional dependency (e.g. tensorflow, shap) is missing."""


class DriftDetectionError(StrideError):
    """Raised when drift detection calculation fails or inputs are invalid."""


class DimensionalityError(StrideError):
    """Raised when input feature dimensions violate method constraints (e.g. n_features < 2)."""
```

---

## 4. Documentation Standards

All public classes, methods, functions, and exceptions must adhere strictly to **Google-style docstrings** as specified in [`.agents/rules/documentation_standards.md`](./documentation_standards.md):
- **Single Convention**: Google style is mandatory across the repository (NumPy style and freeform docstrings are prohibited).
- **Type Deduplication**: Parameter types are defined exclusively in Python signatures (Python 3.10+ syntax) and omitted from docstrings (`param: description`, NOT `param (int): description`).
- **Mandatory Sections**: Public APIs must provide `Args:` (with semantic explanations for every parameter), `Returns:`, and explicit `Raises:` sections documenting raised exceptions from `stride.exceptions`.
- **LaTeX Mathematical Formulations**: Mathematical definitions ($P(X)$, $P(Y \mid X)$, $\mathcal{W}_1$, $\alpha$) must use LaTeX math formatting.
- **API Reference Sync**: When introducing new modules or classes, add or update the corresponding `::: stride.<module>` block in `docs/api/`.

---

## 5. Anti-Pattern & Pitfall Traps

| Anti-Pattern Trap | Why It Fails | Golden Pattern |
| :--- | :--- | :--- |
| **`import src.*`** | Breaks when installed as a package; causes global namespace collisions. | Use `import stride.*` with standard `src/stride/` layout. |
| **Calling `plt.show()` in library** | Blocks script execution, opens desktop windows, and crashes web/cloud runtimes. | Return `fig` (`matplotlib.figure.Figure`) and let caller render. |
| **Streamlit schemas in domain models** | Tightly couples ML engine to Streamlit; pollutes API with UI metadata. | Isolate UI widget definitions in `src/stride/dashboard/config/`. |
| **Hardcoding file paths** | Fails when invoked from different working directories or installed via pip. | Use caller-provided paths or configurable parameters. |
| **Unseeded random generators** | Non-reproducible stream data breaks benchmarks and regression tests. | Pass and respect `random_state: int \| None` using `np.random.RandomState`. |
| **In-place array mutation** | Corrupts data when multiple explainers analyze the same stream window. | Always operate on `.copy()` of input matrices. |
| **`print` in the library** | Output cannot be silenced or redirected by the application; it corrupts the output of scripts. | `logger = logging.getLogger(__name__)` and `logger.info(...)`; ruff rule `T20` rejects `print`. |
| **Unconditional heavy imports** | Installing or importing `stride` fails if optional heavy packages (TensorFlow) aren't present. | Use lazy imports or guard with `try/except ImportError` raising `OptionalDependencyError`. |
