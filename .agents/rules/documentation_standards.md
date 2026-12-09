# AI Agent Documentation Standards & Docstring Invariants

> [!IMPORTANT]
> **Trigger Paths**: `src/stride/**`, `docs/**`, `pyproject.toml`
> **When to Read**: MUST be read before authoring, modifying, or refactoring public Python modules, classes, methods, functions, or documentation pages.

This document establishes the mandatory standards for API documentation, docstring structure, mathematical formulations, and documentation website synchronization across the **STRIDE** framework.

---

## 1. Core Documentation Invariants for AI Coding Assistants

All AI agents generating or modifying code in STRIDE must strictly adhere to these six non-negotiable invariants:

1. **Zero Undocumented Public APIs**:
   - Every public module, class, public method, public function, and exception must have a comprehensive Google-style docstring.
   - Private helpers (`_leading_underscore`) do not require full docstrings unless they implement non-trivial algorithmic mathematics.
2. **Single Convention (Google Style Only)**:
   - Google style is mandatory across the entire repository.
   - Mixing NumPy style (e.g. `Parameters \n ----------`) or freeform markdown docstrings is strictly prohibited.
3. **Signature vs Docstring Typing (No Type Duplication)**:
   - Types must be declared exclusively in the Python signature using modern Python 3.10+ syntax (`list[str]`, `dict[str, Any]`, `float | None`, `tuple[int, int]`).
   - Do NOT duplicate types in docstrings. Use `param: description`, NEVER `param (int): description` or `param : int`.
4. **Mandatory `Raises:` Block**:
   - Every raised custom exception (`StrideError`, `OptionalDependencyError`, `DimensionalityError`, `DriftDetectionError`) and standard exception (`ValueError`, `KeyError`) must be explicitly documented with its exact trigger condition.
5. **Formal Mathematical Formulations (LaTeX)**:
   - Statistical formulations, hypotheses, divergences, and loss functions must be written in standard LaTeX math syntax (`$...$` for inline, `$$...$$` for block display).
   - Use standard symbols: $P(X)$ for feature distributions, $P(Y \mid X)$ for posterior posteriors / real concept drift, $\mathcal{W}_1$ for 1D Wasserstein distance, $\alpha$ for significance levels.
6. **Synchronized API Reference (`docs/api/*.md`)**:
   - Whenever a new public module or estimator is introduced, the corresponding API reference file in `docs/api/` must be created or updated using the `::: stride.<subpackage>.<module>` mkdocstrings directive.

---

## 2. Canonical Google-Style Docstring Templates

### Class Template

```python
class DecisionBoundaryExplainer(ExplanationLayerMixin, WindowPairAnalyzer):
    """Show how the decision boundary of a classifier moves between two windows.

    Projects high-dimensional feature spaces into a 2D plane using Self-Supervised
    Neighbor Projection (SSNP), fits one classifier per window, and describes the
    regions in which the two classifiers disagree.

    Args:
        model: Unfitted classifier; copied for every window.
        grid_size: Number of grid points along each axis of the plane.
        random_state: Seed of the projection and of the disagreement tree.

    Attributes:
        explanation_: The result of the last call of `explain`.

    Examples:
        >>> explainer = DecisionBoundaryExplainer(grid_size=200)
        >>> explanation = explainer.explain(X_ref, y_ref, X_det, y_det)
    """
```

### Method / Function Template

```python
def calculate_feature_importance(
    model: Any,
    X: Any,
    y: Any,
    method: str = "permutation",
    feature_names: Sequence[str] | None = None,
    n_repeats: int = 30,
    random_state: int | None = 42,
) -> ImportanceScores:
    """Measure how much a fitted classifier relies on every feature.

    Args:
        model: Fitted classifier. SHAP and LIME need `predict_proba`.
        X: Features of shape `(n_samples, n_features)`.
        y: Labels of the samples.
        method: `"permutation"`, `"shap"` or `"lime"`.
        feature_names: Names of the features. By default the columns of `X` when it
            is a data frame, `x0, x1, ...` otherwise.
        n_repeats: Number of permutations per feature; used by `"permutation"` only.
        random_state: Seed of the permutations and of the choice of the explained samples.

    Returns:
        The scores of the features.

    Raises:
        ConfigurationError: If `method` is not one of the three names.
        OptionalDependencyError: If `shap` or `lime` is asked for and not installed.

    Examples:
        >>> scores = calculate_feature_importance(model, X, y, method="permutation")
        >>> scores.to_frame()
    """
```

---

## 3. Formatting Rules & Style Details

| Element | Correct Pattern | Prohibited Anti-Pattern |
| :--- | :--- | :--- |
| **Section Names** | `Args:`, `Returns:`, `Raises:`, `Attributes:`, `Examples:` | `Parameters:`, `Arguments:`, `Return:`, `Throws:` |
| **Parameter Line** | `param_name: Description of the parameter.` | `param_name (type): Description` or `param_name : type` |
| **Return Type** | Defined in signature `-> ReturnType:`. Docstring describes semantics. | `Returns: ReturnType: Description` duplicating type |
| **Optional Params** | Annotate in signature `x: int \| None = None`. Note defaults in prose if needed. | `x (int, optional): ...` |
| **Exceptions** | `Raises:\n    StrideError: If input is invalid.` | Omitting `Raises:` section when errors are thrown |
| **Math in Docs** | `$P(Y \mid X)$`, `$\mathcal{W}_1(P, Q)$` | `P(Y|X)`, `W1(P, Q)` in plain ASCII |

---

## 4. Ruff Quality Gate & Local Validation

Docstring formatting and completeness are enforced via Ruff and MkDocs:

```bash
# 1. Validate docstrings with Ruff (Google convention, D417 parameter completeness)
ruff check .

# 2. Strict documentation build (validates all references and docstring AST parsing)
mkdocs build --strict
```
