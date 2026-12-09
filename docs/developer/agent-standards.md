# AI Agent Documentation Standards

This page documents the engineering standards and docstring invariants enforced across the STRIDE codebase, reflecting the governance rules defined in `.agents/rules/documentation_standards.md`.

---

## Purpose & Scope

To ensure long-term codebase consistency across contributions from human developers and autonomous AI coding agents, all code modifying public interfaces under `src/stride/` must comply with the following invariants.

---

## Core Invariants

### 1. Zero Undocumented Public APIs
Every public module, class, public method, function, and custom exception must include a comprehensive Google-style docstring. Internal helper functions (`_leading_underscore`) are exempt unless implementing non-trivial algorithmic mathematics.

### 2. Single Convention (Google Style Exclusively)
The repository strictly enforces the Google docstring convention. Mixing NumPy style (e.g. `Parameters \n ----------`) or unstructured markdown blocks is prohibited.

### 3. Type Deduplication (Signatures vs Docstrings)
Types must be declared exclusively within the Python type signature using Python 3.10+ syntax:
* Use `list[str]`, `dict[str, Any]`, `tuple[int, int]`.
* Use union syntax `float | None` instead of `Optional[float]`.

**Do not duplicate types in docstrings**. Use `param_name: Description of parameter.`, never `param_name (int): Description` or `param_name : int`.

### 4. Mandatory `Raises:` Block
Every function or method that explicitly raises an exception (such as `StrideError`, `OptionalDependencyError`, `DimensionalityError`, `ValueError`, or `KeyError`) must document the exception and its trigger condition in a `Raises:` block.

### 5. Formal Mathematical Formulations (LaTeX)
Mathematical symbols, hypotheses, divergences, and loss objectives must be formatted in standard LaTeX math syntax (`$...$` inline, `$$...$$` display).

### 6. Synchronized API Reference
Whenever a new module or public estimator is introduced, the corresponding API reference document under `docs/api/` must be updated using the `::: stride.<subpackage>.<module>` mkdocstrings directive.

---

## Canonical Docstring Templates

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

### Function / Method Template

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

## Pattern Comparison Matrix

| Element | Correct Pattern | Prohibited Anti-Pattern |
| :--- | :--- | :--- |
| **Section Header** | `Args:`, `Returns:`, `Raises:`, `Attributes:`, `Examples:` | `Parameters:`, `Arguments:`, `Return:`, `Throws:` |
| **Parameter Line** | `param_name: Description of the parameter.` | `param_name (type): Description` or `param_name : type` |
| **Return Semantics** | Defined in signature `-> ReturnType:`. Docstring describes semantics. | `Returns: ReturnType: Description` duplicating type |
| **Optional Arguments**| Annotate in signature `x: int \| None = None`. Note defaults in prose. | `x (int, optional): ...` |
| **Exceptions** | `Raises:\n    StrideError: If input is invalid.` | Omitting `Raises:` section when errors are thrown |
| **Math Formatting** | `$P(Y \mid X)$`, `$\mathcal{W}_1(P, Q)$` | `P(Y|X)`, `W1(P, Q)` in plain ASCII text |

---

## Automated Verification

Docstring compliance is checked during local and remote CI workflows:

```bash
# 1. Check docstring parameter completeness and Google style with Ruff
ruff check .

# 2. Strict documentation build validating mkdocstrings AST parsing and links
mkdocs build --strict
```
