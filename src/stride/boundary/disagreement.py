"""Where two classifiers disagree: a decision tree over the features and its rules.

A shallow decision tree is trained to tell the points on which the two classifiers give different
labels from the points on which they agree. Every leaf in which disagreement dominates becomes one
rule: a box in the feature space, written in the original units of the features.
"""

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd
from sklearn.tree import DecisionTreeClassifier

__all__ = ["RULE_COLUMNS", "DisagreementAnalysis", "compute_disagreement_analysis", "disagreement_rules"]

RULE_COLUMNS: tuple[str, ...] = ("rule", "region", "confidence", "samples", "coverage", "area", "leaf")
"""Columns of a rule table, in this order."""


@dataclass(frozen=True, eq=False)
class DisagreementAnalysis:
    """Disagreement between two classifiers and the rules that locate it.

    Attributes:
        rate: Share of the evaluated samples on which the classifiers give different labels.
        rules: One row per region of disagreement, with the columns of `RULE_COLUMNS`:

            - `rule`: label of the rule (`Rule 1` covers the most samples);
            - `region`: the box in the feature space, in the original units;
            - `confidence`: share of disagreement inside the box, with both outcomes weighted
                equally;
            - `samples`: number of evaluated samples inside the box;
            - `coverage`: those samples as a share of all evaluated samples;
            - `area`: share of the points the tree was trained on (the grid of the decision map)
                that fall inside the box;
            - `leaf`: identifier of the leaf of `tree`.

            Empty when the classifiers agree on every sample or no leaf is dominated by disagreement.
        tree: The fitted tree (class 1 is disagreement), or None when the classifiers agree on every
            evaluated sample.
    """

    rate: float
    rules: pd.DataFrame = field(default_factory=lambda: pd.DataFrame(columns=list(RULE_COLUMNS)))
    tree: DecisionTreeClassifier | None = None

    @property
    def leaves(self) -> list[int]:
        """Identifiers of the leaves behind the rules, in the order of the rules."""
        return [int(leaf) for leaf in self.rules["leaf"]]


def _feature_bounds(feature_names: Sequence[str], X: Any) -> tuple[dict[str, float], dict[str, float]]:
    """Return the smallest and the largest value of every feature, by name."""
    if X is None:
        return {}, {}
    if isinstance(X, pd.DataFrame):
        present = [name for name in feature_names if name in X.columns]
        return {name: X[name].min() for name in present}, {name: X[name].max() for name in present}
    values = np.asarray(X)
    return (
        {name: values[:, i].min() for i, name in enumerate(feature_names)},
        {name: values[:, i].max() for i, name in enumerate(feature_names)},
    )


def _unscalers_from_scaler(feature_names: Sequence[str], scaler: Any) -> dict[str, tuple[float, float]]:
    """Return slope and intercept that turn a scaled value into an original one, from a fitted `MinMaxScaler`."""
    if not hasattr(scaler, "scale_") or not hasattr(scaler, "min_"):
        return {}
    slopes = 1.0 / scaler.scale_
    intercepts = -scaler.min_ / scaler.scale_
    return {name: (slopes[i], intercepts[i]) for i, name in enumerate(feature_names) if i < len(slopes)}


def _unscalers_from_data(feature_names: Sequence[str], X: Any, X_scaled: Any) -> dict[str, tuple[float, float]]:
    """Estimate slope and intercept of the scaling of every feature from the data themselves."""

    def column(values: Any, position: int, name: str) -> np.ndarray | None:
        if isinstance(values, pd.DataFrame):
            return values[name].to_numpy() if name in values.columns else None
        values = np.asarray(values)
        return values[:, position] if position < values.shape[1] else None

    unscalers: dict[str, tuple[float, float]] = {}
    for position, name in enumerate(feature_names):
        original = column(X, position, name)
        scaled = column(X_scaled, position, name)
        if original is None or scaled is None or len(scaled) < 2:
            continue
        if np.max(scaled) == np.min(scaled):
            unscalers[name] = (0.0, float(original[0]))
            continue
        try:
            slope, intercept = np.polyfit(scaled, original, 1)
        except (np.linalg.LinAlgError, ValueError, TypeError):
            slope, intercept = 1.0, 0.0
        unscalers[name] = (float(slope), float(intercept))
    return unscalers


def _format_region(path: Sequence[tuple[str, str, float]], minima: dict[str, float], maxima: dict[str, float]) -> str:
    """Write the conditions on the way to a leaf as one interval per feature."""
    bounds: dict[str, list[float]] = {}
    for name, operator, threshold in path:
        if name not in bounds:
            bounds[name] = [minima.get(name, -np.inf), maxima.get(name, np.inf)]
        if operator == "<=":
            bounds[name][1] = min(bounds[name][1], threshold)
        else:
            bounds[name][0] = max(bounds[name][0], threshold)

    parts = []
    for name, (lower, upper) in bounds.items():
        left = "(-∞" if lower == -np.inf else f"[{lower:.2f}"
        right = "+∞)" if upper == np.inf else f"{upper:.2f}]"
        parts.append(f"{name} ∈ {left}, {right}")
    return ",  ".join(parts)


def disagreement_rules(
    tree: DecisionTreeClassifier,
    feature_names: Sequence[str],
    X: Any = None,
    X_scaled: Any = None,
    scaler: Any = None,
) -> pd.DataFrame:
    """Turn the leaves of a disagreement tree into a table of rules.

    A leaf becomes a rule when disagreement (class 1) holds more than half of its weight.

    Args:
        tree: Tree fitted on scaled features, with class 1 for disagreement.
        feature_names: Names of the features, in the order of the columns.
        X: Evaluated samples in the original units. They close the intervals of a rule on the side
            the tree leaves open and, without `scaler`, serve to estimate the scaling.
        X_scaled: The same samples as the tree sees them. They give `samples` and `coverage`.
        scaler: Fitted `MinMaxScaler` that produced `X_scaled`; its parameters convert the thresholds
            of the tree back to the original units.

    Returns:
        Table with the columns of `RULE_COLUMNS`, ordered by `coverage` and then `area`, largest
        first. Empty when no leaf is dominated by disagreement.
    """
    structure = tree.tree_
    classes = tree.classes_
    minima, maxima = _feature_bounds(feature_names, X)
    if scaler is not None:
        unscalers = _unscalers_from_scaler(feature_names, scaler)
    elif X is not None and X_scaled is not None:
        unscalers = _unscalers_from_data(feature_names, X, X_scaled)
    else:
        unscalers = {}

    n_grid = int(structure.n_node_samples[0])
    samples_per_leaf: dict[int, int] = {}
    n_samples = 0
    if X_scaled is not None:
        leaves, counts = np.unique(tree.apply(np.asarray(X_scaled)), return_counts=True)
        samples_per_leaf = dict(zip(leaves.tolist(), counts.tolist()))
        n_samples = len(X_scaled)

    rows: list[dict[str, Any]] = []

    def visit(node: int, path: list[tuple[str, str, float]]) -> None:
        if structure.feature[node] == -2:
            weights = structure.value[node][0]
            if len(classes) > 1:
                confidence = float(weights[np.where(classes == 1)[0][0]] / weights.sum()) if 1 in classes else 0.0
            else:
                confidence = 1.0 if classes[0] == 1 else 0.0
            if confidence > 0.5:
                inside = samples_per_leaf.get(node, 0)
                rows.append(
                    {
                        "region": _format_region(path, minima, maxima),
                        "confidence": confidence,
                        "samples": int(inside),
                        "coverage": inside / n_samples if n_samples else 0.0,
                        "area": int(structure.n_node_samples[node]) / n_grid if n_grid else 0.0,
                        "leaf": int(node),
                    }
                )
            return

        name = feature_names[structure.feature[node]]
        threshold = float(structure.threshold[node])
        if name in unscalers:
            slope, intercept = unscalers[name]
            threshold = threshold * slope + intercept
        visit(int(structure.children_left[node]), [*path, (name, "<=", threshold)])
        visit(int(structure.children_right[node]), [*path, (name, ">", threshold)])

    visit(0, [])
    if not rows:
        return pd.DataFrame(columns=list(RULE_COLUMNS))

    rules = pd.DataFrame(rows).sort_values(["coverage", "area"], ascending=False, kind="stable").reset_index(drop=True)
    rules.insert(0, "rule", [f"Rule {i + 1}" for i in range(len(rules))])
    return rules[list(RULE_COLUMNS)]


def compute_disagreement_analysis(
    model_before: Any,
    model_after: Any,
    X: Any,
    X_scaled: Any,
    X_grid: Any = None,
    feature_names: Sequence[str] | None = None,
    scaler: Any = None,
    random_state: int | None = 42,
) -> DisagreementAnalysis:
    """Measure how often two classifiers disagree and describe where.

    The rate is measured on the given samples. The tree behind the rules is trained on `X_grid`
    when it is given, the points of a decision map taken back to the feature space, so that the
    rules describe the same regions as the map; otherwise it is trained on the samples.

    Args:
        model_before: Classifier fitted on the reference window.
        model_after: Classifier fitted on the detection window.
        X: Samples to evaluate, in the original units.
        X_scaled: The same samples as the classifiers expect them.
        X_grid: Points to train the tree on, as the classifiers expect them.
        feature_names: Names of the features. By default the columns of `X` when it is a data frame,
            `x0, x1, ...` otherwise.
        scaler: Fitted `MinMaxScaler` that produced `X_scaled`.
        random_state: Seed of the tree.

    Returns:
        The rate of disagreement, the rules and the tree.

    Examples:
        >>> analysis = compute_disagreement_analysis(model_before, model_after, X_after, X_after)
        >>> analysis.rate
        0.47
        >>> analysis.rules[["rule", "region", "coverage"]]
    """
    if feature_names is None:
        if isinstance(X, pd.DataFrame):
            feature_names = [str(column) for column in X.columns]
        else:
            feature_names = [f"x{i}" for i in range(np.asarray(X).shape[1])]

    X_scaled = np.asarray(X_scaled)
    differs = (model_before.predict(X_scaled) != model_after.predict(X_scaled)).astype(int)
    rate = float(np.mean(differs))
    if rate == 0:
        return DisagreementAnalysis(rate=0.0)

    if X_grid is not None:
        X_tree = np.asarray(X_grid)
        y_tree = (model_before.predict(X_tree) != model_after.predict(X_tree)).astype(int)
    else:
        X_tree, y_tree = X_scaled, differs

    tree = DecisionTreeClassifier(max_depth=4, min_samples_leaf=0.01, class_weight="balanced", random_state=random_state)
    tree.fit(X_tree, y_tree)
    rules = disagreement_rules(tree, feature_names, X=X, X_scaled=X_scaled, scaler=scaler)
    return DisagreementAnalysis(rate=rate, rules=rules, tree=tree)
