import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier


def _get_feature_bounds(feature_names, X_data=None):
    feature_mins = {}
    feature_maxs = {}
    if X_data is not None:
        if isinstance(X_data, pd.DataFrame):
            for col in feature_names:
                if col in X_data.columns:
                    feature_mins[col] = X_data[col].min()
                    feature_maxs[col] = X_data[col].max()
        else:
            for i, col in enumerate(feature_names):
                feature_mins[col] = X_data[:, i].min()
                feature_maxs[col] = X_data[:, i].max()
    return feature_mins, feature_maxs


def _get_unscaler_map_from_scaler(feature_names, scaler):
    """
    Extracts linear unscaling parameters (m, c) directly from a fitted MinMaxScaler.
    Formula: X_raw = X_scaled * (1/scale_) - (min_/scale_)
    So: m = 1/scale_, c = -min_/scale_
    """
    unscalers = {}

    # Safety check if scaler is fitted
    if not hasattr(scaler, "scale_") or not hasattr(scaler, "min_"):
        return {}

    # Vectorized calculation of slope (m) and intercept (c)
    m_vec = 1.0 / scaler.scale_
    c_vec = -scaler.min_ / scaler.scale_

    for i, name in enumerate(feature_names):
        if i < len(m_vec):
            unscalers[name] = (m_vec[i], c_vec[i])

    return unscalers


def _get_unscaler_map(feature_names, X_raw, X_scaled):
    unscalers = {}

    def get_col(X, idx, name):
        if isinstance(X, pd.DataFrame):
            return X[name].values if name in X.columns else None
        else:
            return X[:, idx] if idx < X.shape[1] else None

    for i, name in enumerate(feature_names):
        r_vals = get_col(X_raw, i, name)
        s_vals = get_col(X_scaled, i, name)
        if r_vals is not None and s_vals is not None and len(s_vals) > 1:
            try:
                if np.max(s_vals) != np.min(s_vals):
                    m, c = np.polyfit(s_vals, r_vals, 1)
                    unscalers[name] = (m, c)
                else:
                    unscalers[name] = (0, r_vals[0])
            except Exception:
                unscalers[name] = (1, 0)
    return unscalers


def _format_rule_bounds(path_tuples, feature_mins, feature_maxs):
    feature_bounds = {}
    for name, op, threshold in path_tuples:
        if name not in feature_bounds:
            mn = feature_mins.get(name, -np.inf)
            mx = feature_maxs.get(name, np.inf)
            feature_bounds[name] = [mn, mx]
        if op == "<=":
            feature_bounds[name][1] = min(feature_bounds[name][1], threshold)
        elif op == ">":
            feature_bounds[name][0] = max(feature_bounds[name][0], threshold)

    range_strings = []
    for name, bounds in feature_bounds.items():
        lower, upper = bounds
        lower_str = "(-∞" if lower == -np.inf else f"[{lower:.2f}"
        upper_str = "+∞)" if upper == np.inf else f"{upper:.2f}]"
        range_strings.append(f"{name} ∈ {lower_str}, {upper_str}")
    # A tree without splits (the classifiers disagree everywhere) yields one rule with no conditions
    return ",  ".join(range_strings) or "All points", len(feature_bounds)


def _drift_share(tree_, tree_classes, node):
    """Share of the node's training points on which the classifiers disagree (the tree is unweighted)."""
    if 1 not in tree_classes:
        return 0.0
    value = tree_.value[node][0]
    return value[list(tree_classes).index(1)] / value.sum()


def _all_drift(tree_, tree_classes):
    """For every node, whether all leaves below it predict disagreement."""
    all_drift = np.zeros(tree_.node_count, dtype=bool)
    # Children always have larger node ids than their parent, so one backward pass suffices
    for node in range(tree_.node_count - 1, -1, -1):
        if tree_.feature[node] == -2:
            all_drift[node] = _drift_share(tree_, tree_classes, node) > 0.5
        else:
            all_drift[node] = all_drift[tree_.children_left[node]] and all_drift[tree_.children_right[node]]
    return all_drift


def _recurse_rules(node, path_tuples, tree_, all_drift, feature_names, unscalers, on_rule):
    if all_drift[node]:
        # The highest node whose leaves all predict disagreement is one rule: splitting it further
        # changes no prediction and would only cut one region into several rules.
        on_rule(node, path_tuples)
        return
    if tree_.feature[node] == -2:
        return

    name = feature_names[tree_.feature[node]]
    threshold = tree_.threshold[node]
    if name in unscalers:
        m, c = unscalers[name]
        threshold = threshold * m + c

    for child, op in ((tree_.children_left[node], "<="), (tree_.children_right[node], ">")):
        _recurse_rules(child, path_tuples + [(name, op, threshold)], tree_, all_drift, feature_names, unscalers, on_rule)


def _rule_of_leaf(tree_, rule_node_ids):
    """Map every node id to the rule node above it, or -1 outside every rule."""
    rule_of = np.full(tree_.node_count, -1)
    for rule in rule_node_ids:
        stack = [rule]
        while stack:
            node = stack.pop()
            rule_of[node] = rule
            if tree_.feature[node] != -2:
                stack += [tree_.children_left[node], tree_.children_right[node]]
    return rule_of


def get_disagreement_table(tree, feature_names, X_raw=None, X_scaled=None, scaler=None, y_disagree=None):
    """Turn the disagreement tree's drift regions into a table of interval rules.

    A leaf predicts drift when most of its training points disagree, as in DeltaXplainer
    (Rida et al., 2023). A subtree whose leaves all predict drift becomes one rule, so the rules
    cover exactly the drift leaves without cutting one region into several rules.

    Args:
        tree: Fitted unweighted `DecisionTreeClassifier` on the disagreement labels (1 = disagree).
        feature_names: Feature names in column order.
        X_raw: Points in original units; their minimum and maximum close the open rule intervals.
        X_scaled: The same points as the tree sees them; they give each rule's samples and coverage.
        scaler: Fitted `MinMaxScaler` that maps thresholds back to original units.
        y_disagree: Disagreement labels of `X_scaled`; with them **Drift Conf.** is the share of the
            rule's points that disagree, otherwise the rule's training share.

    Returns:
        The rule table, sorted by coverage, and the rules' tree node ids in the table's order.
    """
    feature_mins, feature_maxs = _get_feature_bounds(feature_names, X_raw)
    unscalers = {}
    if scaler is not None:
        unscalers = _get_unscaler_map_from_scaler(feature_names, scaler)
    elif X_raw is not None and X_scaled is not None:
        unscalers = _get_unscaler_map(feature_names, X_raw, X_scaled)

    rules = []
    all_drift = _all_drift(tree.tree_, tree.classes_)
    _recurse_rules(0, [], tree.tree_, all_drift, feature_names, unscalers, lambda node, path: rules.append((node, path)))
    if not rules:
        return pd.DataFrame(columns=["No Drift Regions Found"]), []

    rule_of_point = None
    if X_scaled is not None:
        rule_of_point = _rule_of_leaf(tree.tree_, [node for node, _ in rules])[tree.apply(X_scaled)]
    y_disagree = None if y_disagree is None else np.asarray(y_disagree)

    rules_data = []
    for node, path_tuples in rules:
        rule, length = _format_rule_bounds(path_tuples, feature_mins, feature_maxs)
        n_real, coverage, conf = 0, 0.0, _drift_share(tree.tree_, tree.classes_, node)
        if rule_of_point is not None:
            in_rule = rule_of_point == node
            n_real = int(in_rule.sum())
            coverage = n_real / len(rule_of_point)
            if y_disagree is not None and n_real:
                conf = float(y_disagree[in_rule].mean())
        rules_data.append(
            {
                "Rule": rule,
                "Length": length,
                "Drift Conf.": f"{conf:.1%}",
                "Samples": n_real,
                "Coverage": f"{coverage:.1%}",
                "Node_ID": node,
                "_coverage": coverage,
            }
        )

    df = pd.DataFrame(rules_data).sort_values(by="_coverage", ascending=False, kind="stable").reset_index(drop=True)
    df["Rule Label"] = [f"Rule {i + 1}" for i in range(len(df))]
    df = df[["Rule Label", "Rule", "Length", "Drift Conf.", "Samples", "Coverage", "Node_ID"]]
    return df, df["Node_ID"].tolist()


def compute_disagreement_analysis(
    clf_pre,
    clf_post,
    X_eval_raw,
    X_eval_scaled,
    feature_names=None,
    scaler=None,
    min_samples_leaf=0.025,
    test_size=0.3,
    random_state=42,
):
    """Describe where the pre-drift and post-drift classifiers disagree as interval rules.

    Follows DeltaXplainer (Rida et al., 2023, arXiv:2309.17095): an unweighted decision tree is
    trained on real points labelled by whether the two classifiers disagree, its only constraint
    is the minimum leaf size, and its leaves where most points disagree are the drift regions.
    Every rule is a conjunction of intervals on the original features. The rules describe the
    data, not the 2D map: a box on many features usually has no counterpart on a projection.

    Args:
        clf_pre: Classifier trained before the drift.
        clf_post: Classifier trained after the drift.
        X_eval_raw: Points in original units, normally both windows together.
        X_eval_scaled: The same points as the classifiers see them.
        feature_names: Feature names in column order.
        scaler: Fitted `MinMaxScaler` that maps rule thresholds back to original units.
        min_samples_leaf: Minimum share of the training points per leaf, so each rule covers at
            least this share; larger values give fewer, shorter rules.
        test_size: Share of the points held out to measure the rules' fidelity.
        random_state: Seed of the train/test split and the tree.

    Returns:
        Dictionary with `drift_rate` (share of points that disagree), `disagreement_table`,
        `rule_node_ids` (the tree node of each rule, in the table's order), `viz_tree` and
        `fidelity` (held-out `precision`, `recall`, `accuracy`; `n_rules`, `mean_rule_length`,
        `mean_coverage`), or `None` values when nothing disagrees.
    """
    if feature_names is None:
        if hasattr(X_eval_raw, "columns"):
            feature_names = list(X_eval_raw.columns)
        else:
            feature_names = [f"Feature {i}" for i in range(X_eval_raw.shape[1])]

    X_eval_scaled = np.asarray(X_eval_scaled)
    y_disagree = (clf_pre.predict(X_eval_scaled) != clf_post.predict(X_eval_scaled)).astype(int)
    drift_rate = float(np.mean(y_disagree))

    if drift_rate == 0:
        return {
            "drift_rate": 0.0,
            "disagreement_table": None,
            "rule_node_ids": [],
            "viz_tree": None,
            "fidelity": None,
        }

    idx = np.arange(len(y_disagree))
    stratify = y_disagree if np.bincount(y_disagree, minlength=2).min() >= 2 else None
    train_idx, test_idx = train_test_split(idx, test_size=test_size, random_state=random_state, stratify=stratify)

    viz_tree = DecisionTreeClassifier(min_samples_leaf=min_samples_leaf, random_state=random_state)
    viz_tree.fit(X_eval_scaled[train_idx], y_disagree[train_idx])

    df_rules, rule_node_ids = get_disagreement_table(
        viz_tree,
        feature_names,
        X_raw=X_eval_raw,
        X_scaled=X_eval_scaled,
        scaler=scaler,
        y_disagree=y_disagree,
    )

    rule_of = _rule_of_leaf(viz_tree.tree_, rule_node_ids)
    covered = rule_of[viz_tree.apply(X_eval_scaled[test_idx])] >= 0
    y_test = y_disagree[test_idx]
    true_pos = int((covered & (y_test == 1)).sum())
    fidelity = {
        "precision": float(true_pos / covered.sum()) if covered.sum() else float("nan"),
        "recall": float(true_pos / (y_test == 1).sum()) if (y_test == 1).sum() else float("nan"),
        "accuracy": float(np.mean(covered == (y_test == 1))),
        "n_rules": len(rule_node_ids),
        "mean_rule_length": float(df_rules["Length"].mean()) if rule_node_ids else float("nan"),
        "mean_coverage": float(np.mean(rule_of[viz_tree.apply(X_eval_scaled)] >= 0)) / len(rule_node_ids)
        if rule_node_ids
        else float("nan"),
    }

    return {
        "drift_rate": drift_rate,
        "disagreement_table": df_rules,
        "rule_node_ids": rule_node_ids,
        "viz_tree": viz_tree,
        "fidelity": fidelity,
    }
