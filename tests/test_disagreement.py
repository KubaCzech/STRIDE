import unittest

import numpy as np

from stride.xai.boundary.disagreement import compute_disagreement_analysis


class _Classifier:
    def __init__(self, predict):
        self._predict = predict

    def predict(self, X):
        return self._predict(np.asarray(X))


def _threshold(t):
    return _Classifier(lambda X: (X[:, 0] > t).astype(int))


def _constant(label):
    return _Classifier(lambda X: np.full(len(X), label))


def _lookup(X, labels):
    """Classifier that answers the given label for each known point."""
    table = {tuple(x): int(label) for x, label in zip(X, labels)}
    return _Classifier(lambda Z: np.array([table[tuple(z)] for z in Z]))


def _drift_leaves(tree):
    t = tree.tree_
    disagree = list(tree.classes_).index(1)
    return [n for n in range(t.node_count) if t.feature[n] == -2 and t.value[n][0][disagree] / t.value[n][0].sum() > 0.5]


class TestDisagreementRules(unittest.TestCase):
    """The classifiers disagree only in the band 0.4 < x0 <= 0.6; x1 and x2 are noise."""

    def setUp(self):
        rng = np.random.RandomState(0)
        self.feature_names = ["x0", "x1", "x2"]
        self.X = rng.rand(2000, 3)
        self.disagree = (self.X[:, 0] > 0.4) & (self.X[:, 0] <= 0.6)
        # Right of x0 = 0.5 every point disagrees where x1 > 0.5 and 90% elsewhere: the tree splits on
        # x1 to separate the two shares, but both sides predict disagreement, so they are one region.
        noise = np.random.RandomState(1).rand(len(self.X))
        self.two_leaf_region = (self.X[:, 0] > 0.5) & ((self.X[:, 1] > 0.5) | (noise < 0.9))

    def _analyze(self, clf_pre=None, clf_post=None):
        return compute_disagreement_analysis(
            clf_pre or _threshold(0.4),
            clf_post or _threshold(0.6),
            X_eval_raw=self.X,
            X_eval_scaled=self.X,
            feature_names=self.feature_names,
        )

    def test_tree_learns_from_the_training_share_of_the_real_points(self):
        tree = self._analyze()["viz_tree"]

        self.assertEqual(tree.tree_.n_node_samples[0], int(len(self.X) * 0.7))
        self.assertGreater(tree.feature_importances_[0], 0.9)

    def test_band_becomes_one_rule_with_full_fidelity(self):
        res = self._analyze()
        table = res["disagreement_table"]

        self.assertEqual(len(table), 1)
        self.assertEqual(table.iloc[0]["Rule"], "x0 ∈ [0.40, 0.60]")
        self.assertEqual(table.iloc[0]["Length"], 1)
        self.assertEqual(table.iloc[0]["Drift Conf."], "100.0%")
        # Held-out points can fall between the training points the split threshold sits between
        self.assertGreater(res["fidelity"]["precision"], 0.97)
        self.assertGreater(res["fidelity"]["recall"], 0.97)

    def test_rule_metrics_come_from_the_real_points(self):
        res = self._analyze(clf_pre=_constant(0), clf_post=_lookup(self.X, self.two_leaf_region))
        paths = res["viz_tree"].decision_path(self.X).toarray()

        for _, row in res["disagreement_table"].iterrows():
            in_rule = paths[:, row["Node_ID"]] == 1
            self.assertEqual(row["Samples"], int(in_rule.sum()))
            self.assertEqual(row["Coverage"], f"{in_rule.mean():.1%}")
            self.assertEqual(row["Drift Conf."], f"{self.two_leaf_region[in_rule].mean():.1%}")

    def test_drift_leaves_under_one_node_merge_into_one_rule(self):
        res = self._analyze(clf_pre=_constant(0), clf_post=_lookup(self.X, self.two_leaf_region))

        self.assertGreaterEqual(len(_drift_leaves(res["viz_tree"])), 2)
        self.assertEqual(len(res["disagreement_table"]), 1)
        self.assertEqual(res["disagreement_table"].iloc[0]["Rule"], "x0 ∈ [0.50, 1.00]")

    def test_merging_keeps_the_points_the_drift_leaves_cover(self):
        res = self._analyze(clf_pre=_constant(0), clf_post=_lookup(self.X, self.two_leaf_region))

        in_drift_leaf = np.isin(res["viz_tree"].apply(self.X), _drift_leaves(res["viz_tree"]))
        self.assertEqual(res["disagreement_table"]["Samples"].sum(), int(in_drift_leaf.sum()))

    def test_scattered_minority_disagreement_gives_no_rules(self):
        flip = np.random.RandomState(1).rand(len(self.X)) < 0.1

        res = self._analyze(clf_pre=_constant(0), clf_post=_lookup(self.X, flip))

        self.assertGreater(res["drift_rate"], 0.05)
        self.assertEqual(res["rule_node_ids"], [])
        self.assertEqual(res["fidelity"]["n_rules"], 0)

    def test_disagreement_everywhere_is_one_rule_covering_all_points(self):
        res = self._analyze(clf_pre=_constant(0), clf_post=_constant(1))

        table = res["disagreement_table"]
        self.assertEqual(len(table), 1)
        self.assertEqual(table.iloc[0]["Rule"], "All points")
        self.assertEqual(table.iloc[0]["Coverage"], "100.0%")

    def test_no_disagreement_returns_no_tree(self):
        res = self._analyze(clf_pre=_threshold(0.5), clf_post=_threshold(0.5))

        self.assertEqual(res["drift_rate"], 0.0)
        self.assertIsNone(res["viz_tree"])
        self.assertIsNone(res["fidelity"])


if __name__ == "__main__":
    unittest.main()
