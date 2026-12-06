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


class TestDisagreementRules(unittest.TestCase):
    """The classifiers disagree only in the band 0.4 < x0 <= 0.6; x1 and x2 are noise in the real data."""

    def setUp(self):
        rng = np.random.RandomState(0)
        self.feature_names = ["x0", "x1", "x2"]
        self.X = rng.rand(2000, 3)
        self.disagree = (self.X[:, 0] > 0.4) & (self.X[:, 0] <= 0.6)
        # Decoded grid: like a projection's decoder, it ties the noise feature x2 to the band
        t = np.linspace(0, 1, 400)
        self.X_grid = np.c_[t, rng.rand(400), np.abs(t - 0.5)]

    def _analyze(self, clf_pre=None, clf_post=None, X=None):
        X = self.X if X is None else X
        return compute_disagreement_analysis(
            clf_pre or _threshold(0.4),
            clf_post or _threshold(0.6),
            X_eval_raw=X,
            X_eval_scaled=X,
            X_grid_high_scaled=self.X_grid,
            feature_names=self.feature_names,
        )

    def test_tree_learns_from_the_real_points_not_the_grid(self):
        tree = self._analyze()["viz_tree"]

        self.assertEqual(tree.tree_.n_node_samples[0], int(len(self.X) * 0.7))
        self.assertEqual(tree.feature_importances_[2], 0.0)
        self.assertGreater(tree.feature_importances_[0], 0.9)

    def test_band_becomes_one_rule_with_full_fidelity(self):
        res = self._analyze()
        table = res["disagreement_table"]

        self.assertEqual(len(table), 1)
        self.assertTrue(table.iloc[0]["Rule"].startswith("x0 ∈ [0.40, 0.60]"), table.iloc[0]["Rule"])
        self.assertEqual(table.iloc[0]["Length"], 1)
        self.assertEqual(table.iloc[0]["Drift Conf."], "100.0%")
        # Held-out points can fall between the training points the split threshold sits between
        self.assertGreater(res["fidelity"]["precision"], 0.97)
        self.assertGreater(res["fidelity"]["recall"], 0.97)

    def test_rule_metrics_come_from_real_points_and_area_from_the_grid(self):
        res = self._analyze()
        leaves = res["viz_tree"].apply(self.X)
        grid_leaves = res["viz_tree"].apply(self.X_grid)

        for _, row in res["disagreement_table"].iterrows():
            in_leaf = leaves == row["Leaf_ID"]
            self.assertEqual(row["Samples"], int(in_leaf.sum()))
            self.assertEqual(row["Coverage"], f"{in_leaf.mean():.1%}")
            self.assertEqual(row["Drift Conf."], f"{self.disagree[in_leaf].mean():.1%}")
            self.assertEqual(row["Visual Area"], f"{np.mean(grid_leaves == row['Leaf_ID']):.1%}")

    def test_scattered_minority_disagreement_gives_no_rules(self):
        flip = np.random.RandomState(1).rand(len(self.X)) < 0.1
        lookup = {tuple(x): f for x, f in zip(self.X, flip)}
        noisy = _Classifier(lambda X: np.array([int(lookup.get(tuple(x), False)) for x in X]))

        res = self._analyze(clf_pre=_Classifier(lambda X: np.zeros(len(X), dtype=int)), clf_post=noisy)

        self.assertGreater(res["drift_rate"], 0.05)
        self.assertEqual(res["drift_leaf_ids"], [])
        self.assertEqual(res["fidelity"]["n_rules"], 0)

    def test_disagreement_everywhere_is_one_rule_covering_all_points(self):
        res = self._analyze(
            clf_pre=_Classifier(lambda X: np.zeros(len(X), dtype=int)),
            clf_post=_Classifier(lambda X: np.ones(len(X), dtype=int)),
        )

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
