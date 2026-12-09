"""Feature importance with text labels, several classes and a class that disappears."""

import unittest

import numpy as np
import pandas as pd

from stride.models import MLPModel, RandomForestModel
from stride.xai.importance import AbstainStrategy, FeatureImportanceExplainer

FEATURES = ["f0", "f1", "f2", "f3"]


class TestFeatureImportanceCategoricalTarget(unittest.TestCase):
    def setUp(self):
        rng = np.random.RandomState(42)
        n = 90

        # Before the drift: three classes with text labels.
        X_before = rng.normal(loc=0.0, scale=1.0, size=(n, 4))
        X_before[:30, 0] -= 2.0
        X_before[60:, 0] += 2.0
        y_before = np.array(["Aedes_aegypti_female"] * 30 + ["Aedes_albopictus_female"] * 30 + ["Aedes_albopictus_male"] * 30)

        # After the drift: one class is left, shifted along f0.
        X_after = rng.normal(loc=[3.0, 0.0, 0.0, 0.0], scale=1.0, size=(n, 4))
        y_after = np.array(["Aedes_albopictus_female"] * n)

        self.windows = (
            pd.DataFrame(X_before, columns=FEATURES),
            pd.Series(y_before, name="class_name"),
            pd.DataFrame(X_after, columns=FEATURES),
            pd.Series(y_after, name="class_name"),
        )

    def test_drift_importance_with_text_labels(self):
        explainer = FeatureImportanceExplainer(model=RandomForestModel(n_estimators=10, random_state=42), analyses="drift")
        explanation = explainer.explain(*self.windows)

        self.assertEqual(explanation.to_frame("drift_importance")["feature"].tolist(), FEATURES)
        self.assertGreater(explanation.details["discriminator_accuracy"], 0.7)
        self.assertIsInstance(explanation.details["target_importance"], float)
        self.assertEqual(len(explainer.classes_), 3)

    def test_drift_importance_with_text_labels_and_abstention(self):
        explainer = FeatureImportanceExplainer(
            model=MLPModel(max_iter=50, random_state=42),
            analyses="drift",
            abstain_strategy=AbstainStrategy.CONFIDENCE_THRESHOLD,
            tau=0.15,
            min_samples=10,
        )
        explanation = explainer.explain(*self.windows)

        self.assertEqual(len(explanation.to_frame("drift_importance")), 4)
        self.assertEqual(explanation.details["drift_locus"].shape, (180,))

    def test_predictive_importance_with_several_classes_and_a_single_class(self):
        explainer = FeatureImportanceExplainer(
            model=RandomForestModel(n_estimators=10, random_state=42), analyses="predictive"
        )
        explanation = explainer.explain(*self.windows)
        table = explanation.to_frame("predictive_importance")

        self.assertEqual(len(table), 4)
        self.assertEqual(explanation.details["accuracy_after"], 1.0)
        # A model of a single class relies on no feature.
        self.assertTrue((table["importance_after"] == 0).all())
        self.assertEqual(table.loc[table["importance_before"].idxmax(), "feature"], "f0")


if __name__ == "__main__":
    unittest.main()
