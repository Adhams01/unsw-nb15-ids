"""Focused regression tests for the intrusion-detection pipeline."""

import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from config import SEED
from errors import compute_error_analysis
from gui_session import Session
from metrics import binary_metrics, multiclass_metrics
from models import build_models, class_scores
from multiclass import _align_class_scores
from tuning import bootstrap_ci


class MetricTests(unittest.TestCase):
    def test_binary_known_counts_and_scores(self):
        result = binary_metrics([0, 1, 1, 0], [0, 1, 0, 1], [0.1, 0.9, 0.4, 0.8])
        self.assertEqual(
            (result["TN"], result["FP"], result["FN"], result["TP"]), (1, 1, 1, 1)
        )
        self.assertEqual(result["f1"], 0.5)
        self.assertEqual(result["roc_auc"], 0.75)

    def test_invalid_binary_values_are_rejected_before_cast(self):
        for labels, predictions in [([0, 0.5], [0, 1]), ([0, 1], [0, 2])]:
            with (
                self.subTest(labels=labels, predictions=predictions),
                self.assertRaises(ValueError),
            ):
                binary_metrics(labels, predictions)

    def test_multiclass_macro_average_uses_complete_class_list(self):
        result = multiclass_metrics(["a", "b"], ["a", "a"], labels=["a", "b", "c"])
        self.assertAlmostEqual(result["macro_f1"], 2 / 9)


class MulticlassScoreTests(unittest.TestCase):
    def test_missing_class_columns_are_aligned(self):
        class Dummy:
            classes_ = np.array(["a", "c"])

            def predict_proba(self, X):
                return np.tile([[0.2, 0.8]], (len(X), 1))

        aligned = _align_class_scores(Dummy(), np.zeros((2, 1)), ["a", "b", "c"])
        np.testing.assert_allclose(aligned, [[0.2, 0, 0.8], [0.2, 0, 0.8]])

    def test_binary_margin_scores_are_normalized(self):
        class Dummy:
            classes_ = np.array([0, 1])

            def decision_function(self, X):
                return np.array([-1.0, 1.0])

        scores = class_scores(Dummy(), np.zeros((2, 1)))
        np.testing.assert_allclose(scores.sum(axis=1), [1, 1])

    def test_randomized_models_use_configured_seed(self):
        models = build_models()
        for name in (
            "Logistic Regression",
            "Linear SVM",
            "Decision Tree",
            "Random Forest",
        ):
            self.assertEqual(models[name].random_state, SEED, name)


class ErrorAndBootstrapTests(unittest.TestCase):
    def test_error_counts_and_invalid_shapes(self):
        labels = np.array([0, 1, 0, 1])
        scores = np.array([[0.1, 0.2], [0.8, 0.7], [0.9, 0.8], [0.2, 0.1]])
        result, _ = compute_error_analysis(
            labels, scores, 0.5, np.array(["Normal", "Exploits", "Normal", "Exploits"])
        )
        self.assertEqual(result["missed_attacks"], 1)
        self.assertEqual(result["false_alarms"], 1)
        with self.assertRaises(ValueError):
            compute_error_analysis(labels, scores[:2], 0.5, ["Normal"] * 4)

    def test_bootstrap_is_reproducible_and_validates_inputs(self):
        labels = np.array([0, 1, 0, 1])
        scores = np.array([0.1, 0.9, 0.2, 0.8])
        first = bootstrap_ci(labels, scores, 0.5, n=20)
        second = bootstrap_ci(labels, scores, 0.5, n=20)
        self.assertEqual(first, second)
        with self.assertRaises(ValueError):
            bootstrap_ci(labels, scores[:2], 0.5, n=2)


class CustomDataValidationTests(unittest.TestCase):
    def test_cross_split_feature_duplicate_is_rejected(self):
        with tempfile.TemporaryDirectory(dir=ROOT / "results") as temporary:
            root = Path(temporary)
            train_path = root / "train.csv"
            test_path = root / "test.csv"
            pd.DataFrame({"x": [0, 1, 2, 3], "label": [0, 0, 1, 1]}).to_csv(
                train_path, index=False
            )
            pd.DataFrame({"x": [3, 4, 5, 6], "label": [0, 1, 0, 1]}).to_csv(
                test_path, index=False
            )
            with self.assertRaisesRegex(ValueError, "identical feature rows"):
                Session().run_custom(train_path, test_path)


if __name__ == "__main__":
    unittest.main()
