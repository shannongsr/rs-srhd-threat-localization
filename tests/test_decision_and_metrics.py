from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np


REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from rs_srhd_core import classification_metrics, predict_labels  # noqa: E402
from run_selector_robustness import metric_row  # noqa: E402


class DecisionRuleTests(unittest.TestCase):
    def test_reviewer_example_separates_rules(self) -> None:
        probability = np.array([[0.45, 0.30, 0.25]], dtype=float)
        risk_first = predict_labels(probability, 0.30, sitd=False)
        vetoed = predict_labels(
            probability, 0.30, sitd=False, decision_rule="argmax_veto"
        )
        self.assertEqual(risk_first.tolist(), [1])
        self.assertEqual(vetoed.tolist(), [0])

    def test_risk_threshold_precedes_subtype_assignment(self) -> None:
        probability = np.array(
            [
                [0.60, 0.21, 0.19],
                [0.45, 0.20, 0.35],
                [0.45, 0.275, 0.275],
            ],
            dtype=float,
        )
        prediction = predict_labels(probability, 0.50, sitd=False)
        self.assertEqual(prediction.tolist(), [0, 2, 1])

    def test_sitd_outputs_at_most_one_attack_per_trajectory(self) -> None:
        probability = np.array(
            [
                [0.60, 0.30, 0.10],
                [0.45, 0.25, 0.30],
                [0.20, 0.35, 0.45],
                [0.55, 0.15, 0.30],
            ],
            dtype=float,
        )
        prediction = predict_labels(probability, 0.50, sitd=True)
        self.assertEqual(prediction.tolist(), [0, 0, 2, 0])


class MetricDefinitionTests(unittest.TestCase):
    def test_exact_and_binary_recall_are_distinct(self) -> None:
        y = np.array([0, 1, 2, 0], dtype=int)
        prediction = np.array([0, 2, 2, 0], dtype=int)
        core = classification_metrics(y, prediction)
        selector = metric_row(y, prediction)
        self.assertAlmostEqual(core["attack_event_recall"], 0.5)
        self.assertAlmostEqual(core["attack_detection_recall"], 1.0)
        self.assertAlmostEqual(selector["exact_attack_event_recall"], 0.5)
        self.assertAlmostEqual(selector["attack_detection_recall"], 1.0)


if __name__ == "__main__":
    unittest.main()
