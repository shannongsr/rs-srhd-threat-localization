"""Consistency checks for the distributed estimates, without encoder downloads."""
from pathlib import Path
import sys
import unittest

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from rs_srhd_core import predict_labels

RESULTS = ROOT / "results_round2"


class ReleaseTests(unittest.TestCase):
    def test_saved_decisions(self):
        frame = pd.read_csv(RESULTS / "matched_controls/matched_control_event_predictions.csv")
        self.assertEqual(len(frame), 11500)
        for key, block in frame.groupby(["split", "variant", "seed"]):
            block = block.sort_values(["trajectory_index", "event_position"])
            self.assertEqual(block.threshold.nunique(), 1)
            p = block[["p_benign", "p_stealthy", "p_destructive"]].to_numpy()
            cut = block.threshold.iloc[0]
            risk = p[:, 1:].sum(1).reshape(-1, 4)
            idx = 4 * np.arange(len(risk)) + risk.argmax(1)
            idx = idx[risk.max(1) >= cut]
            expected = np.zeros(len(p), dtype=int)
            expected[idx] = 1 + (p[idx, 2] > p[idx, 1])
            np.testing.assert_array_equal(predict_labels(p, cut, sitd=True), expected)
            np.testing.assert_array_equal(block.prediction, expected, err_msg=str(key))

    def test_baseline_alignment_and_scores(self):
        folder = RESULTS / "fair_baselines"
        ref = pd.read_csv(RESULTS / "main_pipeline/selected_event_predictions.csv")
        frame = pd.read_csv(folder / "fair_baseline_event_predictions.csv")
        keys = ["split", "model", "seed", "decoder"]
        scores = pd.read_csv(folder / "fair_baseline_results.csv").set_index(keys)
        self.assertEqual(len(scores), 360)
        self.assertEqual(frame.groupby(keys).ngroups, 360)
        for key, block in frame.groupby(keys):
            block = block.sort_values("event_index")
            truth = ref[ref.split == key[0]].sort_values("event_index")
            for col in ("event_index", "group", "y_true"):
                np.testing.assert_array_equal(block[col], truth[col])
            y, pred = block.y_true.to_numpy(), block.prediction.to_numpy()
            hit = y > 0
            values = [f1_score(y, pred, average="macro"), (pred[hit] == y[hit]).mean(),
                      (pred[hit] > 0).mean(), (pred[~hit] > 0).mean()]
            names = ["macro_f1", "attack_event_recall", "attack_detection_recall", "benign_event_fpr"]
            np.testing.assert_allclose(values, scores.loc[key, names].astype(float), atol=1e-12)


if __name__ == "__main__":
    unittest.main()
