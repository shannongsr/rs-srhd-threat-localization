from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from rs_srhd_core import classification_metrics, predict_labels


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo-root", type=Path, default=Path("."))
    parser.add_argument(
        "--input",
        type=Path,
        default=Path("results/matched_controls/matched_control_event_predictions.csv"),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("results/round2_diagnostics/fixed_threshold_rule_audit.csv"),
    )
    args = parser.parse_args()

    source = args.input if args.input.is_absolute() else args.repo_root / args.input
    output = args.output if args.output.is_absolute() else args.repo_root / args.output
    events = pd.read_csv(source)
    rows: list[dict[str, object]] = []

    for (split, variant, seed), group in events.groupby(["split", "variant", "seed"]):
        group = group.sort_values(["trajectory_index", "event_position"])
        thresholds = group.threshold.unique()
        if len(thresholds) != 1:
            raise AssertionError(f"Expected one threshold for {split}/{variant}/{seed}")
        probability = group[["p_benign", "p_stealthy", "p_destructive"]].to_numpy()
        y = group.y_true.to_numpy(dtype=int)
        threshold = float(thresholds[0])
        old = predict_labels(
            probability, threshold, sitd=True, decision_rule="argmax_veto"
        )
        corrected = predict_labels(
            probability, threshold, sitd=True, decision_rule="risk_first"
        )
        old_metrics = classification_metrics(y, old)
        corrected_metrics = classification_metrics(y, corrected)
        row: dict[str, object] = {
            "split": split,
            "variant": variant,
            "seed": int(seed),
            "threshold_held_fixed": threshold,
            "changed_labels": int((old != corrected).sum()),
        }
        for metric in (
            "macro_f1",
            "attack_event_recall",
            "attack_detection_recall",
            "benign_event_fpr",
            "risk_utility",
        ):
            row[f"argmax_veto_{metric}"] = old_metrics[metric]
            row[f"risk_first_{metric}"] = corrected_metrics[metric]
            row[f"delta_{metric}"] = corrected_metrics[metric] - old_metrics[metric]
        rows.append(row)

    audit = pd.DataFrame(rows).sort_values(["variant", "split", "seed"])
    output.parent.mkdir(parents=True, exist_ok=True)
    audit.to_csv(output, index=False)
    print(audit.to_string(index=False))
    print(
        "\nDiagnostic only: thresholds and fitted probabilities are held fixed. "
        "Final results require validation reselection and full regeneration."
    )


if __name__ == "__main__":
    main()
