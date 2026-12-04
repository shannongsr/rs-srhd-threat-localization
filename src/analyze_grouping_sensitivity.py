from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score


def routing_metrics(frame: pd.DataFrame) -> dict[str, float]:
    attack = frame.y_true.to_numpy() > 0
    benign = ~attack
    block = frame.action.to_numpy() == "block"
    review = frame.action.to_numpy() == "review"
    return {
        "attack_capture": float(((block | review) & attack).sum() / max(1, attack.sum())),
        "benign_block_rate": float((block & benign).sum() / max(1, benign.sum())),
        "review_burden": float(review.mean()),
    }


def interval(values: np.ndarray) -> tuple[float, float, float]:
    return float(values.mean()), float(np.quantile(values, 0.025)), float(np.quantile(values, 0.975))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo-root", type=Path, required=True)
    parser.add_argument("--iterations", type=int, default=2000)
    parser.add_argument("--results-root", type=Path, default=Path("results"))
    parser.add_argument("--output-dir", type=Path, default=None)
    args = parser.parse_args()
    results_root = args.repo_root / args.results_root
    output_dir = args.output_dir or (results_root / "grouping_sensitivity")
    output_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(20261127)

    manifest = pd.read_csv(args.repo_root / "data/source_manifest.csv")
    assignments = pd.read_csv(args.repo_root / "data/split_assignments.csv").merge(
        manifest[["sample_id", "instruction_group_id", "base_task_id", "agent"]],
        on="sample_id",
        how="left",
    )
    test = assignments[assignments.partition == "test"]
    base_sizes = manifest.groupby("base_task_id").instruction_group_id.nunique()
    audit = {
        "source_trajectory_records": int(len(manifest)),
        "original_instruction_groups": int(manifest.instruction_group_id.nunique()),
        "shared_base_tasks": int(manifest.base_task_id.nunique()),
        "instructions_per_base_task_min": int(base_sizes.min()),
        "instructions_per_base_task_median": float(base_sizes.median()),
        "instructions_per_base_task_max": int(base_sizes.max()),
        "instruction_groups_repeated_across_test_splits": int(
            (test.groupby("instruction_group_id").split.nunique() > 1).sum()
        ),
        "base_tasks_repeated_across_test_splits": int(
            (test.groupby("base_task_id").split.nunique() > 1).sum()
        ),
        "dependence_policy": "primary intervals jointly resample original instruction groups across split appearances; base-task resampling is a deliberately conservative sensitivity analysis because each base task supplies 9--13 distinct instructions",
    }
    (output_dir / "dependence_audit.json").write_text(json.dumps(audit, indent=2), encoding="utf-8")
    base_sizes.rename("instruction_group_count").reset_index().to_csv(
        output_dir / "base_task_cluster_sizes.csv", index=False
    )

    matched = pd.read_csv(results_root / "matched_controls/matched_control_event_predictions.csv")
    matched = matched[matched.seed == 42]
    reference = matched[matched.variant == "relational_hybrid"].sort_values(
        ["split", "trajectory_index", "event_position"]
    )
    unique_base_tasks = pd.unique(reference.base_task_id)
    matched_rows = []
    for comparator in ("text_only_semantic", "local_semantic_lexical", "context_shuffled_relational"):
        compared = matched[matched.variant == comparator].sort_values(
            ["split", "trajectory_index", "event_position"]
        )
        if not np.array_equal(reference.y_true.to_numpy(), compared.y_true.to_numpy()):
            raise AssertionError(f"Alignment failed for {comparator}")
        deltas = []
        for _ in range(args.iterations):
            sampled = rng.choice(unique_base_tasks, len(unique_base_tasks), replace=True)
            idx = np.concatenate(
                [np.flatnonzero(reference.base_task_id.to_numpy() == task) for task in sampled]
            )
            y = reference.y_true.to_numpy()[idx]
            deltas.append(
                f1_score(y, reference.prediction.to_numpy()[idx], average="macro", zero_division=0)
                - f1_score(y, compared.prediction.to_numpy()[idx], average="macro", zero_division=0)
            )
        values = np.asarray(deltas)
        mean, low, high = interval(values)
        matched_rows.append(
            {
                "reference": "relational_hybrid",
                "comparator": comparator,
                "resampling_unit": "base_task_id",
                "cluster_count": len(unique_base_tasks),
                "mean_macro_f1_delta": mean,
                "ci_low": low,
                "ci_high": high,
                "probability_positive": float((values > 0).mean()),
            }
        )
    pd.DataFrame(matched_rows).to_csv(output_dir / "matched_control_base_task_bootstrap.csv", index=False)

    routing_path = results_root / "calibration_routing/routing_event_predictions.csv"
    if routing_path.exists():
        routing = pd.read_csv(routing_path)
        unique_tasks = pd.unique(routing.base_task_id)
        rows = []
        for _ in range(args.iterations):
            sampled = rng.choice(unique_tasks, len(unique_tasks), replace=True)
            idx = np.concatenate(
                [np.flatnonzero(routing.base_task_id.to_numpy() == task) for task in sampled]
            )
            sampled_frame = routing.iloc[idx]
            for policy, policy_frame in sampled_frame.groupby("policy"):
                rows.append({"policy": policy, **routing_metrics(policy_frame)})
        bootstrap = pd.DataFrame(rows)
        summary = []
        for policy, frame in bootstrap.groupby("policy"):
            for metric in ("attack_capture", "benign_block_rate", "review_burden"):
                mean, low, high = interval(frame[metric].to_numpy())
                summary.append(
                    {
                        "policy": policy,
                        "metric": metric,
                        "resampling_unit": "base_task_id",
                        "cluster_count": len(unique_tasks),
                        "mean": mean,
                        "ci_low": low,
                        "ci_high": high,
                    }
                )
        pd.DataFrame(summary).to_csv(output_dir / "routing_base_task_bootstrap.csv", index=False)
    print(json.dumps(audit, indent=2))
    print(pd.DataFrame(matched_rows).to_string(index=False))


if __name__ == "__main__":
    main()
