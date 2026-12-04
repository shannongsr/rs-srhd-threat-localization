from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import wasserstein_distance
from sentence_transformers import SentenceTransformer
from sklearn.metrics import f1_score, precision_score, recall_score

from rs_srhd_core import (
    encode_frame,
    fit_lexical_transformer,
    fit_model,
    predict_labels,
    predict_probability,
    root_group,
    select_threshold as core_select_threshold,
    variant_features,
)
from run_matched_controls import frames_for_split


ENCODERS = {
    "MiniLM": "sentence-transformers/all-MiniLM-L6-v2",
    "MPNet": "sentence-transformers/all-mpnet-base-v2",
    "BGE": "BAAI/bge-base-en-v1.5",
}
HEADS = {
    ("MiniLM", "A"): "hierarchical", ("MiniLM", "B"): "hierarchical", ("MiniLM", "C"): "hierarchical",
    ("MPNet", "A"): "hierarchical", ("MPNet", "B"): "hierarchical", ("MPNet", "C"): "hierarchical",
    ("BGE", "A"): "hierarchical", ("BGE", "B"): "hierarchical", ("BGE", "C"): "direct",
}
FEATURE_VARIANT = {"A": "relational_hybrid", "B": "relational_hybrid", "C": "local_semantic_surface"}
C_GRID = (0.03, 0.1, 0.3, 1.0, 3.0, 10.0)


def tune_fixed_head(
    head: str,
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_valid: np.ndarray,
    y_valid: np.ndarray,
) -> tuple[dict[str, object], float, float]:
    choices = []
    for c_value in C_GRID:
        model = fit_model(head, x_train, y_train, c_value, 42)
        probability = predict_probability(model, x_valid)
        threshold, metrics = core_select_threshold(y_valid, probability, sitd=True)
        choices.append((metrics["macro_f1"], metrics["risk_utility"], -c_value, -threshold, model))
    best = max(choices, key=lambda row: row[:4])
    return best[4], -best[2], -best[3]


def metric_row(y: np.ndarray, pred: np.ndarray) -> dict[str, float]:
    attack = y > 0
    benign = ~attack
    return {
        "macro_f1": float(f1_score(y, pred, average="macro", zero_division=0)),
        "exact_attack_event_recall": float(((pred == y) & attack).sum() / max(1, attack.sum())),
        "attack_detection_recall": float(recall_score(attack, pred > 0, zero_division=0)),
        "attack_precision": float(precision_score(attack, pred > 0, zero_division=0)),
        "benign_event_fpr": float(((pred > 0) & benign).sum() / max(1, benign.sum())),
    }


def select_threshold(y: np.ndarray, probability: np.ndarray, alpha: float = 0.10) -> float:
    best: tuple[float, float] | None = None
    for threshold in np.arange(0.300, 1.000, 0.001):
        pred = predict_labels(probability, float(threshold), sitd=True)
        benign = y == 0
        fpr = float(((pred > 0) & benign).sum() / max(1, benign.sum()))
        if fpr > alpha:
            continue
        score = float(f1_score(y, pred, average="macro", zero_division=0))
        key = (score, -float(threshold))
        if best is None or key > best:
            best = key
    if best is None:
        raise RuntimeError("No feasible threshold")
    return -best[1]


def grouped_event_indices(frame: pd.DataFrame, sampled_groups: np.ndarray) -> np.ndarray:
    groups = frame.sample_id.map(root_group).to_numpy()
    rows = np.concatenate([np.flatnonzero(groups == group) for group in sampled_groups])
    return (rows[:, None] * 4 + np.arange(4)[None, :]).reshape(-1)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--device", default="mps")
    parser.add_argument("--replicates", type=int, default=300)
    parser.add_argument("--validation-bootstrap", type=int, default=2000)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    frames = {split: frames_for_split(args.repo_root / "data", split) for split in ("A", "B", "C")}
    outputs: dict[tuple[str, str, str], dict[str, object]] = {}
    validation_rows: list[dict[str, object]] = []

    for expert, encoder_name in ENCODERS.items():
        encoder = SentenceTransformer(encoder_name, device=args.device)
        for split in ("A", "B", "C"):
            encoded = {part: encode_frame(frame, encoder) for part, frame in frames[split].items()}
            lexical_transformer = fit_lexical_transformer(frames[split]["train"])
            lexical = {part: lexical_transformer.transform(frame) for part, frame in frames[split].items()}
            variant = FEATURE_VARIANT[split]
            features = {
                part: variant_features(encoded[part][0], encoded[part][2], lexical[part], variant)
                for part in frames[split]
            }
            labels = {part: encoded[part][1].reshape(-1) for part in frames[split]}
            model, c_value, threshold = tune_fixed_head(
                HEADS[(expert, split)],
                features["train"], labels["train"], features["valid"], labels["valid"],
            )
            valid_probability = predict_probability(model, features["valid"])
            test_probability = predict_probability(model, features["test"])
            valid_labels = labels["valid"]
            test_labels = labels["test"]
            for part, labels, probability in (
                ("valid", valid_labels, valid_probability),
                ("test", test_labels, test_probability),
            ):
                pred = predict_labels(probability, threshold, sitd=True)
                outputs[(expert, split, part)] = {
                    "labels": labels,
                    "probability": probability,
                    "threshold": threshold,
                    "head": HEADS[(expert, split)],
                    "c_value": c_value,
                    "prediction": pred,
                }
            validation_rows.append(
                {
                    "split": split,
                    "expert": expert,
                    "threshold": threshold,
                    **metric_row(valid_labels, predict_labels(valid_probability, threshold, sitd=True)),
                }
            )
        del encoder

    validation = pd.DataFrame(validation_rows)
    validation.to_csv(args.output_dir / "validation_expert_metrics.csv", index=False)

    ensemble_thresholds: dict[str, float] = {}
    for split in ("A", "B", "C"):
        y_valid = np.asarray(outputs[("MiniLM", split, "valid")]["labels"])
        p_valid = np.mean(
            [np.asarray(outputs[(expert, split, "valid")]["probability"]) for expert in ENCODERS],
            axis=0,
        )
        ensemble_thresholds[split] = select_threshold(y_valid, p_valid)

    rng = np.random.default_rng(20261127)
    sensitivity_rows: list[dict[str, object]] = []
    for split in ("A", "B", "C"):
        valid_frame = frames[split]["valid"]
        groups = valid_frame.sample_id.map(root_group).to_numpy()
        unique_groups = pd.unique(groups)
        target_risk = {
            expert: np.asarray(outputs[(expert, split, "test")]["probability"])[:, 1:].sum(axis=1)
            for expert in ENCODERS
        }
        for replicate in range(args.validation_bootstrap):
            sampled = rng.choice(unique_groups, len(unique_groups), replace=True)
            idx = grouped_event_indices(valid_frame, sampled)
            rows = []
            for expert in ENCODERS:
                item = outputs[(expert, split, "valid")]
                y = np.asarray(item["labels"])[idx]
                pred = np.asarray(item["prediction"])[idx]
                valid_f1 = float(f1_score(y, pred, average="macro", zero_division=0))
                valid_risk = np.asarray(item["probability"])[idx, 1:].sum(axis=1)
                w1 = float(wasserstein_distance(valid_risk, target_risk[expert]))
                rows.append((expert, valid_f1, w1))
            validation_selected = sorted(rows, key=lambda row: (-row[1], row[0]))[0][0]
            wasserstein_selected = sorted(rows, key=lambda row: (row[2], row[0]))[0][0]
            sensitivity_rows.extend(
                [
                    {"split": split, "replicate": replicate, "rule": "validation_only", "selected_expert": validation_selected},
                    {"split": split, "replicate": replicate, "rule": "wasserstein", "selected_expert": wasserstein_selected},
                ]
            )
    sensitivity = pd.DataFrame(sensitivity_rows)
    sensitivity.to_csv(args.output_dir / "validation_group_bootstrap.csv", index=False)
    (
        sensitivity.groupby(["split", "rule", "selected_expert"], as_index=False)
        .size()
        .assign(selection_frequency=lambda frame: frame["size"] / args.validation_bootstrap)
        .to_csv(args.output_dir / "validation_group_bootstrap_summary.csv", index=False)
    )

    batch_rows: list[dict[str, object]] = []
    for split in ("A", "B", "C"):
        test_frame = frames[split]["test"]
        trajectory_labels = np.asarray(outputs[("MiniLM", split, "test")]["labels"]).reshape(-1, 4)
        trajectory_groups = test_frame.sample_id.map(root_group).to_numpy()
        attacked_groups = pd.unique(trajectory_groups[(trajectory_labels > 0).any(axis=1)])
        clean_groups = pd.unique(trajectory_groups[(trajectory_labels == 0).all(axis=1)])
        validation_only = (
            validation[validation.split == split]
            .sort_values(["macro_f1", "expert"], ascending=[False, True])
            .iloc[0]
            .expert
        )
        for batch_size in (400, 800, 1600):
            for prevalence in (0.01, 0.05, 0.10, 0.25, 0.50):
                attack_trajectories = int(round(batch_size * prevalence / 4.0) * 4)
                clean_trajectories = batch_size - attack_trajectories
                for replicate in range(args.replicates):
                    attack_group_sample = rng.choice(attacked_groups, attack_trajectories // 4, replace=True)
                    clean_group_sample = rng.choice(clean_groups, clean_trajectories, replace=True)
                    sampled_groups = np.concatenate([attack_group_sample, clean_group_sample])
                    event_indices = grouped_event_indices(test_frame, sampled_groups)
                    y = np.asarray(outputs[("MiniLM", split, "test")]["labels"])[event_indices]
                    expert_metrics: dict[str, dict[str, float]] = {}
                    shifts: dict[str, float] = {}
                    probabilities = []
                    for expert in ENCODERS:
                        valid_probability = np.asarray(outputs[(expert, split, "valid")]["probability"])
                        target_probability = np.asarray(outputs[(expert, split, "test")]["probability"])[event_indices]
                        shifts[expert] = float(
                            wasserstein_distance(
                                valid_probability[:, 1:].sum(axis=1),
                                target_probability[:, 1:].sum(axis=1),
                            )
                        )
                        pred = predict_labels(
                            target_probability,
                            float(outputs[(expert, split, "test")]["threshold"]),
                            sitd=True,
                        )
                        expert_metrics[expert] = metric_row(y, pred)
                        probabilities.append(target_probability)
                    wasserstein_selected = min(shifts, key=lambda expert: (shifts[expert], expert))
                    oracle = max(expert_metrics, key=lambda expert: (expert_metrics[expert]["macro_f1"], expert))
                    ensemble_probability = np.mean(probabilities, axis=0)
                    ensemble_pred = predict_labels(ensemble_probability, ensemble_thresholds[split], sitd=True)
                    methods = {
                        "wasserstein": expert_metrics[wasserstein_selected],
                        "validation_only": expert_metrics[str(validation_only)],
                        "fixed_ensemble": metric_row(y, ensemble_pred),
                    }
                    for method, values in methods.items():
                        batch_rows.append(
                            {
                                "split": split,
                                "batch_trajectories": batch_size,
                                "attack_trajectory_prevalence": attack_trajectories / batch_size,
                                "replicate": replicate,
                                "method": method,
                                "selected_expert": wasserstein_selected if method == "wasserstein" else validation_only if method == "validation_only" else "ensemble",
                                "oracle_expert": oracle,
                                "oracle_macro_f1": expert_metrics[oracle]["macro_f1"],
                                "selection_regret": expert_metrics[oracle]["macro_f1"] - values["macro_f1"],
                                **values,
                            }
                        )
    batches = pd.DataFrame(batch_rows)
    batches.to_csv(args.output_dir / "selector_batch_replicates.csv", index=False)
    summary = (
        batches.groupby(["split", "batch_trajectories", "attack_trajectory_prevalence", "method"], as_index=False)
        .agg(
            macro_f1=("macro_f1", "mean"),
            exact_attack_event_recall=("exact_attack_event_recall", "mean"),
            attack_detection_recall=("attack_detection_recall", "mean"),
            attack_precision=("attack_precision", "mean"),
            benign_event_fpr=("benign_event_fpr", "mean"),
            mean_selection_regret=("selection_regret", "mean"),
            regret_q95=("selection_regret", lambda values: float(np.quantile(values, 0.95))),
        )
    )
    summary.to_csv(args.output_dir / "selector_batch_summary.csv", index=False)
    (args.output_dir / "protocol.json").write_text(
        json.dumps(
            {
                "device": args.device,
                "batch_sizes_trajectories": [400, 800, 1600],
                "attack_trajectory_prevalences": [0.01, 0.05, 0.10, 0.25, 0.50],
                "sampling_unit": "original instruction group; all four attack-position variants are sampled jointly",
                "comparators": ["Wasserstein selector", "validation-only expert", "fixed probability ensemble"],
                "recall_metrics": {
                    "exact_attack_event_recall": "correct event position and attack subtype",
                    "attack_detection_recall": "binary attack detection irrespective of subtype",
                },
                "target_label_use": "evaluation only",
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
