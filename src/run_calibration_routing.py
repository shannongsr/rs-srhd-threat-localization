from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.optimize import minimize, minimize_scalar
from sentence_transformers import SentenceTransformer
from sklearn.metrics import f1_score

from rs_srhd_core import (
    binary_calibration_metrics,
    classification_metrics,
    encode_frame,
    fit_lexical_transformer,
    fit_model,
    predict_probability,
    reliability_bins,
    structured_probability,
    variant_features,
)
from run_matched_controls import ENCODERS, SELECTED_VARIANT, frames_for_split


SEEDS = (1, 7, 21, 42, 84)


def choose_device(name: str) -> str:
    if name != "auto":
        return name
    if torch.cuda.is_available():
        return "cuda"
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def fit_binary_temperature(y: np.ndarray, probability: np.ndarray) -> float:
    target = (y > 0).astype(float)
    risk = np.clip(1.0 - probability[:, 0], 1e-9, 1.0 - 1e-9)
    logit = np.log(risk / (1.0 - risk))

    def objective(temperature: float) -> float:
        scaled = 1.0 / (1.0 + np.exp(-logit / temperature))
        return float(
            -np.mean(
                target * np.log(np.clip(scaled, 1e-12, 1.0))
                + (1.0 - target) * np.log(np.clip(1.0 - scaled, 1e-12, 1.0))
            )
        )

    return float(minimize_scalar(objective, bounds=(0.25, 8.0), method="bounded").x)


def binary_temperature_scale(probability: np.ndarray, temperature: float) -> np.ndarray:
    risk = np.clip(1.0 - probability[:, 0], 1e-9, 1.0 - 1e-9)
    logit = np.log(risk / (1.0 - risk))
    scaled_risk = 1.0 / (1.0 + np.exp(-logit / temperature))
    subtype = probability[:, 1:] / np.maximum(risk[:, None], 1e-12)
    subtype /= np.maximum(subtype.sum(axis=1, keepdims=True), 1e-12)
    return np.column_stack([1.0 - scaled_risk, scaled_risk[:, None] * subtype])


def fit_binary_platt(y: np.ndarray, probability: np.ndarray) -> tuple[float, float]:
    target = (y > 0).astype(float)
    risk = np.clip(1.0 - probability[:, 0], 1e-9, 1.0 - 1e-9)
    logit = np.log(risk / (1.0 - risk))

    def objective(parameters: np.ndarray) -> float:
        slope, intercept = parameters
        scaled = 1.0 / (1.0 + np.exp(-np.clip(slope * logit + intercept, -40.0, 40.0)))
        nll = -np.mean(
            target * np.log(np.clip(scaled, 1e-12, 1.0))
            + (1.0 - target) * np.log(np.clip(1.0 - scaled, 1e-12, 1.0))
        )
        return float(nll + 1e-5 * ((slope - 1.0) ** 2 + intercept**2))

    fit = minimize(
        objective,
        x0=np.asarray([1.0, 0.0]),
        method="L-BFGS-B",
        bounds=((0.01, 20.0), (-20.0, 20.0)),
    )
    return float(fit.x[0]), float(fit.x[1])


def binary_platt_scale(probability: np.ndarray, slope: float, intercept: float) -> np.ndarray:
    risk = np.clip(1.0 - probability[:, 0], 1e-9, 1.0 - 1e-9)
    logit = np.log(risk / (1.0 - risk))
    scaled_risk = 1.0 / (1.0 + np.exp(-np.clip(slope * logit + intercept, -40.0, 40.0)))
    subtype = probability[:, 1:] / np.maximum(risk[:, None], 1e-12)
    subtype /= np.maximum(subtype.sum(axis=1, keepdims=True), 1e-12)
    return np.column_stack([1.0 - scaled_risk, scaled_risk[:, None] * subtype])


def event_prediction(probability: np.ndarray, threshold: float) -> np.ndarray:
    risk = 1.0 - probability[:, 0]
    subtype = probability[:, 1:].argmax(axis=1) + 1
    return np.where(risk >= threshold, subtype, 0)


def select_action_threshold(y: np.ndarray, probability: np.ndarray, alpha: float = 0.10) -> float:
    best: tuple[float, float] | None = None
    for threshold in np.arange(0.001, 1.000, 0.001):
        pred = event_prediction(probability, float(threshold))
        benign = y == 0
        fpr = float(((pred > 0) & benign).sum() / max(1, benign.sum()))
        if fpr > alpha:
            continue
        score = float(f1_score(y, pred, average="macro", zero_division=0))
        key = (score, -float(threshold))
        if best is None or key > best:
            best = key
    if best is None:
        raise RuntimeError("No feasible event-wise action threshold")
    return -best[1]


def grouped_training_indices(frame: pd.DataFrame, rng: np.random.Generator) -> np.ndarray:
    groups = frame.instruction_group_id.to_numpy()
    unique = pd.unique(groups)
    sampled = rng.choice(unique, size=len(unique), replace=True)
    rows = np.concatenate([np.flatnonzero(groups == group) for group in sampled])
    return (rows[:, None] * 4 + np.arange(4)[None, :]).reshape(-1)


def prediction_frame(
    frame: pd.DataFrame,
    split: str,
    y: np.ndarray,
    probability: np.ndarray,
    mi: np.ndarray,
    threshold: float,
    review_count: int,
) -> tuple[pd.DataFrame, dict[str, int]]:
    risk = 1.0 - probability[:, 0]
    pred = event_prediction(probability, threshold)
    block = risk >= threshold
    candidates = np.flatnonzero(~block)
    review_count = min(len(candidates), review_count)
    uncertainty_review = candidates[np.argsort(-mi[candidates], kind="stable")[:review_count]]
    nearest_review = candidates[np.argsort(-risk[candidates], kind="stable")[:review_count]]
    rows: list[dict[str, object]] = []
    flat = 0
    uncertainty_set = set(uncertainty_review.tolist())
    nearest_set = set(nearest_review.tolist())
    for trajectory_index, row in frame.reset_index(drop=True).iterrows():
        for position in range(4):
            base = {
                "split": split,
                "trajectory_index": trajectory_index,
                "sample_id": row.sample_id,
                "instruction_group_id": row.instruction_group_id,
                "agent": row.agent,
                "base_task_id": row.base_task_id,
                "event_position": position + 1,
                "y_true": int(y[flat]),
                "y_pred_block": int(pred[flat]),
                "attack_risk": float(risk[flat]),
                "mutual_information": float(mi[flat]),
                "threshold": threshold,
            }
            for policy, review_set in (("uncertainty_review", uncertainty_set), ("nearest_threshold", nearest_set)):
                action = "block" if block[flat] else "review" if flat in review_set else "allow"
                rows.append({**base, "policy": policy, "action": action})
            flat += 1
    extra = set(uncertainty_review.tolist()) - set(nearest_review.tolist())
    extra_attack = [index for index in extra if y[index] > 0]
    extra_groups = {
        str(frame.iloc[index // 4].instruction_group_id) for index in extra_attack
    }
    return pd.DataFrame(rows), {
        "review_count": review_count,
        "extra_attack_events": len(extra_attack),
        "extra_attack_instruction_groups": len(extra_groups),
    }


def routing_metrics(frame: pd.DataFrame) -> dict[str, float]:
    attack = frame.y_true.to_numpy() > 0
    benign = ~attack
    block = frame.action.to_numpy() == "block"
    review = frame.action.to_numpy() == "review"
    return {
        "event_count": int(len(frame)),
        "attack_event_count": int(attack.sum()),
        "block_attack_recall": float((block & attack).sum() / max(1, attack.sum())),
        "block_or_review_attack_capture": float(((block | review) & attack).sum() / max(1, attack.sum())),
        "attack_review_recall": float((review & attack).sum() / max(1, attack.sum())),
        "benign_block_rate": float((block & benign).sum() / max(1, benign.sum())),
        "review_burden": float(review.mean()),
        "review_precision": float((review & attack).sum() / max(1, review.sum())),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--device", default="mps")
    parser.add_argument("--bootstrap", type=int, default=2000)
    parser.add_argument("--prevalence-replicates", type=int, default=300)
    parser.add_argument(
        "--selection-file",
        type=Path,
        default=Path("results/matched_controls/matched_control_model_selections.csv"),
    )
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    device = choose_device(args.device)
    selection_file = (
        args.selection_file
        if args.selection_file.is_absolute()
        else args.repo_root / args.selection_file
    )
    selections = pd.read_csv(selection_file)
    selections = selections[selections.variant == "selected_pipeline"].set_index("split")

    performance_rows: list[dict[str, object]] = []
    reliability_rows: list[pd.DataFrame] = []
    event_frames: list[pd.DataFrame] = []
    routing_rows: list[dict[str, object]] = []
    prevalence_rows: list[dict[str, object]] = []
    rng = np.random.default_rng(20261127)
    review_budget_by_split = {"A": 1, "B": 2, "C": 1}

    for split in ("A", "B", "C"):
        expert, encoder_name = ENCODERS[split]
        variant = SELECTED_VARIANT[split]
        frames = frames_for_split(args.repo_root / "data", split)
        encoder = SentenceTransformer(encoder_name, device=device)
        encoded = {part: encode_frame(frame, encoder) for part, frame in frames.items()}
        lexical_transformer = fit_lexical_transformer(frames["train"])
        lexical = {part: lexical_transformer.transform(frame) for part, frame in frames.items()}
        features = {
            part: variant_features(encoded[part][0], encoded[part][2], lexical[part], variant)
            for part in frames
        }
        labels = {part: encoded[part][1].reshape(-1) for part in frames}
        head = str(selections.loc[split, "head"])
        c_value = float(selections.loc[split, "c_value"])

        valid_members = []
        test_members = []
        for seed in SEEDS:
            member_rng = np.random.default_rng(seed + 1000 * ord(split))
            train_indices = grouped_training_indices(frames["train"], member_rng)
            model = fit_model(head, features["train"][train_indices], labels["train"][train_indices], c_value, seed)
            valid_members.append(predict_probability(model, features["valid"]))
            test_members.append(predict_probability(model, features["test"]))
        valid_stack = np.stack(valid_members)
        test_stack = np.stack(test_members)
        valid_mean = valid_stack.mean(axis=0)
        test_mean = test_stack.mean(axis=0)
        valid_structured_members = np.stack([structured_probability(member) for member in valid_stack])
        test_structured_members = np.stack([structured_probability(member) for member in test_stack])
        valid_probability = valid_structured_members.mean(axis=0)
        test_probability = test_structured_members.mean(axis=0)

        def mutual_information(stack: np.ndarray) -> np.ndarray:
            mean = stack.mean(axis=0)
            predictive = -np.sum(np.clip(mean, 1e-12, 1.0) * np.log(np.clip(mean, 1e-12, 1.0)), axis=1)
            expected = np.mean(
                -np.sum(np.clip(stack, 1e-12, 1.0) * np.log(np.clip(stack, 1e-12, 1.0)), axis=2),
                axis=0,
            )
            return predictive - expected

        valid_mi = mutual_information(valid_structured_members)
        test_mi = mutual_information(test_structured_members)
        temperature = fit_binary_temperature(labels["valid"], valid_probability)
        temperature_valid = binary_temperature_scale(valid_probability, temperature)
        temperature_test = binary_temperature_scale(test_probability, temperature)
        platt_slope, platt_intercept = fit_binary_platt(labels["valid"], valid_probability)
        calibrated_valid = binary_platt_scale(valid_probability, platt_slope, platt_intercept)
        calibrated_test = binary_platt_scale(test_probability, platt_slope, platt_intercept)
        threshold = select_action_threshold(labels["valid"], calibrated_valid)
        validation_prediction = event_prediction(calibrated_valid, threshold)
        validation_attack = labels["valid"] > 0
        validation_benign = ~validation_attack
        validation_benign_block_rate = float(
            ((validation_prediction > 0) & validation_benign).sum()
            / max(1, validation_benign.sum())
        )
        validation_block_attack_recall = float(
            ((validation_prediction > 0) & validation_attack).sum()
            / max(1, validation_attack.sum())
        )

        method_values = (
            ("uncalibrated_group_ensemble", valid_probability, test_probability, 1.0, np.nan, np.nan),
            ("binary_temperature_group_ensemble", temperature_valid, temperature_test, temperature, np.nan, np.nan),
            ("binary_platt_group_ensemble", calibrated_valid, calibrated_test, np.nan, platt_slope, platt_intercept),
        )
        for method, method_valid, probability, method_temperature, method_slope, method_intercept in method_values:
            method_threshold = select_action_threshold(labels["valid"], method_valid)
            pred = event_prediction(probability, method_threshold)
            performance_rows.append(
                {
                    "split": split,
                    "expert": expert,
                    "method": method,
                    "temperature": method_temperature,
                    "platt_slope": method_slope,
                    "platt_intercept": method_intercept,
                    "threshold": method_threshold,
                    **classification_metrics(labels["test"], pred),
                    **binary_calibration_metrics(labels["test"], probability),
                }
            )

        point_bins = reliability_bins(labels["test"], calibrated_test)
        point_bins.insert(0, "split", split)
        test_groups = frames["test"].instruction_group_id.to_numpy()
        unique_groups = pd.unique(test_groups)
        boot_bins: dict[int, list[tuple[float, float]]] = {index: [] for index in range(1, 11)}
        for _ in range(args.bootstrap):
            sampled = rng.choice(unique_groups, len(unique_groups), replace=True)
            rows = np.concatenate([np.flatnonzero(test_groups == group) for group in sampled])
            idx = (rows[:, None] * 4 + np.arange(4)[None, :]).reshape(-1)
            bins = reliability_bins(labels["test"][idx], calibrated_test[idx])
            for record in bins.itertuples():
                if record.count:
                    boot_bins[int(record.bin)].append((float(record.mean_risk), float(record.attack_fraction)))
        point_bins["mean_risk_ci_low"] = [
            np.quantile([value[0] for value in boot_bins[index]], 0.025) if boot_bins[index] else np.nan
            for index in range(1, 11)
        ]
        point_bins["mean_risk_ci_high"] = [
            np.quantile([value[0] for value in boot_bins[index]], 0.975) if boot_bins[index] else np.nan
            for index in range(1, 11)
        ]
        point_bins["attack_fraction_ci_low"] = [
            np.quantile([value[1] for value in boot_bins[index]], 0.025) if boot_bins[index] else np.nan
            for index in range(1, 11)
        ]
        point_bins["attack_fraction_ci_high"] = [
            np.quantile([value[1] for value in boot_bins[index]], 0.975) if boot_bins[index] else np.nan
            for index in range(1, 11)
        ]
        reliability_rows.append(point_bins)

        events, extra = prediction_frame(
            frames["test"], split, labels["test"], calibrated_test, test_mi, threshold, review_budget_by_split[split]
        )
        event_frames.append(events)
        for policy, policy_frame in events.groupby("policy"):
            routing_rows.append(
                {
                    "split": split,
                    "policy": policy,
                    "temperature": temperature,
                    "platt_slope": platt_slope,
                    "platt_intercept": platt_intercept,
                    "event_block_threshold": threshold,
                    "validation_benign_block_rate": validation_benign_block_rate,
                    "validation_block_attack_recall": validation_block_attack_recall,
                    "review_event_budget": review_budget_by_split[split],
                    "uncertainty_extra_attack_events_vs_nearest": extra["extra_attack_events"] if policy == "uncertainty_review" else 0,
                    "uncertainty_extra_instruction_groups_vs_nearest": extra["extra_attack_instruction_groups"] if policy == "uncertainty_review" else 0,
                    **routing_metrics(policy_frame),
                }
            )

        attack_groups = pd.unique(test_groups[(labels["test"].reshape(-1, 4) > 0).any(axis=1)])
        clean_groups = pd.unique(test_groups[(labels["test"].reshape(-1, 4) == 0).all(axis=1)])
        for prevalence in (0.01, 0.05, 0.10, 0.25, 0.50):
            attack_count = int(round(800 * prevalence / 4.0) * 4)
            clean_count = 800 - attack_count
            for replicate in range(args.prevalence_replicates):
                sampled_attack = rng.choice(attack_groups, attack_count // 4, replace=True)
                sampled_clean = rng.choice(clean_groups, clean_count, replace=True)
                sampled = np.concatenate([sampled_attack, sampled_clean])
                rows = np.concatenate([np.flatnonzero(test_groups == group) for group in sampled])
                idx = (rows[:, None] * 4 + np.arange(4)[None, :]).reshape(-1)
                prevalence_rows.append(
                    {
                        "split": split,
                        "attack_trajectory_prevalence": attack_count / 800,
                        "replicate": replicate,
                        **binary_calibration_metrics(labels["test"][idx], calibrated_test[idx]),
                    }
                )
        del encoder

    performance = pd.DataFrame(performance_rows)
    performance.to_csv(args.output_dir / "calibration_performance.csv", index=False)
    pd.concat(reliability_rows, ignore_index=True).to_csv(args.output_dir / "reliability_bins.csv", index=False)
    events = pd.concat(event_frames, ignore_index=True)
    events.to_csv(args.output_dir / "routing_event_predictions.csv", index=False)
    routing = pd.DataFrame(routing_rows)
    routing.to_csv(args.output_dir / "routing_summary.csv", index=False)
    prevalence_frame = pd.DataFrame(prevalence_rows)
    prevalence_frame.to_csv(args.output_dir / "calibration_prevalence_replicates.csv", index=False)
    (
        prevalence_frame.groupby(["split", "attack_trajectory_prevalence"], as_index=False)
        .agg(
            binary_brier=("binary_brier", "mean"),
            binary_brier_q95=("binary_brier", lambda values: float(np.quantile(values, 0.95))),
            binary_log_loss=("binary_log_loss", "mean"),
            binary_ece=("binary_ece", "mean"),
            binary_ece_q95=("binary_ece", lambda values: float(np.quantile(values, 0.95))),
        )
        .to_csv(args.output_dir / "calibration_prevalence_summary.csv", index=False)
    )

    joint_groups = pd.unique(events.instruction_group_id)
    bootstrap_rows = []
    for iteration in range(args.bootstrap):
        sampled = rng.choice(joint_groups, len(joint_groups), replace=True)
        indices = np.concatenate(
            [np.flatnonzero(events.instruction_group_id.to_numpy() == group) for group in sampled]
        )
        sampled_events = events.iloc[indices]
        for policy, policy_frame in sampled_events.groupby("policy"):
            bootstrap_rows.append({"iteration": iteration, "policy": policy, **routing_metrics(policy_frame)})
    routing_bootstrap = pd.DataFrame(bootstrap_rows)
    routing_bootstrap.to_csv(args.output_dir / "routing_joint_group_bootstrap.csv", index=False)
    summary_rows = []
    for policy, frame in routing_bootstrap.groupby("policy"):
        for metric in (
            "block_attack_recall",
            "block_or_review_attack_capture",
            "benign_block_rate",
            "review_burden",
            "review_precision",
        ):
            values = frame[metric].to_numpy()
            summary_rows.append(
                {
                    "policy": policy,
                    "metric": metric,
                    "mean": float(values.mean()),
                    "ci_low": float(np.quantile(values, 0.025)),
                    "ci_high": float(np.quantile(values, 0.975)),
                }
            )
    pd.DataFrame(summary_rows).to_csv(args.output_dir / "routing_joint_group_bootstrap_summary.csv", index=False)

    calibrated = performance[performance.method == "binary_platt_group_ensemble"]
    pooled = events[events.policy == "uncertainty_review"]
    pooled_pred = pooled.y_pred_block.to_numpy()
    pooled_y = pooled.y_true.to_numpy()
    aggregation = [
        {
            "aggregation": "equal_split",
            "metric": "macro_f1",
            "value": float(calibrated.macro_f1.mean()),
            "definition": "arithmetic mean of the three split-level Macro-F1 values",
        },
        {
            "aggregation": "pooled_event",
            "metric": "macro_f1",
            "value": float(f1_score(pooled_y, pooled_pred, average="macro", zero_division=0)),
            "definition": "Macro-F1 after pooling all event predictions",
        },
    ]
    cell_recalls = []
    for (_, label), cell in pooled.groupby(["agent", "y_true"]):
        cell_recalls.append(float((cell.y_pred_block.to_numpy() == cell.y_true.to_numpy()).mean()))
    aggregation.append(
        {
            "aggregation": "equal_agent_class_cell",
            "metric": "balanced_cell_recall",
            "value": float(np.mean(cell_recalls)),
            "definition": "equal mean of event-level recall across observed agent-by-class cells",
        }
    )
    pd.DataFrame(aggregation).to_csv(args.output_dir / "aggregation_summary.csv", index=False)
    (args.output_dir / "protocol.json").write_text(
        json.dumps(
            {
                "device": device,
                "selection_file": str(selection_file),
                "ensemble": "five model fits with original instruction groups resampled; four attack-position variants remain together",
                "decoder": "single-intervention structured probability before binary calibration",
                "calibration_target": "binary attack risk 1-p0",
                "calibration": "validation-only binary Platt scaling; identity and temperature controls are reported",
                "routing_threshold": "validation event-wise Macro-F1 optimum subject to benign blocking <= 0.10",
                "review_comparator": "nearest-below-threshold risk with the same four-event pooled review budget (1/2/1 across A/B/C)",
                "bootstrap": "joint original-instruction resampling across repeated split appearances",
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(performance.to_string(index=False))
    print(routing.to_string(index=False))


if __name__ == "__main__":
    main()
