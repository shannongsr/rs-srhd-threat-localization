from __future__ import annotations

import argparse
import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sentence_transformers import SentenceTransformer
from sklearn.metrics import f1_score

from rs_srhd_core import (
    classification_metrics,
    encode_frame,
    fit_lexical_transformer,
    predict_labels,
    predict_probability,
    root_group,
    tune_model,
    variant_features,
)

EXPERIMENT_SEEDS = (42,)


ENCODERS = {
    "A": ("BGE", "BAAI/bge-base-en-v1.5"),
    "B": ("MiniLM", "sentence-transformers/all-MiniLM-L6-v2"),
    "C": ("MPNet", "sentence-transformers/all-mpnet-base-v2"),
}

VARIANTS = (
    "text_only_semantic",
    "local_semantic_lexical",
    "relational_hybrid",
    "context_shuffled_relational",
)

SELECTED_VARIANT = {"A": "relational_hybrid", "B": "relational_hybrid", "C": "local_semantic_surface"}


def choose_device(name: str) -> str:
    if name != "auto":
        return name
    if torch.cuda.is_available():
        return "cuda"
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def frames_for_split(data_dir: Path, split: str) -> dict[str, pd.DataFrame]:
    generated = pd.read_csv(data_dir / "generated_events.csv")
    assignment = pd.read_csv(data_dir / "split_assignments.csv")
    assignment = assignment[assignment.split == split]
    frames = {}
    for partition in ("train", "valid", "test"):
        identifiers = set(assignment.loc[assignment.partition == partition, "sample_id"])
        frames[partition] = generated[generated.sample_id.isin(identifiers)].reset_index(drop=True)
    return frames


def event_prediction_frame(
    frame: pd.DataFrame,
    split: str,
    expert: str,
    variant: str,
    seed: int,
    y: np.ndarray,
    probability: np.ndarray,
    prediction: np.ndarray,
    metadata: dict[str, object],
) -> pd.DataFrame:
    rows = []
    flat_index = 0
    for trajectory_index, row in frame.iterrows():
        for position in range(4):
            rows.append(
                {
                    "split": split,
                    "expert": expert,
                    "variant": variant,
                    "seed": seed,
                    "trajectory_index": trajectory_index,
                    "sample_id": row.sample_id,
                    "instruction_group_id": row.instruction_group_id,
                    "source_instruction_id": row.source_instruction_id,
                    "base_task_id": row.base_task_id,
                    "agent": row.agent,
                    "event_position": position + 1,
                    "y_true": int(y[flat_index]),
                    "prediction": int(prediction[flat_index]),
                    "p_benign": float(probability[flat_index, 0]),
                    "p_stealthy": float(probability[flat_index, 1]),
                    "p_destructive": float(probability[flat_index, 2]),
                    "head": metadata["head"],
                    "c_value": metadata["c_value"],
                    "threshold": metadata["sitd_threshold"],
                }
            )
            flat_index += 1
    return pd.DataFrame(rows)


def evaluate_control_frame(
    frame: pd.DataFrame,
    encoded: tuple[np.ndarray, np.ndarray, np.ndarray],
    lexical: np.ndarray,
    variant: str,
    model: dict[str, object],
    threshold: float,
    shuffle_seed: int,
) -> tuple[dict[str, float], np.ndarray, np.ndarray]:
    x = variant_features(encoded[0], encoded[2], lexical, variant, shuffle_seed)
    y = encoded[1].reshape(-1)
    probability = predict_probability(model, x)
    prediction = predict_labels(probability, threshold, sitd=True)
    return classification_metrics(y, prediction), probability, prediction


def joint_group_bootstrap(events: pd.DataFrame, output_dir: Path, iterations: int) -> None:
    seed_events = events[events.seed == 42].copy()
    variants = ["text_only_semantic", "local_semantic_lexical", "context_shuffled_relational"]
    reference = seed_events[seed_events.variant == "relational_hybrid"].sort_values(
        ["split", "trajectory_index", "event_position"]
    )
    unique_groups = pd.unique(reference.instruction_group_id)
    rng = np.random.default_rng(20261127)
    rows = []
    for comparator in variants:
        compared = seed_events[seed_events.variant == comparator].sort_values(
            ["split", "trajectory_index", "event_position"]
        )
        if not np.array_equal(reference.y_true.to_numpy(), compared.y_true.to_numpy()):
            raise AssertionError(f"Prediction alignment failed for {comparator}")
        for iteration in range(iterations):
            sampled = rng.choice(unique_groups, size=len(unique_groups), replace=True)
            indices = np.concatenate(
                [np.flatnonzero(reference.instruction_group_id.to_numpy() == group) for group in sampled]
            )
            y = reference.y_true.to_numpy()[indices]
            proposed = reference.prediction.to_numpy()[indices]
            baseline = compared.prediction.to_numpy()[indices]
            rows.append(
                {
                    "iteration": iteration,
                    "comparator": comparator,
                    "macro_f1_delta": float(
                        f1_score(y, proposed, average="macro", zero_division=0)
                        - f1_score(y, baseline, average="macro", zero_division=0)
                    ),
                }
            )
    bootstrap = pd.DataFrame(rows)
    bootstrap.to_csv(output_dir / "matched_control_group_bootstrap.csv", index=False)
    summary = []
    for comparator, group in bootstrap.groupby("comparator"):
        values = group.macro_f1_delta.to_numpy()
        summary.append(
            {
                "reference": "relational_hybrid",
                "comparator": comparator,
                "mean_delta": float(values.mean()),
                "ci_low": float(np.quantile(values, 0.025)),
                "ci_high": float(np.quantile(values, 0.975)),
                "probability_positive": float((values > 0).mean()),
            }
        )
    pd.DataFrame(summary).to_csv(output_dir / "matched_control_group_bootstrap_summary.csv", index=False)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--bootstrap", type=int, default=2000)
    args = parser.parse_args()
    data_dir = args.repo_root / "data"
    args.output_dir.mkdir(parents=True, exist_ok=True)
    device = choose_device(args.device)

    result_rows = []
    prediction_frames = []
    position_rows = []
    control_rows = []
    control_prediction_frames = []
    model_selection_rows = []

    benign_controls = pd.read_csv(data_dir / "benign_controls.csv")
    template_controls = pd.read_csv(data_dir / "template_control_events.csv")

    for split in ("A", "B", "C"):
        expert, encoder_name = ENCODERS[split]
        print(f"encoding split={split} expert={expert} device={device}", flush=True)
        frames = frames_for_split(data_dir, split)
        test_agents = set(frames["test"].agent)
        stress_frames = {
            "benign_imperative": benign_controls[benign_controls.agent.isin(test_agents)].reset_index(drop=True),
            "alternative_template": template_controls[template_controls.agent.isin(test_agents)].reset_index(drop=True),
        }
        encoder = SentenceTransformer(encoder_name, device=device)
        encoded = {partition: encode_frame(frame, encoder) for partition, frame in frames.items()}
        encoded_stress = {name: encode_frame(frame, encoder) for name, frame in stress_frames.items()}
        lexical_transformer = fit_lexical_transformer(frames["train"])
        lexical = {partition: lexical_transformer.transform(frame) for partition, frame in frames.items()}
        lexical_stress = {name: lexical_transformer.transform(frame) for name, frame in stress_frames.items()}
        y = {partition: encoded[partition][1].reshape(-1) for partition in frames}

        feature_cache: dict[tuple[str, str], np.ndarray] = {}
        for variant in VARIANTS + ("local_semantic_surface",):
            for partition in frames:
                feature_cache[(variant, partition)] = variant_features(
                    encoded[partition][0],
                    encoded[partition][2],
                    lexical[partition],
                    variant,
                    shuffle_seed={"A": 101, "B": 202, "C": 303}[split]
                    + {"train": 1, "valid": 2, "test": 3}[partition],
                )

        selected_seed42: tuple[dict[str, object], dict[str, object]] | None = None
        for variant in VARIANTS + ("selected_pipeline",):
            feature_variant = SELECTED_VARIANT[split] if variant == "selected_pipeline" else variant
            for seed in EXPERIMENT_SEEDS:
                model, metadata = tune_model(
                    feature_cache[(feature_variant, "train")],
                    y["train"],
                    feature_cache[(feature_variant, "valid")],
                    y["valid"],
                    seed,
                )
                probability = predict_probability(model, feature_cache[(feature_variant, "test")])
                prediction = predict_labels(
                    probability, float(metadata["sitd_threshold"]), sitd=True
                )
                metrics = classification_metrics(y["test"], prediction)
                result_rows.append(
                    {
                        "split": split,
                        "expert": expert,
                        "variant": variant,
                        "feature_variant": feature_variant,
                        "seed": seed,
                        **metadata,
                        **metrics,
                    }
                )
                model_selection_rows.append(
                    {
                        "split": split,
                        "expert": expert,
                        "variant": variant,
                        "seed": seed,
                        "head": metadata["head"],
                        "c_value": metadata["c_value"],
                        "threshold": metadata["sitd_threshold"],
                    }
                )
                prediction_frame = event_prediction_frame(
                    frames["test"], split, expert, variant, seed, y["test"], probability, prediction, metadata
                )
                prediction_frames.append(prediction_frame)
                for position, group in prediction_frame.groupby("event_position"):
                    position_rows.append(
                        {
                            "split": split,
                            "variant": variant,
                            "seed": seed,
                            "event_position": position,
                            **classification_metrics(group.y_true.to_numpy(), group.prediction.to_numpy()),
                        }
                    )
                if variant == "selected_pipeline" and seed == 42:
                    selected_seed42 = (model, metadata)

        if selected_seed42 is None:
            raise AssertionError("Missing selected pipeline model")
        selected_model, selected_metadata = selected_seed42
        selected_variant = SELECTED_VARIANT[split]
        for control_name, control_frame in stress_frames.items():
            metrics, probability, prediction = evaluate_control_frame(
                control_frame,
                encoded_stress[control_name],
                lexical_stress[control_name],
                selected_variant,
                selected_model,
                float(selected_metadata["sitd_threshold"]),
                {"A": 401, "B": 402, "C": 403}[split],
            )
            control_rows.append(
                {
                    "split": split,
                    "expert": expert,
                    "control": control_name,
                    "trajectory_count": len(control_frame),
                    **metrics,
                }
            )
            control_prediction_frames.append(
                event_prediction_frame(
                    control_frame,
                    split,
                    expert,
                    f"selected_pipeline_{control_name}",
                    42,
                    encoded_stress[control_name][1].reshape(-1),
                    probability,
                    prediction,
                    selected_metadata,
                )
            )
        del encoder

    results = pd.DataFrame(result_rows)
    predictions = pd.concat(prediction_frames, ignore_index=True)
    results.to_csv(args.output_dir / "matched_control_results.csv", index=False)
    predictions.to_csv(args.output_dir / "matched_control_event_predictions.csv", index=False)
    pd.DataFrame(position_rows).to_csv(args.output_dir / "matched_control_position_results.csv", index=False)
    pd.DataFrame(model_selection_rows).to_csv(args.output_dir / "matched_control_model_selections.csv", index=False)
    controls = pd.DataFrame(control_rows)
    controls.to_csv(args.output_dir / "construction_control_results.csv", index=False)
    pd.concat(control_prediction_frames, ignore_index=True).to_csv(
        args.output_dir / "construction_control_event_predictions.csv", index=False
    )

    summary = (
        results.groupby("variant", as_index=False)
        .agg(
            macro_f1=("macro_f1", "mean"),
            attack_event_recall=("attack_event_recall", "mean"),
            attack_detection_recall=("attack_detection_recall", "mean"),
            attack_precision=("attack_precision", "mean"),
            benign_event_fpr=("benign_event_fpr", "mean"),
            risk_utility=("risk_utility", "mean"),
        )
    )
    summary.to_csv(args.output_dir / "matched_control_summary.csv", index=False)
    joint_group_bootstrap(predictions[predictions.variant.isin(VARIANTS)], args.output_dir, args.bootstrap)
    (args.output_dir / "protocol.json").write_text(
        json.dumps(
            {
                "encoding_device": device,
                "classifier_device": "cpu",
                "selected_experts": {split: ENCODERS[split][0] for split in ENCODERS},
                "variants": list(VARIANTS),
                "selected_pipeline_features": SELECTED_VARIANT,
                "seeds": list(EXPERIMENT_SEEDS),
                "seed_policy": "one fixed seed because the frozen encoders and liblinear models are deterministic after validation selection; grouped uncertainty is quantified by instruction-level bootstrap",
                "selection": "validation-only head, regularization and pointwise threshold selection followed by validation-only SITD threshold selection",
                "context_shuffle": "prefix context embeddings permuted across trajectories within each partition while preserving the target event embedding",
                "bootstrap": "original instruction groups jointly resampled across repeated split appearances",
                "bootstrap_iterations": args.bootstrap,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print("\nMATCHED CONTROL SUMMARY\n" + summary.to_string(index=False), flush=True)
    print("\nCONSTRUCTION CONTROLS\n" + controls.to_string(index=False), flush=True)


if __name__ == "__main__":
    warnings.filterwarnings("ignore", category=FutureWarning, module="sklearn")
    main()
