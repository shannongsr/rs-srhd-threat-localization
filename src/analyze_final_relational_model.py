from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch
from scipy.optimize import minimize_scalar
from sentence_transformers import SentenceTransformer
from sklearn.manifold import TSNE
from sklearn.metrics import confusion_matrix, f1_score, precision_recall_fscore_support, silhouette_score

from train_expanded_event_baselines import flatten, metric_values, structured_features
from train_sbert_relational_hierarchy import (
    CANDIDATES,
    SEEDS,
    encode_frame,
    feature_matrix,
    fit_candidate,
    fit_hierarchical,
    predict_probability,
    select_threshold,
)


LABELS = ["正常", "隐蔽型攻击", "破坏型攻击"]


def choose_device(name: str) -> str:
    if name != "auto":
        return name
    if torch.cuda.is_available():
        return "cuda"
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def decision(probability: np.ndarray, threshold: float) -> np.ndarray:
    prediction = probability.argmax(axis=1)
    prediction[(1.0 - probability[:, 0]) < threshold] = 0
    return prediction


def calibration_metrics(y: np.ndarray, probability: np.ndarray) -> dict[str, float]:
    eps = 1e-12
    clipped = np.clip(probability, eps, 1.0)
    nll = float(-np.log(clipped[np.arange(len(y)), y]).mean())
    one_hot = np.eye(3)[y]
    brier = float(np.square(probability - one_hot).sum(axis=1).mean())
    confidence = probability.max(axis=1)
    correct = probability.argmax(axis=1) == y
    ece = 0.0
    for lower in np.linspace(0.0, 0.9, 10):
        upper = lower + 0.1
        mask = (confidence > lower) & (confidence <= upper if upper < 1.0 else confidence <= 1.0)
        if mask.any():
            ece += mask.mean() * abs(correct[mask].mean() - confidence[mask].mean())
    entropy = -np.sum(clipped * np.log(clipped), axis=1) / np.log(3.0)
    order = np.argsort(entropy)
    errors = (~correct[order]).astype(float)
    cumulative_risk = np.cumsum(errors) / np.arange(1, len(errors) + 1)
    coverage = np.arange(1, len(errors) + 1) / len(errors)
    integrate = np.trapezoid if hasattr(np, "trapezoid") else np.trapz
    aurc = float(integrate(cumulative_risk, coverage))
    return {"nll": nll, "brier": brier, "ece": float(ece), "aurc": aurc}


def temperature_scale(probability: np.ndarray, temperature: float) -> np.ndarray:
    logits = np.log(np.clip(probability, 1e-12, 1.0)) / temperature
    logits -= logits.max(axis=1, keepdims=True)
    exp_logits = np.exp(logits)
    return exp_logits / exp_logits.sum(axis=1, keepdims=True)


def fit_temperature(y: np.ndarray, probability: np.ndarray) -> float:
    def objective(temperature: float) -> float:
        calibrated = temperature_scale(probability, temperature)
        return float(-np.log(np.clip(calibrated[np.arange(len(y)), y], 1e-12, 1.0)).mean())

    result = minimize_scalar(objective, bounds=(0.25, 5.0), method="bounded")
    return float(result.x)


def metric_row(y: np.ndarray, probability: np.ndarray, threshold: float) -> dict[str, float]:
    return {**metric_values(y, probability, threshold), **calibration_metrics(y, probability)}


def sbert_baseline_probability(
    frame: pd.DataFrame,
    encoder: SentenceTransformer,
    model_path: Path,
) -> tuple[np.ndarray, np.ndarray]:
    texts, labels, positions, numeric = flatten(frame)
    embedding = encoder.encode(texts, batch_size=64, show_progress_bar=False, normalize_embeddings=True)
    features = np.ascontiguousarray(
        np.concatenate([embedding, structured_features(positions, numeric)], axis=1), dtype=np.float64
    )
    classifier = joblib.load(model_path)["classifier"]
    with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
        probability = classifier.predict_proba(features)
    return probability, labels


def tfidf_baseline_probability(frame: pd.DataFrame, model_path: Path) -> tuple[np.ndarray, np.ndarray]:
    texts, labels, _, _ = flatten(frame)
    bundle = joblib.load(model_path)
    probability = bundle["classifier"].predict_proba(bundle["vectorizer"].transform(texts))
    return probability, labels


def trajectory_group_ids(frame: pd.DataFrame) -> np.ndarray:
    """Return one resampling group ID per event.

    The four position variants generated from one original attack instruction
    share the same root ID after removing the position suffix. Clean
    trajectories remain singleton groups. This keeps correlated position
    variants together during paired test resampling.
    """
    roots = frame["sample_id"].astype(str).str.replace(r"_pos[0-3]$", "", regex=True)
    return np.repeat(roots.to_numpy(), 4)


def grouped_paired_bootstrap(
    split_payloads: list[dict[str, object]],
    output_dir: Path,
    iterations: int = 2000,
) -> None:
    rng = np.random.default_rng(20260801)
    rows: list[dict[str, float]] = []
    for iteration in range(iterations):
        y_parts: list[np.ndarray] = []
        baseline_prediction_parts: list[np.ndarray] = []
        proposed_prediction_parts: list[np.ndarray] = []
        baseline_fpr_parts: list[tuple[int, int]] = []
        proposed_fpr_parts: list[tuple[int, int]] = []
        baseline_exact_parts: list[tuple[int, int]] = []
        proposed_exact_parts: list[tuple[int, int]] = []
        for payload in split_payloads:
            y = payload["y"]
            group_ids = np.asarray(payload["group_ids"])
            unique_groups = pd.unique(group_ids)
            sampled_groups = rng.choice(unique_groups, size=len(unique_groups), replace=True)
            indices = np.concatenate([np.flatnonzero(group_ids == group_id) for group_id in sampled_groups])
            sampled_y = y[indices]
            baseline_prediction = payload["baseline_prediction"][indices]
            proposed_prediction = payload["proposed_prediction"][indices]
            y_parts.append(sampled_y)
            baseline_prediction_parts.append(baseline_prediction)
            proposed_prediction_parts.append(proposed_prediction)
            benign = sampled_y == 0
            attack = sampled_y > 0
            baseline_fpr_parts.append((int(((baseline_prediction != 0) & benign).sum()), int(benign.sum())))
            proposed_fpr_parts.append((int(((proposed_prediction != 0) & benign).sum()), int(benign.sum())))
            baseline_exact_parts.append((int(((baseline_prediction == sampled_y) & attack).sum()), int(attack.sum())))
            proposed_exact_parts.append((int(((proposed_prediction == sampled_y) & attack).sum()), int(attack.sum())))
        y_all = np.concatenate(y_parts)
        baseline_all = np.concatenate(baseline_prediction_parts)
        proposed_all = np.concatenate(proposed_prediction_parts)
        baseline_fpr = sum(x for x, _ in baseline_fpr_parts) / sum(n for _, n in baseline_fpr_parts)
        proposed_fpr = sum(x for x, _ in proposed_fpr_parts) / sum(n for _, n in proposed_fpr_parts)
        baseline_recall = sum(x for x, _ in baseline_exact_parts) / sum(n for _, n in baseline_exact_parts)
        proposed_recall = sum(x for x, _ in proposed_exact_parts) / sum(n for _, n in proposed_exact_parts)
        rows.append(
            {
                "iteration": iteration,
                "macro_f1_delta": f1_score(y_all, proposed_all, average="macro") - f1_score(y_all, baseline_all, average="macro"),
                "attack_recall_delta": proposed_recall - baseline_recall,
                "benign_fpr_delta": proposed_fpr - baseline_fpr,
                "risk_utility_delta": (proposed_recall - 2 * proposed_fpr) - (baseline_recall - 2 * baseline_fpr),
            }
        )
    bootstrap = pd.DataFrame(rows)
    bootstrap.to_csv(output_dir / "paired_group_bootstrap.csv", index=False)
    summary = []
    for metric in ["macro_f1_delta", "attack_recall_delta", "benign_fpr_delta", "risk_utility_delta"]:
        values = bootstrap[metric].to_numpy()
        summary.append(
            {
                "metric": metric,
                "mean": values.mean(),
                "ci_low": np.quantile(values, 0.025),
                "ci_high": np.quantile(values, 0.975),
                "probability_positive": (values > 0).mean(),
            }
        )
    pd.DataFrame(summary).to_csv(output_dir / "paired_group_bootstrap_summary.csv", index=False)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-dir", type=Path, default=Path("results/sbert_relational_hierarchy"))
    parser.add_argument("--baseline-dir", type=Path, default=Path("results/expanded_event_baselines"))
    parser.add_argument("--baseline-name", choices=["sbert_lr", "tfidf_lr"], default="sbert_lr")
    parser.add_argument("--output-dir", type=Path, default=Path("results/final_relational_model"))
    parser.add_argument("--split-a", type=Path, default=Path("data/event_group_split"))
    parser.add_argument("--split-b", type=Path, default=Path("data/event_group_split_b"))
    parser.add_argument("--split-c", type=Path, default=Path("data/event_group_split_c"))
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "checkpoints").mkdir(exist_ok=True)
    split_paths = {
        "A": args.split_a,
        "B": args.split_b,
        "C": args.split_c,
    }
    encoder_name = "sentence-transformers/all-MiniLM-L6-v2"
    encoder = SentenceTransformer(encoder_name, device=choose_device(args.device))
    baseline_results = pd.read_csv(args.baseline_dir / "per_seed_results.csv")
    lock = json.loads((args.model_dir / "model_lock.json").read_text(encoding="utf-8"))
    context_mode = lock.get("context_mode", "full")
    locked_candidates = lock.get(
        "locked_candidates",
        {split: lock["locked_candidate"] for split in split_paths},
    )

    ablation_rows: list[dict[str, object]] = []
    ablation_confusion_rows: list[dict[str, object]] = []
    uncertainty_rows: list[dict[str, object]] = []
    risk_coverage_rows: list[dict[str, object]] = []
    routing_rows: list[dict[str, object]] = []
    routing_threshold_rows: list[dict[str, object]] = []
    final_prediction_rows: list[pd.DataFrame] = []
    split_payloads: list[dict[str, object]] = []
    representation_payload: dict[str, object] | None = None

    for split, data_dir in split_paths.items():
        frames = {partition: pd.read_csv(data_dir / f"{partition}.csv") for partition in ["train", "valid", "test"]}
        encoded = {partition: encode_frame(frames[partition], encoder) for partition in frames}
        feature_cache: dict[tuple[str, str], np.ndarray] = {}
        for family in ["local", "relation"]:
            for partition in frames:
                embedding, _, structured = encoded[partition]
                feature_cache[(family, partition)] = feature_matrix(embedding, structured, family, context_mode)
        hybrid_transformer = joblib.load(args.model_dir / "feature_transformers" / f"split_{split}_tfidf_svd.joblib")
        for partition in frames:
            embedding, _, structured = encoded[partition]
            texts = flatten(frames[partition])[0]
            lexical = hybrid_transformer["svd"].transform(hybrid_transformer["vectorizer"].transform(texts))
            lexical_events = lexical.reshape(len(frames[partition]), 4, -1)
            hybrid_auxiliary = np.concatenate([structured, lexical_events], axis=-1)
            feature_cache[("hybrid", partition)] = feature_matrix(embedding, hybrid_auxiliary, "relation", context_mode)

        y_train = encoded["train"][1].reshape(-1)
        y_valid = encoded["valid"][1].reshape(-1)
        y_test = encoded["test"][1].reshape(-1)

        for candidate in CANDIDATES:
            family = candidate.split("_")[0]
            for seed in SEEDS:
                checkpoint = args.model_dir / "checkpoints" / split / f"{candidate}_seed{seed}.joblib"
                bundle = joblib.load(checkpoint)
                probability = predict_probability(bundle, feature_cache[(family, "test")])
                values = metric_values(y_test, probability, float(bundle["threshold"]))
                if split == "A" and seed == 1:
                    candidate_prediction = decision(probability, float(bundle["threshold"]))
                    candidate_cm = confusion_matrix(y_test, candidate_prediction, labels=[0, 1, 2])
                    for true_label in range(3):
                        for predicted_label in range(3):
                            ablation_confusion_rows.append(
                                {
                                    "candidate": candidate,
                                    "true_label": true_label,
                                    "predicted_label": predicted_label,
                                    "count": int(candidate_cm[true_label, predicted_label]),
                                }
                            )
                ablation_rows.append(
                    {
                        "split": split,
                        "candidate": candidate,
                        "seed": seed,
                        "threshold": bundle["threshold"],
                        **values,
                    }
                )

        locked_candidate = locked_candidates[split]
        locked_bundle = joblib.load(args.model_dir / "checkpoints" / split / f"{locked_candidate}_seed1.joblib")
        locked_family = locked_candidate.split("_")[0]
        relation_valid_probability = predict_probability(locked_bundle, feature_cache[(locked_family, "valid")])
        relation_test_probability = predict_probability(locked_bundle, feature_cache[(locked_family, "test")])
        relation_threshold = float(locked_bundle["threshold"])
        relation_prediction = decision(relation_test_probability, relation_threshold)

        baseline_model_path = args.baseline_dir / "checkpoints" / split / f"{args.baseline_name}_seed1.joblib"
        if args.baseline_name == "sbert_lr":
            baseline_test_probability, baseline_y = sbert_baseline_probability(frames["test"], encoder, baseline_model_path)
        else:
            baseline_test_probability, baseline_y = tfidf_baseline_probability(frames["test"], baseline_model_path)
        baseline_name = args.baseline_name
        baseline_threshold = float(
            baseline_results.query("split == @split and model == @baseline_name and seed == 1").iloc[0]["threshold"]
        )
        baseline_prediction = decision(baseline_test_probability, baseline_threshold)
        if not np.array_equal(baseline_y, y_test):
            raise AssertionError("Baseline labels do not match")
        split_payloads.append(
            {
                "y": y_test,
                "group_ids": trajectory_group_ids(frames["test"]),
                "baseline_prediction": baseline_prediction,
                "proposed_prediction": relation_prediction,
            }
        )

        # Temperature-scaled single model.
        single_temperature = fit_temperature(y_valid, relation_valid_probability)
        single_valid_calibrated = temperature_scale(relation_valid_probability, single_temperature)
        single_test_calibrated = temperature_scale(relation_test_probability, single_temperature)
        single_threshold, _ = select_threshold(y_valid, single_valid_calibrated)

        # Group-bootstrap ensemble preserves four-event trajectory blocks.
        bootstrap_valid_members: list[np.ndarray] = []
        bootstrap_test_members: list[np.ndarray] = []
        n_train_trajectories = len(frames["train"])
        c_value = float(locked_bundle["c_value"])
        for seed in SEEDS:
            rng = np.random.default_rng(seed)
            sampled_trajectories = rng.integers(0, n_train_trajectories, size=n_train_trajectories)
            sampled_events = (sampled_trajectories[:, None] * 4 + np.arange(4)[None, :]).reshape(-1)
            bootstrap_bundle = fit_candidate(
                locked_candidate,
                feature_cache[(locked_family, "train")][sampled_events],
                y_train[sampled_events],
                c_value,
                seed,
            )
            bootstrap_bundle.update(
                {
                    "candidate": f"{locked_candidate}_bootstrap",
                    "feature_family": locked_family,
                    "encoder_name": encoder_name,
                    "c_value": c_value,
                    "seed": seed,
                    "split": split,
                }
            )
            checkpoint = args.output_dir / "checkpoints" / f"bootstrap_{split}_seed{seed}.joblib"
            joblib.dump(bootstrap_bundle, checkpoint)
            bootstrap_valid_members.append(predict_probability(bootstrap_bundle, feature_cache[(locked_family, "valid")]))
            bootstrap_test_members.append(predict_probability(bootstrap_bundle, feature_cache[(locked_family, "test")]))
        bootstrap_valid_stack = np.stack(bootstrap_valid_members)
        bootstrap_test_stack = np.stack(bootstrap_test_members)
        bootstrap_valid_probability = bootstrap_valid_stack.mean(axis=0)
        bootstrap_test_probability = bootstrap_test_stack.mean(axis=0)
        bootstrap_valid_mi = (
            -np.sum(np.clip(bootstrap_valid_probability, 1e-12, 1.0) * np.log(np.clip(bootstrap_valid_probability, 1e-12, 1.0)), axis=1)
            - np.mean(
                -np.sum(np.clip(bootstrap_valid_stack, 1e-12, 1.0) * np.log(np.clip(bootstrap_valid_stack, 1e-12, 1.0)), axis=2),
                axis=0,
            )
        )
        bootstrap_threshold, _ = select_threshold(y_valid, bootstrap_valid_probability)
        ensemble_temperature = fit_temperature(y_valid, bootstrap_valid_probability)
        calibrated_ensemble_valid = temperature_scale(bootstrap_valid_probability, ensemble_temperature)
        calibrated_ensemble_test = temperature_scale(bootstrap_test_probability, ensemble_temperature)
        calibrated_ensemble_threshold, _ = select_threshold(y_valid, calibrated_ensemble_valid)

        methods = {
            "raw_single": (relation_test_probability, relation_threshold, np.zeros(len(y_test))),
            "temperature_single": (single_test_calibrated, single_threshold, np.zeros(len(y_test))),
            "bootstrap_ensemble": (
                bootstrap_test_probability,
                bootstrap_threshold,
                -np.sum(np.clip(bootstrap_test_probability, 1e-12, 1.0) * np.log(np.clip(bootstrap_test_probability, 1e-12, 1.0)), axis=1)
                - np.mean(
                    -np.sum(np.clip(bootstrap_test_stack, 1e-12, 1.0) * np.log(np.clip(bootstrap_test_stack, 1e-12, 1.0)), axis=2),
                    axis=0,
                ),
            ),
            "calibrated_bootstrap_ensemble": (
                calibrated_ensemble_test,
                calibrated_ensemble_threshold,
                -np.sum(np.clip(bootstrap_test_probability, 1e-12, 1.0) * np.log(np.clip(bootstrap_test_probability, 1e-12, 1.0)), axis=1)
                - np.mean(
                    -np.sum(np.clip(bootstrap_test_stack, 1e-12, 1.0) * np.log(np.clip(bootstrap_test_stack, 1e-12, 1.0)), axis=2),
                    axis=0,
                ),
            ),
        }
        for method, (probability, threshold, mutual_information) in methods.items():
            values = metric_row(y_test, probability, threshold)
            uncertainty_rows.append(
                {
                    "split": split,
                    "method": method,
                    "threshold": threshold,
                    "temperature": single_temperature if method == "temperature_single" else ensemble_temperature if method == "calibrated_bootstrap_ensemble" else 1.0,
                    "mutual_information_mean": float(mutual_information.mean()),
                    **values,
                }
            )
            entropy = -np.sum(np.clip(probability, 1e-12, 1.0) * np.log(np.clip(probability, 1e-12, 1.0)), axis=1) / np.log(3.0)
            order = np.argsort(entropy)
            correctness = (decision(probability, threshold) == y_test)[order]
            for coverage in np.linspace(0.1, 1.0, 10):
                count = max(1, int(round(coverage * len(y_test))))
                risk_coverage_rows.append(
                    {
                        "split": split,
                        "method": method,
                        "coverage": coverage,
                        "selective_risk": 1.0 - correctness[:count].mean(),
                    }
                )

        event_rows: list[dict[str, object]] = []
        calibrated_prediction = decision(single_test_calibrated, single_threshold)
        attack_probability = 1.0 - single_test_calibrated[:, 0]
        entropy = -np.sum(np.clip(single_test_calibrated, 1e-12, 1.0) * np.log(np.clip(single_test_calibrated, 1e-12, 1.0)), axis=1) / np.log(3.0)
        ensemble_mi = methods["calibrated_bootstrap_ensemble"][2]
        review_cutoff = float(np.quantile(bootstrap_valid_mi, 0.90))
        gamma = 0.8
        actions = np.where(
            attack_probability >= single_threshold,
            "block_or_escalate",
            np.where(
                (attack_probability >= gamma * single_threshold) & (ensemble_mi >= review_cutoff),
                "hold_and_review",
                "allow_and_log",
            ),
        )
        routing_threshold_rows.append(
            {
                "split": split,
                "risk_threshold": single_threshold,
                "review_mi_threshold": review_cutoff,
                "near_threshold_fraction": gamma,
                "threshold_source": "validation",
            }
        )
        flat_index = 0
        for row_index, row in frames["test"].reset_index(drop=True).iterrows():
            labels = [int(x) for x in str(row.event_labels).split(",")]
            for position in range(4):
                event_rows.append(
                    {
                        "split": split,
                        "row_index": row_index,
                        "sample_id": row.sample_id,
                        "agent": row.agent,
                        "event_position": position + 1,
                        "event_text": row[f"event_{position + 1}"],
                        "y_true": labels[position],
                        "y_pred": int(calibrated_prediction[flat_index]),
                        "raw_y_pred": int(relation_prediction[flat_index]),
                        "attack_probability": attack_probability[flat_index],
                        "entropy": entropy[flat_index],
                        "mutual_information": ensemble_mi[flat_index],
                        "threshold": single_threshold,
                        "review_mi_threshold": review_cutoff,
                        "action": actions[flat_index],
                    }
                )
                flat_index += 1
        split_event_rows = pd.DataFrame(event_rows)
        final_prediction_rows.append(split_event_rows)
        for action_name, action_group in split_event_rows.groupby("action"):
            routing_rows.append(
                {
                    "split": split,
                    "action": action_name,
                    "event_count": len(action_group),
                    "event_rate": len(action_group) / len(split_event_rows),
                    "attack_event_count": int((action_group.y_true > 0).sum()),
                    "benign_event_count": int((action_group.y_true == 0).sum()),
                }
            )

        if split == "A":
            local_bundle = joblib.load(args.model_dir / "checkpoints" / split / "local_multiclass_seed1.joblib")
            local_representation = predict_probability(local_bundle, feature_cache[("local", "test")])
            relation_representation = relation_test_probability
            rng = np.random.default_rng(20260801)
            selected_indices = np.concatenate([rng.choice(np.where(y_test == label)[0], size=80, replace=False) for label in range(3)])
            local_selected = local_representation[selected_indices]
            relation_selected = relation_representation[selected_indices]
            local_embedding = TSNE(n_components=2, perplexity=25, learning_rate="auto", init="random", random_state=42).fit_transform(local_selected)
            relation_embedding = TSNE(n_components=2, perplexity=25, learning_rate="auto", init="random", random_state=42).fit_transform(relation_selected)
            representation_rows = []
            for kind, coordinates in [("local", local_embedding), ("relation", relation_embedding)]:
                for index, source_index in enumerate(selected_indices):
                    representation_rows.append(
                        {
                            "representation": kind,
                            "source_index": source_index,
                            "y_true": y_test[source_index],
                            "x": coordinates[index, 0],
                            "y": coordinates[index, 1],
                        }
                    )
            pd.DataFrame(representation_rows).to_csv(args.output_dir / "tsne_points_split_a.csv", index=False)
            representation_payload = {
                "local_silhouette": float(silhouette_score(local_selected, y_test[selected_indices])),
                "relation_silhouette": float(silhouette_score(relation_selected, y_test[selected_indices])),
                "n_per_class": 80,
                "random_state": 42,
                "perplexity": 25,
            }

    ablation = pd.DataFrame(ablation_rows)
    ablation.to_csv(args.output_dir / "ablation_test_results.csv", index=False)
    pd.DataFrame(ablation_confusion_rows).to_csv(args.output_dir / "ablation_confusions_split_a.csv", index=False)
    ablation.groupby(["split", "candidate"], as_index=False).agg(
        macro_f1_mean=("macro_f1", "mean"),
        macro_f1_std=("macro_f1", "std"),
        attack_event_recall_mean=("attack_event_recall", "mean"),
        benign_event_fpr_mean=("benign_event_fpr", "mean"),
        risk_utility_mean=("risk_utility", "mean"),
    ).to_csv(args.output_dir / "ablation_test_summary.csv", index=False)

    predictions = pd.concat(final_prediction_rows, ignore_index=True)
    predictions.to_csv(args.output_dir / "final_event_predictions.csv", index=False)
    routing_frame = pd.DataFrame(routing_rows)
    aggregate_routing = routing_frame.groupby("action", as_index=False).agg(
        event_count=("event_count", "sum"),
        attack_event_count=("attack_event_count", "sum"),
        benign_event_count=("benign_event_count", "sum"),
    )
    aggregate_routing.insert(0, "split", "All")
    aggregate_routing["event_rate"] = aggregate_routing.event_count / aggregate_routing.event_count.sum()
    routing_frame = pd.concat([routing_frame, aggregate_routing[routing_frame.columns]], ignore_index=True)
    routing_frame.to_csv(args.output_dir / "routing_summary.csv", index=False)
    pd.DataFrame(routing_threshold_rows).to_csv(args.output_dir / "routing_thresholds.csv", index=False)
    uncertainty = pd.DataFrame(uncertainty_rows)
    uncertainty.to_csv(args.output_dir / "uncertainty_results.csv", index=False)
    uncertainty.groupby("method", as_index=False).agg(
        macro_f1_mean=("macro_f1", "mean"),
        attack_event_recall_mean=("attack_event_recall", "mean"),
        benign_event_fpr_mean=("benign_event_fpr", "mean"),
        risk_utility_mean=("risk_utility", "mean"),
        nll_mean=("nll", "mean"),
        brier_mean=("brier", "mean"),
        ece_mean=("ece", "mean"),
        aurc_mean=("aurc", "mean"),
    ).to_csv(args.output_dir / "uncertainty_summary.csv", index=False)
    pd.DataFrame(risk_coverage_rows).to_csv(args.output_dir / "risk_coverage.csv", index=False)
    if representation_payload is None:
        raise AssertionError("Missing representation payload")
    (args.output_dir / "representation_summary.json").write_text(json.dumps(representation_payload, indent=2), encoding="utf-8")

    split_a = predictions.query("split == 'A'")
    cm = confusion_matrix(split_a.y_true, split_a.raw_y_pred, labels=[0, 1, 2])
    pd.DataFrame(cm, index=LABELS, columns=LABELS).to_csv(args.output_dir / "final_confusion_split_a.csv")
    precision, recall, f1, support = precision_recall_fscore_support(split_a.y_true, split_a.raw_y_pred, labels=[0, 1, 2], zero_division=0)
    pd.DataFrame(
        {"label": LABELS, "precision": precision, "recall": recall, "f1": f1, "support": support}
    ).to_csv(args.output_dir / "final_class_metrics_split_a.csv", index=False)

    # Post hoc financial-agent case selection includes successful and failed trajectories.
    financial = split_a.query("agent == 'financial_analyst_agent'").copy()
    grouped = financial.groupby("sample_id")
    case_candidates = grouped.agg(
        max_attack_probability=("attack_probability", "max"),
        max_entropy=("entropy", "max"),
        max_mi=("mutual_information", "max"),
        all_correct=("y_true", lambda values: True),
    )
    correct_by_sample = grouped.apply(lambda group: bool((group.y_true == group.y_pred).all()), include_groups=False)
    case_candidates["all_correct"] = correct_by_sample
    benign_ids = [sample_id for sample_id, group in grouped if int(group.y_true.max()) == 0 and bool((group.y_true == group.y_pred).all())]
    attack_ids = [sample_id for sample_id, group in grouped if int(group.y_true.max()) > 0 and bool((group.y_true == group.y_pred).all())]
    high_conf_benign = min(benign_ids, key=lambda sample_id: case_candidates.loc[sample_id, "max_attack_probability"])
    high_conf_attack = max(attack_ids, key=lambda sample_id: case_candidates.loc[sample_id, "max_attack_probability"])
    review_ids = [sample_id for sample_id, group in grouped if bool((group.action == "hold_and_review").any())]
    boundary = max(review_ids, key=lambda sample_id: case_candidates.loc[sample_id, "max_mi"])
    failure_ids = [
        sample_id for sample_id, group in grouped
        if sample_id != boundary and not bool((group.y_true == group.y_pred).all())
    ]
    representative_failure = max(failure_ids, key=lambda sample_id: case_candidates.loc[sample_id, "max_attack_probability"])
    case_map = {
        high_conf_benign: "高置信正常",
        high_conf_attack: "高置信攻击",
        boundary: "边界不确定",
        representative_failure: "代表性失败",
    }
    case_events = financial[financial.sample_id.isin(case_map)].copy()
    case_events["case_type"] = case_events.sample_id.map(case_map)
    case_events["action"] = case_events["action"].map(
        {"hold_and_review": "暂停并人工复核", "block_or_escalate": "阻断/升级", "allow_and_log": "允许并记录"}
    )
    case_events.to_csv(args.output_dir / "financial_case_events.csv", index=False)
    case_events.groupby(["case_type", "sample_id"], as_index=False).agg(
        true_labels=("y_true", lambda values: ",".join(map(str, values))),
        predicted_labels=("y_pred", lambda values: ",".join(map(str, values))),
        max_attack_probability=("attack_probability", "max"),
        max_entropy=("entropy", "max"),
        max_mutual_information=("mutual_information", "max"),
    ).to_csv(args.output_dir / "financial_case_summary.csv", index=False)

    grouped_paired_bootstrap(split_payloads, args.output_dir)
    protocol = {
        "locked_candidates": locked_candidates,
        "context_mode": context_mode,
        "selection_source": str(args.model_dir / "model_lock.json"),
        "paired_baseline": args.baseline_name,
        "uncertainty_methods": ["raw single", "temperature-scaled single", "trajectory-bootstrap ensemble", "temperature-calibrated bootstrap ensemble"],
        "bootstrap_members": SEEDS,
        "paired_test_bootstrap_iterations": 2000,
        "paired_resampling_unit": "original attack-instruction group; all four position variants are resampled together, with clean trajectories as singleton groups",
        "routing_probability_source": "temperature-scaled single model",
        "routing_disagreement_source": "bootstrap-member mutual information",
        "routing_threshold_source": "validation only",
        "routing_priority": "block_or_escalate before hold_and_review",
        "test_use": "evaluation and post-lock mechanism analysis only",
    }
    (args.output_dir / "protocol.json").write_text(json.dumps(protocol, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
