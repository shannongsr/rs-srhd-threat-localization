from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer

from evaluate_fuzzy_routing import build_features
from train_expanded_event_baselines import metric_values
from train_sbert_relational_hierarchy import SEEDS, THRESHOLDS, choose_device, encode_frame, predict_probability


def structured_probability(probability: np.ndarray, mode: str) -> np.ndarray:
    trajectories = probability.reshape(-1, 4, 3)
    risk = trajectories[:, :, 1:].sum(axis=-1)
    subtype = trajectories[:, :, 1:] / np.maximum(risk[:, :, None], 1e-12)
    if mode == "threshold_top1":
        presence = risk.max(axis=1)
        location = risk.argmax(axis=1)
    elif mode == "exclusive_odds":
        odds = risk / np.maximum(1.0 - risk, 1e-12)
        attack_mass = odds / (1.0 + odds.sum(axis=1, keepdims=True))
        presence = attack_mass.sum(axis=1)
        location = odds.argmax(axis=1)
    elif mode == "noisy_or_top1":
        presence = 1.0 - np.prod(1.0 - risk, axis=1)
        location = risk.argmax(axis=1)
    else:
        raise ValueError(mode)
    result = np.zeros_like(trajectories)
    result[:, :, 0] = 1.0
    row = np.arange(len(trajectories))
    chosen_subtype = subtype[row, location]
    result[row, location, 0] = 1.0 - presence
    result[row, location, 1:] = presence[:, None] * chosen_subtype
    return result.reshape(-1, 3)


def select(y: np.ndarray, probability: np.ndarray) -> tuple[float, dict[str, float]]:
    feasible = []
    for threshold in THRESHOLDS:
        values = metric_values(y, probability, float(threshold))
        if values["benign_event_fpr"] <= 0.10 + 1e-12:
            feasible.append((values["macro_f1"], values["risk_utility"], -float(threshold), values))
    best = max(feasible, key=lambda x: x[:3])
    return -best[2], best[3]


def root_group(sample_id: str) -> str:
    return re.sub(r"_pos[0-3]$", "", str(sample_id))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-dir", type=Path, default=Path("results/sbert_relational_hierarchy_prefix_v1"))
    parser.add_argument("--output-dir", type=Path, default=Path("results/asoc_single_intervention_decoder_v1"))
    parser.add_argument("--split-a", type=Path, default=Path("data/event_group_split_v2"))
    parser.add_argument("--split-b", type=Path, default=Path("data/event_group_split_b_v2"))
    parser.add_argument("--split-c", type=Path, default=Path("data/event_group_split_c_v2"))
    parser.add_argument("--device", default="auto")
    parser.add_argument("--bootstrap", type=int, default=2000)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    split_paths = {"A": args.split_a, "B": args.split_b, "C": args.split_c}
    lock = json.loads((args.model_dir / "model_lock.json").read_text(encoding="utf-8"))
    locked = lock["locked_candidates"]
    encoder = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2", device=choose_device(args.device))
    rows = []
    events = []
    payloads = []
    for split, path in split_paths.items():
        frames = {part: pd.read_csv(path / f"{part}.csv") for part in ("valid", "test")}
        encoded = {part: encode_frame(frames[part], encoder) for part in frames}
        family = locked[split].split("_")[0]
        transformer = None
        if family == "hybrid":
            transformer = joblib.load(args.model_dir / "feature_transformers" / f"split_{split}_tfidf_svd.joblib")
        x = {part: build_features(frames[part], encoded[part], family, transformer) for part in frames}
        y_valid = encoded["valid"][1].reshape(-1)
        y_test = encoded["test"][1].reshape(-1)
        group = np.repeat(frames["test"].sample_id.map(root_group).to_numpy(), 4)
        for seed in SEEDS:
            bundle = joblib.load(args.model_dir / "checkpoints" / split / f"{locked[split]}_seed{seed}.joblib")
            valid_raw = predict_probability(bundle, x["valid"])
            test_raw = predict_probability(bundle, x["test"])
            for method in ("independent", "threshold_top1", "exclusive_odds", "noisy_or_top1"):
                if method == "independent":
                    valid_probability = valid_raw
                    test_probability = test_raw
                    threshold = float(bundle["threshold"])
                    valid_values = metric_values(y_valid, valid_probability, threshold)
                elif method == "threshold_top1":
                    valid_probability = structured_probability(valid_raw, method)
                    test_probability = structured_probability(test_raw, method)
                    threshold = float(bundle["threshold"])
                    valid_values = metric_values(y_valid, valid_probability, threshold)
                else:
                    valid_probability = structured_probability(valid_raw, method)
                    test_probability = structured_probability(test_raw, method)
                    threshold, valid_values = select(y_valid, valid_probability)
                test_values = metric_values(y_test, test_probability, threshold)
                prediction = test_probability.argmax(axis=1)
                prediction[test_probability[:, 1:].sum(axis=1) < threshold] = 0
                rows.append({"split": split, "seed": seed, "method": method, "threshold": threshold, **{f"validation_{k}": v for k, v in valid_values.items()}, **test_values})
                events.append(pd.DataFrame({"split": split, "seed": seed, "method": method, "event_index": np.arange(len(y_test)), "y_true": y_test, "prediction": prediction, "group": group}))
                if seed == 42 and method in ("independent", "exclusive_odds"):
                    payloads.append({"split": split, "method": method, "y": y_test, "prediction": prediction, "group": group})
        print(f"completed split={split}", flush=True)
    results = pd.DataFrame(rows)
    results.to_csv(args.output_dir / "results.csv", index=False)
    pd.concat(events, ignore_index=True).to_csv(args.output_dir / "event_predictions.csv", index=False)
    summary = results.groupby("method", as_index=False).agg(
        macro_f1_mean=("macro_f1", "mean"), macro_f1_std=("macro_f1", "std"),
        attack_event_recall_mean=("attack_event_recall", "mean"),
        attack_detection_recall_mean=("attack_detection_recall", "mean"),
        benign_event_fpr_mean=("benign_event_fpr", "mean"), risk_utility_mean=("risk_utility", "mean"),
    )
    summary.to_csv(args.output_dir / "summary.csv", index=False)

    by_key = {(p["split"], p["method"]): p for p in payloads}
    rng = np.random.default_rng(20260814)
    boot = []
    for iteration in range(args.bootstrap):
        old_y, old_p, new_y, new_p = [], [], [], []
        for split in split_paths:
            base = by_key[(split, "independent")]
            proposed = by_key[(split, "exclusive_odds")]
            groups = pd.unique(base["group"])
            sampled = rng.choice(groups, len(groups), replace=True)
            idx = np.concatenate([np.flatnonzero(base["group"] == value) for value in sampled])
            old_y.append(base["y"][idx]); old_p.append(base["prediction"][idx])
            new_y.append(proposed["y"][idx]); new_p.append(proposed["prediction"][idx])
        y = np.concatenate(old_y); p0 = np.concatenate(old_p); p1 = np.concatenate(new_p)
        def direct_metrics(pred: np.ndarray) -> tuple[float, float, float]:
            from sklearn.metrics import f1_score
            attack = y > 0; benign = ~attack
            return float(f1_score(y, pred, average="macro", zero_division=0)), float(((pred == y) & attack).sum() / attack.sum()), float(((pred > 0) & benign).sum() / benign.sum())
        m0 = direct_metrics(p0); m1 = direct_metrics(p1)
        boot.append({"iteration": iteration, "macro_f1_delta": m1[0]-m0[0], "attack_event_recall_delta": m1[1]-m0[1], "benign_event_fpr_delta": m1[2]-m0[2]})
    boot = pd.DataFrame(boot)
    boot.to_csv(args.output_dir / "grouped_bootstrap.csv", index=False)
    boot_summary = []
    for metric in ("macro_f1_delta", "attack_event_recall_delta", "benign_event_fpr_delta"):
        value = boot[metric].to_numpy()
        boot_summary.append({"metric": metric, "mean": value.mean(), "ci_low": np.quantile(value, .025), "ci_high": np.quantile(value, .975), "probability_positive": float((value > 0).mean())})
    pd.DataFrame(boot_summary).to_csv(args.output_dir / "grouped_bootstrap_summary.csv", index=False)
    print(summary.to_string(index=False), flush=True)
    print(pd.DataFrame(boot_summary).to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
