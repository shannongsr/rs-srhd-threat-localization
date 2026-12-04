from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer

from analyze_final_relational_model import fit_temperature, temperature_scale
from train_expanded_event_baselines import flatten
from train_sbert_relational_hierarchy import (
    SEEDS,
    choose_device,
    encode_frame,
    feature_matrix,
    predict_probability,
    select_threshold,
)


REVIEW_BUDGETS = (0.005, 0.01, 0.02, 0.05)


def mutual_information(member_probability: np.ndarray) -> np.ndarray:
    mean_probability = member_probability.mean(axis=0)
    mean_clipped = np.clip(mean_probability, 1e-12, 1.0)
    member_clipped = np.clip(member_probability, 1e-12, 1.0)
    predictive_entropy = -(mean_clipped * np.log(mean_clipped)).sum(axis=1)
    expected_entropy = np.mean(-(member_clipped * np.log(member_clipped)).sum(axis=2), axis=0)
    return predictive_entropy - expected_entropy


def policy_metrics(y: np.ndarray, action: np.ndarray) -> dict[str, float | int]:
    attack = y > 0
    benign = ~attack
    intervention = action != "allow"
    review = action == "review"
    block = action == "block"
    attack_count = int(attack.sum())
    benign_count = int(benign.sum())
    event_count = len(y)
    return {
        "event_count": event_count,
        "attack_count": attack_count,
        "benign_count": benign_count,
        "attack_captured": int((attack & intervention).sum()),
        "benign_intervened": int((benign & intervention).sum()),
        "review_count": int(review.sum()),
        "block_count": int(block.sum()),
        "attack_capture_rate": float((attack & intervention).sum() / max(1, attack_count)),
        "benign_intervention_rate": float((benign & intervention).sum() / max(1, benign_count)),
        "review_burden": float(review.sum() / event_count),
        "block_rate": float(block.sum() / event_count),
    }


def hard_actions(risk: np.ndarray, mi: np.ndarray, tau: float, gamma: float, delta: float) -> np.ndarray:
    action = np.full(len(risk), "allow", dtype=object)
    action[(risk < tau) & (risk >= gamma * tau) & (mi >= delta)] = "review"
    action[risk >= tau] = "block"
    return action


def fuzzy_actions(
    risk: np.ndarray,
    mi: np.ndarray,
    tau: float,
    gamma: float,
    mi_low: float,
    mi_high: float,
    risk_weight: float,
    activation_threshold: float,
) -> tuple[np.ndarray, np.ndarray]:
    lower_risk = gamma * tau
    risk_membership = np.clip((risk - lower_risk) / max(tau - lower_risk, 1e-9), 0.0, 1.0)
    disagreement_membership = np.clip((mi - mi_low) / max(mi_high - mi_low, 1e-12), 0.0, 1.0)
    # Weighted geometric conjunction retains the fuzzy AND interpretation while
    # permitting risk and disagreement to have different validation-selected importance.
    activation = np.power(risk_membership + 1e-12, risk_weight) * np.power(
        disagreement_membership + 1e-12, 1.0 - risk_weight
    )
    action = np.full(len(risk), "allow", dtype=object)
    action[(risk < tau) & (activation >= activation_threshold)] = "review"
    action[risk >= tau] = "block"
    return action, activation


def candidate_score(metrics: dict[str, float | int]) -> tuple[float, float, float]:
    return (
        float(metrics["attack_capture_rate"]),
        -float(metrics["benign_intervention_rate"]),
        -float(metrics["review_burden"]),
    )


def valid_candidate(metrics: dict[str, float | int], review_budget: float) -> bool:
    # One-event tolerance avoids infeasibility caused only by the discrete validation-set size.
    tolerance = 1.0 / int(metrics["event_count"])
    return (
        float(metrics["review_burden"]) <= review_budget + tolerance + 1e-12
        and float(metrics["benign_intervention_rate"]) <= 0.10 + 1e-12
    )


def selected_hard_policy(
    y_valid: np.ndarray,
    risk_valid: np.ndarray,
    mi_valid: np.ndarray,
    tau: float,
    review_budget: float,
) -> dict[str, object]:
    options = []
    for gamma in np.arange(0.40, 0.91, 0.05):
        for quantile in (0.50, 0.60, 0.70, 0.80, 0.90, 0.95, 0.99, 1.01):
            delta = np.inf if quantile > 1.0 else float(np.quantile(mi_valid, quantile))
            action = hard_actions(risk_valid, mi_valid, tau, float(gamma), delta)
            metrics = policy_metrics(y_valid, action)
            if valid_candidate(metrics, review_budget):
                options.append((candidate_score(metrics), gamma, quantile, delta, metrics))
    if not options:
        raise RuntimeError("No feasible hard-routing policy")
    chosen = max(options, key=lambda item: item[0])
    return {
        "gamma": float(chosen[1]),
        "mi_quantile": float(chosen[2]),
        "mi_threshold": float(chosen[3]),
        "validation_metrics": chosen[4],
    }


def selected_fuzzy_policy(
    y_valid: np.ndarray,
    risk_valid: np.ndarray,
    mi_valid: np.ndarray,
    tau: float,
    review_budget: float,
) -> dict[str, object]:
    options = []
    for gamma in np.arange(0.40, 0.91, 0.05):
        for low_quantile in (0.40, 0.50, 0.60, 0.70, 0.80):
            for high_quantile in (0.85, 0.90, 0.95, 0.99):
                if high_quantile <= low_quantile:
                    continue
                mi_low = float(np.quantile(mi_valid, low_quantile))
                mi_high = float(np.quantile(mi_valid, high_quantile))
                for risk_weight in (0.35, 0.50, 0.65):
                    for activation_threshold in (0.20, 0.30, 0.40, 0.50, 0.60, 0.70, 0.80, 1.01):
                        action, _ = fuzzy_actions(
                            risk_valid,
                            mi_valid,
                            tau,
                            float(gamma),
                            mi_low,
                            mi_high,
                            risk_weight,
                            activation_threshold,
                        )
                        metrics = policy_metrics(y_valid, action)
                        if valid_candidate(metrics, review_budget):
                            smoothness = -abs(risk_weight - 0.5)
                            options.append(
                                (
                                    (*candidate_score(metrics), smoothness),
                                    gamma,
                                    low_quantile,
                                    high_quantile,
                                    mi_low,
                                    mi_high,
                                    risk_weight,
                                    activation_threshold,
                                    metrics,
                                )
                            )
    if not options:
        raise RuntimeError("No feasible fuzzy-routing policy")
    chosen = max(options, key=lambda item: item[0])
    return {
        "gamma": float(chosen[1]),
        "mi_low_quantile": float(chosen[2]),
        "mi_high_quantile": float(chosen[3]),
        "mi_low": float(chosen[4]),
        "mi_high": float(chosen[5]),
        "risk_weight": float(chosen[6]),
        "activation_threshold": float(chosen[7]),
        "validation_metrics": chosen[8],
    }


def build_features(
    frame: pd.DataFrame,
    encoded: tuple[np.ndarray, np.ndarray, np.ndarray],
    family: str,
    transformer: dict[str, object] | None,
) -> np.ndarray:
    embeddings, _, structured = encoded
    if family == "hybrid":
        if transformer is None:
            raise ValueError("Hybrid model requires lexical transformer")
        texts = flatten(frame)[0]
        lexical = transformer["svd"].transform(transformer["vectorizer"].transform(texts))
        lexical_events = lexical.reshape(len(frame), 4, -1)
        auxiliary = np.concatenate([structured, lexical_events], axis=-1)
        return feature_matrix(embeddings, auxiliary, "relation", "prefix")
    return feature_matrix(embeddings, structured, family, "prefix")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-dir", type=Path, default=Path("results/sbert_relational_hierarchy_prefix_v1"))
    parser.add_argument("--uncertainty-dir", type=Path, default=Path("results/final_relational_model_prefix_v1"))
    parser.add_argument("--output-dir", type=Path, default=Path("results/fuzzy_routing_pilot_v1"))
    parser.add_argument("--split-a", type=Path, default=Path("data/event_group_split_v2"))
    parser.add_argument("--split-b", type=Path, default=Path("data/event_group_split_b_v2"))
    parser.add_argument("--split-c", type=Path, default=Path("data/event_group_split_c_v2"))
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    split_paths = {"A": args.split_a, "B": args.split_b, "C": args.split_c}
    lock = json.loads((args.model_dir / "model_lock.json").read_text(encoding="utf-8"))
    locked_candidates = lock["locked_candidates"]
    encoder = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2", device=choose_device(args.device))
    result_rows: list[dict[str, object]] = []
    policy_rows: list[dict[str, object]] = []
    action_rows: list[pd.DataFrame] = []

    for split, data_path in split_paths.items():
        frames = {partition: pd.read_csv(data_path / f"{partition}.csv") for partition in ("valid", "test")}
        encoded = {partition: encode_frame(frames[partition], encoder) for partition in frames}
        candidate = locked_candidates[split]
        family = candidate.split("_")[0]
        transformer = None
        if family == "hybrid":
            transformer = joblib.load(args.model_dir / "feature_transformers" / f"split_{split}_tfidf_svd.joblib")
        features = {
            partition: build_features(frames[partition], encoded[partition], family, transformer)
            for partition in frames
        }
        y_valid = encoded["valid"][1].reshape(-1)
        y_test = encoded["test"][1].reshape(-1)
        bundle = joblib.load(args.model_dir / "checkpoints" / split / f"{candidate}_seed1.joblib")
        valid_probability = predict_probability(bundle, features["valid"])
        test_probability = predict_probability(bundle, features["test"])
        temperature = fit_temperature(y_valid, valid_probability)
        calibrated_valid = temperature_scale(valid_probability, temperature)
        calibrated_test = temperature_scale(test_probability, temperature)
        tau, _ = select_threshold(y_valid, calibrated_valid)
        risk_valid = 1.0 - calibrated_valid[:, 0]
        risk_test = 1.0 - calibrated_test[:, 0]

        bootstrap_valid = []
        bootstrap_test = []
        for seed in SEEDS:
            bootstrap_bundle = joblib.load(args.uncertainty_dir / "checkpoints" / f"bootstrap_{split}_seed{seed}.joblib")
            bootstrap_valid.append(predict_probability(bootstrap_bundle, features["valid"]))
            bootstrap_test.append(predict_probability(bootstrap_bundle, features["test"]))
        mi_valid = mutual_information(np.stack(bootstrap_valid))
        mi_test = mutual_information(np.stack(bootstrap_test))

        risk_only_valid_action = hard_actions(risk_valid, mi_valid, tau, 1.0, np.inf)
        risk_only_test_action = hard_actions(risk_test, mi_test, tau, 1.0, np.inf)
        fixed_delta = float(np.quantile(mi_valid, 0.90))
        fixed_valid_action = hard_actions(risk_valid, mi_valid, tau, 0.80, fixed_delta)
        fixed_test_action = hard_actions(risk_test, mi_test, tau, 0.80, fixed_delta)
        for method, valid_action, test_action, parameters in (
            ("risk_only", risk_only_valid_action, risk_only_test_action, {}),
            ("fixed_hard", fixed_valid_action, fixed_test_action, {"gamma": 0.8, "mi_threshold": fixed_delta}),
        ):
            valid_metrics = policy_metrics(y_valid, valid_action)
            test_metrics = policy_metrics(y_test, test_action)
            result_rows.append(
                {
                    "split": split,
                    "review_budget": np.nan,
                    "method": method,
                    **{f"validation_{key}": value for key, value in valid_metrics.items()},
                    **test_metrics,
                }
            )
            policy_rows.append({"split": split, "review_budget": np.nan, "method": method, "tau": tau, **parameters})

        for budget in REVIEW_BUDGETS:
            hard = selected_hard_policy(y_valid, risk_valid, mi_valid, tau, budget)
            hard_test_action = hard_actions(
                risk_test, mi_test, tau, hard["gamma"], hard["mi_threshold"]
            )
            hard_test_metrics = policy_metrics(y_test, hard_test_action)
            result_rows.append(
                {
                    "split": split,
                    "review_budget": budget,
                    "method": "tuned_hard",
                    **{f"validation_{key}": value for key, value in hard["validation_metrics"].items()},
                    **hard_test_metrics,
                }
            )
            policy_rows.append(
                {
                    "split": split,
                    "review_budget": budget,
                    "method": "tuned_hard",
                    "tau": tau,
                    **{key: value for key, value in hard.items() if key != "validation_metrics"},
                }
            )

            fuzzy = selected_fuzzy_policy(y_valid, risk_valid, mi_valid, tau, budget)
            fuzzy_test_action, fuzzy_activation = fuzzy_actions(
                risk_test,
                mi_test,
                tau,
                fuzzy["gamma"],
                fuzzy["mi_low"],
                fuzzy["mi_high"],
                fuzzy["risk_weight"],
                fuzzy["activation_threshold"],
            )
            fuzzy_test_metrics = policy_metrics(y_test, fuzzy_test_action)
            result_rows.append(
                {
                    "split": split,
                    "review_budget": budget,
                    "method": "fuzzy",
                    **{f"validation_{key}": value for key, value in fuzzy["validation_metrics"].items()},
                    **fuzzy_test_metrics,
                }
            )
            policy_rows.append(
                {
                    "split": split,
                    "review_budget": budget,
                    "method": "fuzzy",
                    "tau": tau,
                    **{key: value for key, value in fuzzy.items() if key != "validation_metrics"},
                }
            )
            event_frame = pd.DataFrame(
                {
                    "split": split,
                    "review_budget": budget,
                    "y_true": y_test,
                    "risk": risk_test,
                    "mutual_information": mi_test,
                    "fuzzy_activation": fuzzy_activation,
                    "fuzzy_action": fuzzy_test_action,
                    "hard_action": hard_test_action,
                }
            )
            action_rows.append(event_frame)
        print(f"completed split={split}", flush=True)

    results = pd.DataFrame(result_rows)
    results.to_csv(args.output_dir / "split_results.csv", index=False)
    pd.DataFrame(policy_rows).to_csv(args.output_dir / "selected_policies.csv", index=False)
    pd.concat(action_rows, ignore_index=True).to_csv(args.output_dir / "event_actions.csv", index=False)

    aggregate_rows = []
    for (budget, method), group in results.dropna(subset=["review_budget"]).groupby(["review_budget", "method"]):
        attack_count = int(group.attack_count.sum())
        benign_count = int(group.benign_count.sum())
        event_count = int(group.event_count.sum())
        aggregate_rows.append(
            {
                "review_budget": budget,
                "method": method,
                "attack_capture_rate": group.attack_captured.sum() / attack_count,
                "benign_intervention_rate": group.benign_intervened.sum() / benign_count,
                "review_burden": group.review_count.sum() / event_count,
                "block_rate": group.block_count.sum() / event_count,
                "attack_captured": int(group.attack_captured.sum()),
                "benign_intervened": int(group.benign_intervened.sum()),
                "review_count": int(group.review_count.sum()),
            }
        )
    fixed = results.query("method in ['risk_only', 'fixed_hard']")
    for method, group in fixed.groupby("method"):
        aggregate_rows.append(
            {
                "review_budget": np.nan,
                "method": method,
                "attack_capture_rate": group.attack_captured.sum() / group.attack_count.sum(),
                "benign_intervention_rate": group.benign_intervened.sum() / group.benign_count.sum(),
                "review_burden": group.review_count.sum() / group.event_count.sum(),
                "block_rate": group.block_count.sum() / group.event_count.sum(),
                "attack_captured": int(group.attack_captured.sum()),
                "benign_intervened": int(group.benign_intervened.sum()),
                "review_count": int(group.review_count.sum()),
            }
        )
    aggregate = pd.DataFrame(aggregate_rows).sort_values(["review_budget", "method"], na_position="last")
    aggregate.to_csv(args.output_dir / "aggregate_results.csv", index=False)
    print(aggregate.to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
