from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch
from sentence_transformers import SentenceTransformer
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import FeatureUnion

from train_expanded_event_baselines import flatten, metric_values, structured_features


SEEDS = [1, 7, 21, 42, 84]
CANDIDATES = [
    "local_multiclass",
    "local_hierarchical",
    "relation_multiclass",
    "relation_hierarchical",
    "hybrid_multiclass",
    "hybrid_hierarchical",
]
C_GRID = [0.03, 0.1, 0.3, 1.0, 3.0, 10.0]
THRESHOLDS = np.linspace(0.30, 0.999, 700)


def choose_device(name: str) -> str:
    if name != "auto":
        return name
    if torch.cuda.is_available():
        return "cuda"
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def encode_frame(frame: pd.DataFrame, encoder: SentenceTransformer) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    texts, labels, positions, numeric = flatten(frame)
    embeddings = encoder.encode(
        texts,
        batch_size=64,
        show_progress_bar=False,
        normalize_embeddings=True,
    ).astype(np.float64)
    return embeddings.reshape(len(frame), 4, -1), labels.reshape(len(frame), 4), structured_features(positions, numeric).reshape(len(frame), 4, -1).astype(np.float64)


def feature_matrix(
    embeddings: np.ndarray,
    structured: np.ndarray,
    family: str,
    context_mode: str = "full",
) -> np.ndarray:
    n_trajectories, n_events, dim = embeddings.shape
    if family == "local":
        features = np.concatenate([embeddings, structured], axis=-1)
        return np.ascontiguousarray(features.reshape(n_trajectories * n_events, -1))

    adjacency = np.asarray(
        [
            [1.0, 1.0, 0.5, 0.0],
            [1.0, 1.0, 1.0, 0.5],
            [0.5, 1.0, 1.0, 1.0],
            [0.0, 0.5, 1.0, 1.0],
        ],
        dtype=np.float64,
    )
    if context_mode == "prefix":
        adjacency = np.tril(adjacency)
    elif context_mode != "full":
        raise ValueError(f"Unknown context mode: {context_mode}")
    adjacency /= adjacency.sum(axis=1, keepdims=True)
    neighbor = np.einsum("ij,njd->nid", adjacency, embeddings)
    if context_mode == "prefix":
        trajectory_mean = np.stack(
            [embeddings[:, : position + 1].mean(axis=1) for position in range(n_events)],
            axis=1,
        )
    else:
        trajectory_mean = embeddings.mean(axis=1, keepdims=True)
        trajectory_mean = np.repeat(trajectory_mean, n_events, axis=1)
    pairwise_similarity = np.einsum("nid,njd->nij", embeddings, embeddings)
    if context_mode == "prefix":
        pairwise_similarity *= np.tril(np.ones((n_events, n_events), dtype=np.float64))[None, :, :]
    relation_features = np.concatenate(
        [
            embeddings,
            neighbor,
            trajectory_mean,
            embeddings - neighbor,
            embeddings - trajectory_mean,
            embeddings * neighbor,
            pairwise_similarity,
            structured,
        ],
        axis=-1,
    )
    if relation_features.shape[-1] != 6 * dim + 4 + structured.shape[-1]:
        raise AssertionError("Unexpected relation feature dimension")
    return np.ascontiguousarray(relation_features.reshape(n_trajectories * n_events, -1))


def fit_multiclass(x: np.ndarray, y: np.ndarray, c_value: float, seed: int) -> dict[str, object]:
    classifier = LogisticRegression(
        max_iter=4000,
        class_weight="balanced",
        C=c_value,
        solver="liblinear",
        random_state=seed,
    )
    classifier.fit(x, y)
    return {"head": "multiclass", "classifier": classifier}


def fit_hierarchical(x: np.ndarray, y: np.ndarray, c_value: float, seed: int) -> dict[str, object]:
    attack_head = LogisticRegression(
        max_iter=4000,
        class_weight="balanced",
        C=c_value,
        solver="liblinear",
        random_state=seed,
    )
    subtype_head = LogisticRegression(
        max_iter=4000,
        class_weight="balanced",
        C=c_value,
        solver="liblinear",
        random_state=seed,
    )
    attack_head.fit(x, (y > 0).astype(int))
    attack_mask = y > 0
    subtype_head.fit(x[attack_mask], (y[attack_mask] - 1).astype(int))
    return {"head": "hierarchical", "attack_head": attack_head, "subtype_head": subtype_head}


def predict_probability(bundle: dict[str, object], x: np.ndarray) -> np.ndarray:
    with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
        if bundle["head"] == "multiclass":
            probability = bundle["classifier"].predict_proba(x)
        else:
            attack_probability = bundle["attack_head"].predict_proba(x)[:, 1]
            subtype_probability = bundle["subtype_head"].predict_proba(x)
            probability = np.column_stack(
                [
                    1.0 - attack_probability,
                    attack_probability * subtype_probability[:, 0],
                    attack_probability * subtype_probability[:, 1],
                ]
            )
    if not np.isfinite(probability).all():
        raise FloatingPointError("Non-finite probabilities")
    return probability


def fit_candidate(candidate: str, x: np.ndarray, y: np.ndarray, c_value: float, seed: int) -> dict[str, object]:
    if candidate.endswith("multiclass"):
        return fit_multiclass(x, y, c_value, seed)
    return fit_hierarchical(x, y, c_value, seed)


def select_threshold(y: np.ndarray, probability: np.ndarray) -> tuple[float, dict[str, float]]:
    feasible: list[tuple[float, float, float, dict[str, float]]] = []
    for threshold in THRESHOLDS:
        values = metric_values(y, probability, float(threshold))
        if values["benign_event_fpr"] <= 0.10 + 1e-12:
            feasible.append((values["macro_f1"], values["risk_utility"], -float(threshold), values))
    if not feasible:
        raise RuntimeError("No threshold satisfies the validation FPR constraint")
    best = max(feasible, key=lambda item: (item[0], item[1], item[2]))
    return -best[2], best[3]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=Path, default=Path("results/sbert_relational_hierarchy"))
    parser.add_argument("--split-a", type=Path, default=Path("data/event_group_split"))
    parser.add_argument("--split-b", type=Path, default=Path("data/event_group_split_b"))
    parser.add_argument("--split-c", type=Path, default=Path("data/event_group_split_c"))
    parser.add_argument("--device", default="auto")
    parser.add_argument("--context-mode", choices=["full", "prefix"], default="full")
    parser.add_argument("--encoder-name", default="sentence-transformers/all-MiniLM-L6-v2")
    parser.add_argument("--seeds", default=",".join(str(seed) for seed in SEEDS))
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_dir = args.output_dir / "checkpoints"
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    split_paths = {
        "A": args.split_a,
        "B": args.split_b,
        "C": args.split_c,
    }
    device = choose_device(args.device)
    encoder_name = args.encoder_name
    seeds = [int(value.strip()) for value in args.seeds.split(",") if value.strip()]
    if not seeds:
        raise ValueError("At least one seed is required")
    encoder = SentenceTransformer(encoder_name, device=device)
    encoded: dict[str, dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]]] = {}
    frames: dict[str, dict[str, pd.DataFrame]] = {}
    hybrid_structured: dict[str, dict[str, np.ndarray]] = {}
    transformer_dir = args.output_dir / "feature_transformers"
    transformer_dir.mkdir(parents=True, exist_ok=True)
    for split, path in split_paths.items():
        encoded[split] = {}
        frames[split] = {}
        for partition in ["train", "valid", "test"]:
            frames[split][partition] = pd.read_csv(path / f"{partition}.csv")
            encoded[split][partition] = encode_frame(frames[split][partition], encoder)
        text = {partition: flatten(frames[split][partition])[0] for partition in frames[split]}
        vectorizer = FeatureUnion(
            [
                ("word", TfidfVectorizer(ngram_range=(1, 2), min_df=1, max_features=10000)),
                ("char", TfidfVectorizer(analyzer="char", ngram_range=(3, 5), min_df=1, max_features=10000)),
            ]
        )
        train_sparse = vectorizer.fit_transform(text["train"])
        components = min(128, train_sparse.shape[0] - 1, train_sparse.shape[1] - 1)
        svd = TruncatedSVD(n_components=components, algorithm="arpack", random_state=42)
        lexical = {"train": svd.fit_transform(train_sparse)}
        lexical["valid"] = svd.transform(vectorizer.transform(text["valid"]))
        lexical["test"] = svd.transform(vectorizer.transform(text["test"]))
        hybrid_structured[split] = {}
        for partition in frames[split]:
            base_structured = encoded[split][partition][2]
            lexical_events = lexical[partition].reshape(len(frames[split][partition]), 4, -1)
            hybrid_structured[split][partition] = np.concatenate([base_structured, lexical_events], axis=-1)
        joblib.dump(
            {"vectorizer": vectorizer, "svd": svd, "components": components},
            transformer_dir / f"split_{split}_tfidf_svd.joblib",
        )

    validation_rows: list[dict[str, object]] = []
    selected_by_candidate: dict[tuple[str, str, int], tuple[dict[str, object], float, float]] = {}
    start = time.perf_counter()
    for split in split_paths:
        train_embedding, train_labels, train_structured = encoded[split]["train"]
        valid_embedding, valid_labels, valid_structured = encoded[split]["valid"]
        for candidate in CANDIDATES:
            family = candidate.split("_")[0]
            train_auxiliary = hybrid_structured[split]["train"] if family == "hybrid" else train_structured
            valid_auxiliary = hybrid_structured[split]["valid"] if family == "hybrid" else valid_structured
            feature_family = "relation" if family == "hybrid" else family
            x_train = feature_matrix(train_embedding, train_auxiliary, feature_family, args.context_mode)
            x_valid = feature_matrix(valid_embedding, valid_auxiliary, feature_family, args.context_mode)
            y_train = train_labels.reshape(-1)
            y_valid = valid_labels.reshape(-1)
            for seed in seeds:
                best: tuple[float, float, float, float, dict[str, object], dict[str, float]] | None = None
                for c_value in C_GRID:
                    bundle = fit_candidate(candidate, x_train, y_train, c_value, seed)
                    probability = predict_probability(bundle, x_valid)
                    threshold, values = select_threshold(y_valid, probability)
                    score = (values["macro_f1"], values["risk_utility"], -c_value, -threshold)
                    if best is None or score > best[:4]:
                        best = (*score, bundle, values)
                assert best is not None
                _, _, negative_c, negative_threshold, bundle, values = best
                c_value = -negative_c
                threshold = -negative_threshold
                candidate_checkpoint_dir = checkpoint_dir / split
                candidate_checkpoint_dir.mkdir(parents=True, exist_ok=True)
                checkpoint = candidate_checkpoint_dir / f"{candidate}_seed{seed}.joblib"
                saved_bundle = {
                    **bundle,
                    "candidate": candidate,
                    "feature_family": family,
                    "feature_transformer": str(transformer_dir / f"split_{split}_tfidf_svd.joblib") if family == "hybrid" else None,
                    "encoder_name": encoder_name,
                    "c_value": c_value,
                    "threshold": threshold,
                    "seed": seed,
                    "split": split,
                }
                joblib.dump(saved_bundle, checkpoint)
                selected_by_candidate[(split, candidate, seed)] = (saved_bundle, c_value, threshold)
                validation_rows.append(
                    {
                        "split": split,
                        "candidate": candidate,
                        "seed": seed,
                        "c_value": c_value,
                        "threshold": threshold,
                        **{f"validation_{key}": value for key, value in values.items()},
                        "checkpoint": str(checkpoint),
                    }
                )
                print(
                    f"valid split={split} candidate={candidate} seed={seed} C={c_value:g} "
                    f"threshold={threshold:.2f} f1={values['macro_f1']:.3f} "
                    f"recall={values['attack_event_recall']:.3f} fpr={values['benign_event_fpr']:.3f}",
                    flush=True,
                )

    validation = pd.DataFrame(validation_rows)
    validation.to_csv(args.output_dir / "candidate_validation_results.csv", index=False)
    # Architecture selection is performed independently within each outer split.
    # This prevents validation performance from one split from influencing the
    # configuration evaluated on another split's holdout agents.
    validation_summary = validation.groupby(["split", "candidate"], as_index=False).agg(
        validation_macro_f1_mean=("validation_macro_f1", "mean"),
        validation_risk_utility_mean=("validation_risk_utility", "mean"),
        validation_attack_recall_mean=("validation_attack_event_recall", "mean"),
        validation_benign_fpr_mean=("validation_benign_event_fpr", "mean"),
    )
    validation_summary.to_csv(args.output_dir / "candidate_validation_summary.csv", index=False)
    locked_candidates: dict[str, str] = {}
    for split in split_paths:
        split_summary = validation_summary[validation_summary["split"] == split].sort_values(
            ["validation_macro_f1_mean", "validation_risk_utility_mean", "candidate"],
            ascending=[False, False, True],
        )
        locked_candidates[split] = str(split_summary.iloc[0]["candidate"])
    # Retain a scalar field only for backwards-readable metadata. Downstream
    # code must use locked_candidates because the outer protocol is split-specific.
    locked_candidate = locked_candidates["A"] if len(set(locked_candidates.values())) == 1 else "split_specific"
    lock = {
        "selection_scope": "candidate family selected independently within each outer split using only that split's validation data; test labels were not used for selection",
        "locked_candidate": locked_candidate,
        "locked_candidates": locked_candidates,
        "candidate_order": CANDIDATES,
        "c_grid": C_GRID,
        "threshold_grid": [0.30, 0.999, 0.001],
        "risk_constraint": "validation benign-event FPR <= 0.10",
        "encoder": encoder_name,
        "seeds": seeds,
        "encoder_frozen": True,
        "context_mode": args.context_mode,
        "future_events_available": args.context_mode == "full",
        "elapsed_seconds_before_test": time.perf_counter() - start,
    }
    (args.output_dir / "model_lock.json").write_text(json.dumps(lock, indent=2), encoding="utf-8")
    print(f"LOCKED CANDIDATES: {locked_candidates}", flush=True)

    test_rows: list[dict[str, object]] = []
    for split in split_paths:
        locked_candidate_for_split = locked_candidates[split]
        test_embedding, test_labels, test_structured = encoded[split]["test"]
        family = locked_candidate_for_split.split("_")[0]
        test_auxiliary = hybrid_structured[split]["test"] if family == "hybrid" else test_structured
        feature_family = "relation" if family == "hybrid" else family
        x_test = feature_matrix(test_embedding, test_auxiliary, feature_family, args.context_mode)
        y_test = test_labels.reshape(-1)
        for seed in seeds:
            bundle, c_value, threshold = selected_by_candidate[(split, locked_candidate_for_split, seed)]
            probability = predict_probability(bundle, x_test)
            values = metric_values(y_test, probability, threshold)
            probability_path = args.output_dir / f"test_probabilities_split_{split}_seed{seed}.npz"
            np.savez_compressed(probability_path, y_true=y_test, probability=probability)
            test_rows.append(
                {
                    "split": split,
                    "model": locked_candidate_for_split,
                    "seed": seed,
                    "c_value": c_value,
                    "threshold": threshold,
                    **values,
                    "checkpoint": str(checkpoint_dir / split / f"{locked_candidate_for_split}_seed{seed}.joblib"),
                    "probabilities": str(probability_path),
                }
            )
            print(
                f"test split={split} seed={seed} f1={values['macro_f1']:.3f} "
                f"recall={values['attack_event_recall']:.3f} fpr={values['benign_event_fpr']:.3f}",
                flush=True,
            )
    test_results = pd.DataFrame(test_rows)
    test_results.to_csv(args.output_dir / "locked_test_results.csv", index=False)
    test_summary = test_results.groupby(["split", "model"], as_index=False).agg(
        macro_f1_mean=("macro_f1", "mean"),
        macro_f1_std=("macro_f1", "std"),
        attack_event_recall_mean=("attack_event_recall", "mean"),
        attack_event_recall_std=("attack_event_recall", "std"),
        attack_detection_recall_mean=("attack_detection_recall", "mean"),
        benign_event_fpr_mean=("benign_event_fpr", "mean"),
        benign_event_fpr_std=("benign_event_fpr", "std"),
        risk_utility_mean=("risk_utility", "mean"),
        risk_utility_std=("risk_utility", "std"),
        threshold_mean=("threshold", "mean"),
        c_value_mean=("c_value", "mean"),
    )
    test_summary.to_csv(args.output_dir / "locked_test_summary.csv", index=False)
    print(validation_summary.to_string(index=False), flush=True)
    print(test_summary.to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
