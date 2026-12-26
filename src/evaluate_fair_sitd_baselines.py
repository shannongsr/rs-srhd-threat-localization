from __future__ import annotations

import argparse
import json
import random
import re
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch
from sentence_transformers import SentenceTransformer
from sklearn.metrics import f1_score
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from evaluate_single_intervention_decoder import structured_probability
from train_event_fusion import Vocab
from train_expanded_event_baselines import (
    flatten,
    make_deep_model,
    probabilities_for_deep_model,
    structured_features,
)


SEEDS = [1, 7, 21, 42, 84]
THRESHOLDS = np.arange(0.300, 1.000, 0.001)
SPLIT_DIRS = {
    "A": Path("data/event_group_split_v2"),
    "B": Path("data/event_group_split_b_v2"),
    "C": Path("data/event_group_split_c_v2"),
}
CLASSICAL_MODELS = ["tfidf_lr", "sbert_lr", "lightgbm", "random_forest", "svc_rbf"]
DEEP_MODELS = ["mlp", "lstm", "bigru", "cnn1d", "tcn", "gat"]


def seed_all(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def choose_device(name: str) -> torch.device:
    if name != "auto":
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def root_group(sample_id: str) -> str:
    return re.sub(r"_pos[0-3]$", "", str(sample_id))


def decode(probability: np.ndarray, threshold: float, decoder: str) -> np.ndarray:
    effective = (
        structured_probability(probability, "threshold_top1")
        if decoder == "sitd"
        else probability
    )
    risk = effective[:, 1:].sum(axis=1)
    prediction = np.zeros(len(effective), dtype=np.int64)
    attack = risk >= threshold
    prediction[attack] = 1 + effective[attack, 1:].argmax(axis=1)
    return prediction


def metrics(y: np.ndarray, prediction: np.ndarray) -> dict[str, float]:
    attack = y > 0
    benign = ~attack
    yt = y.reshape(-1, 4)
    pt = prediction.reshape(-1, 4)
    exact = (yt == pt).all(axis=1)
    attack_trajectory = (yt > 0).any(axis=1)
    exact_recall = float(((prediction == y) & attack).sum() / attack.sum())
    detection_recall = float(((prediction > 0) & attack).sum() / attack.sum())
    fpr = float(((prediction > 0) & benign).sum() / benign.sum())
    return {
        "macro_f1": float(f1_score(y, prediction, average="macro", zero_division=0)),
        "attack_event_recall": exact_recall,
        "attack_detection_recall": detection_recall,
        "benign_event_fpr": fpr,
        "risk_utility": exact_recall - 2.0 * fpr,
        "exact_trajectory_accuracy": float(exact.mean()),
        "exact_attack_trajectory_recall": float(exact[attack_trajectory].mean()),
    }


def select_threshold(y: np.ndarray, probability: np.ndarray, decoder: str) -> tuple[float, dict[str, float]]:
    from rs_srhd_core import select_threshold as search
    cut, _ = search(y, probability, sitd=decoder == "sitd")
    return cut, metrics(y, decode(probability, cut, decoder))


def make_vocab(tokens: list[str]) -> Vocab:
    vocab = object.__new__(Vocab)
    vocab.itos = list(tokens)
    vocab.stoi = {token: index for index, token in enumerate(vocab.itos)}
    return vocab


def classical_probabilities(
    model: str,
    checkpoint: Path,
    frame: pd.DataFrame,
    sbert_features: np.ndarray,
) -> np.ndarray:
    bundle = joblib.load(checkpoint)
    texts, _, positions, numeric = flatten(frame)
    if model == "tfidf_lr":
        x = bundle["vectorizer"].transform(texts)
    elif model in {"sbert_lr", "svc_rbf"}:
        x = sbert_features
    elif model in {"lightgbm", "random_forest"}:
        sparse = bundle["vectorizer"].transform(texts)
        x = np.concatenate(
            [bundle["svd"].transform(sparse), structured_features(positions, numeric)], axis=1
        )
        if model == "lightgbm":
            x = pd.DataFrame(x, columns=[f"feature_{i}" for i in range(x.shape[1])])
    else:
        raise ValueError(model)
    with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
        probability = bundle["classifier"].predict_proba(x)
    if not np.isfinite(probability).all():
        raise FloatingPointError(f"Non-finite probability for {model}")
    return probability


def deep_probabilities(
    model_name: str,
    checkpoint: Path,
    frame: pd.DataFrame,
    device: torch.device,
) -> np.ndarray:
    payload = torch.load(checkpoint, map_location=device, weights_only=False)
    vocab = make_vocab(payload["vocab"])
    model = make_deep_model(model_name, len(vocab.itos)).to(device)
    model.load_state_dict(payload["model"])
    return probabilities_for_deep_model(model, frame, vocab, device)


class FrozenMiniLMMLP(nn.Module):
    def __init__(self, input_dim: int, hidden: int, dropout: float) -> None:
        super().__init__()
        self.network = nn.Sequential(
            nn.LayerNorm(input_dim),
            nn.Linear(input_dim, hidden),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, 64),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(64, 3),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.network(x)


def predict_mlp(model: nn.Module, x: np.ndarray, device: torch.device) -> np.ndarray:
    model.eval()
    output = []
    with torch.no_grad():
        for start in range(0, len(x), 256):
            logits = model(torch.tensor(x[start : start + 256], dtype=torch.float32, device=device))
            output.append(torch.softmax(logits, dim=1).cpu().numpy())
    return np.concatenate(output)


def fit_frozen_mlp(
    split: str,
    seed: int,
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_valid: np.ndarray,
    y_valid: np.ndarray,
    x_test: np.ndarray,
    device: torch.device,
    output_dir: Path,
) -> tuple[np.ndarray, np.ndarray, dict[str, object]]:
    counts = np.bincount(y_train, minlength=3)
    weights = torch.tensor(
        len(y_train) / (3.0 * np.maximum(counts, 1)), dtype=torch.float32, device=device
    )
    candidates = []
    for hidden in [128, 256]:
        for dropout in [0.10, 0.30]:
            candidate_seed = seed + hidden + int(dropout * 1000)
            seed_all(candidate_seed)
            model = FrozenMiniLMMLP(x_train.shape[1], hidden, dropout).to(device)
            dataset = TensorDataset(
                torch.tensor(x_train, dtype=torch.float32),
                torch.tensor(y_train, dtype=torch.long),
            )
            loader = DataLoader(
                dataset,
                batch_size=64,
                shuffle=True,
                generator=torch.Generator().manual_seed(candidate_seed),
            )
            optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
            loss_fn = nn.CrossEntropyLoss(weight=weights)
            best_score = -np.inf
            best_state = None
            best_epoch = 0
            stale = 0
            epochs_ran = 0
            for epoch in range(1, 101):
                epochs_ran = epoch
                model.train()
                for xb, yb in loader:
                    optimizer.zero_grad(set_to_none=True)
                    logits = model(xb.to(device))
                    loss = loss_fn(logits, yb.to(device))
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    optimizer.step()
                valid_probability = predict_mlp(model, x_valid, device)
                raw_score = f1_score(
                    y_valid, valid_probability.argmax(axis=1), average="macro", zero_division=0
                )
                if raw_score > best_score + 1e-4:
                    best_score = raw_score
                    best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
                    best_epoch = epoch
                    stale = 0
                else:
                    stale += 1
                if epoch >= 50 and stale >= 10:
                    break
            if best_state is None:
                raise RuntimeError("Frozen MiniLM+MLP did not produce a checkpoint")
            model.load_state_dict(best_state)
            valid_probability = predict_mlp(model, x_valid, device)
            test_probability = predict_mlp(model, x_test, device)
            threshold, validation = select_threshold(y_valid, valid_probability, "pointwise")
            candidates.append(
                {
                    "score": (validation["macro_f1"], validation["risk_utility"], -hidden, -dropout),
                    "hidden": hidden,
                    "dropout": dropout,
                    "threshold": threshold,
                    "validation": validation,
                    "valid_probability": valid_probability,
                    "test_probability": test_probability,
                    "state": best_state,
                    "best_epoch": best_epoch,
                    "epochs_ran": epochs_ran,
                }
            )
    best = max(candidates, key=lambda row: row["score"])
    checkpoint = output_dir / "checkpoints" / split / f"frozen_minilm_mlp_seed{seed}.pt"
    checkpoint.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model": best["state"],
            "input_dim": x_train.shape[1],
            "hidden": best["hidden"],
            "dropout": best["dropout"],
            "seed": seed,
            "split": split,
            "best_epoch": best["best_epoch"],
        },
        checkpoint,
    )
    metadata = {
        "hidden": best["hidden"],
        "dropout": best["dropout"],
        "best_epoch": best["best_epoch"],
        "epochs_ran": best["epochs_ran"],
        "checkpoint": str(checkpoint),
    }
    return best["valid_probability"], best["test_probability"], metadata


def bootstrap_against_rs(
    events: pd.DataFrame,
    rs_events: pd.DataFrame,
    output_dir: Path,
    iterations: int,
) -> None:
    rng = np.random.default_rng(20260820)
    rows = []
    for comparator in ["tfidf_lr", "lightgbm", "frozen_minilm_mlp"]:
        comparator_events = events[(events.model == comparator) & (events.decoder == "sitd")]
        # Each sampled group contributes a confusion matrix and trajectory counts.
        # Reuse counts across draws, preserving the within-split sampling order.
        blocks = []
        for split in "ABC":
            rs = rs_events[rs_events.split == split].sort_values("event_index")
            groups, codes = np.unique(rs.group, return_inverse=True)
            groups = pd.unique(rs.group)
            codes = pd.Categorical(rs.group, categories=groups).codes
            y = rs.y_true.to_numpy()
            assert (codes.reshape(-1, 4) == codes[::4,None]).all()
            pred = [rs.prediction.to_numpy()]
            for seed in SEEDS:
                base = comparator_events[(comparator_events.split == split) &
                                         (comparator_events.seed == seed)].sort_values("event_index")
                for col in ("event_index", "group", "y_true"):
                    np.testing.assert_array_equal(base[col].to_numpy(), rs[col].to_numpy())
                pred.append(base.prediction.to_numpy())
            counts = np.zeros((len(groups), len(pred), 11), dtype=int)
            for j, values in enumerate(pred):
                np.add.at(counts[:,j,:], (codes, y*3+values), 1)
                np.add.at(counts[:,j,9], codes[::4], (values==y).reshape(-1,4).all(1))
                np.add.at(counts[:,j,10], codes[::4], 1)
            blocks.append(counts)
        total = np.zeros((iterations, len(SEEDS)+1, 11), dtype=int)
        for iteration in range(iterations):
            for block in blocks:
                total[iteration] += block[rng.choice(len(block),len(block),replace=True)].sum(0)
        cm = total[:,:,:9].reshape(iterations,-1,3,3)
        tp = cm.diagonal(axis1=2,axis2=3)
        true = cm.sum(axis=3)
        attack = true[:,:,1:].sum(2)
        exact = tp[:,:,1:].sum(2) / attack
        fpr = cm[:,:,0,1:].sum(2) / true[:,:,0]
        vals = {
            "macro_f1": (2*tp/np.maximum(1,true+cm.sum(axis=2))).mean(2),
            "attack_event_recall": exact,
            "attack_detection_recall": cm[:,:,1:,1:].sum((2,3))/attack,
            "benign_event_fpr": fpr,
            "risk_utility": exact - 2*fpr,
            "exact_trajectory_accuracy": total[:,:,9]/total[:,:,10],
        }
        boot = pd.DataFrame(dict(iteration=np.arange(iterations),comparator=comparator,
            **{k+"_delta": v[:,0]-v[:,1:].mean(1) for k,v in vals.items()}))
        boot.to_csv(output_dir / f"bootstrap_rs_vs_{comparator}.csv", index=False)
        for metric in [column for column in boot if column.endswith("_delta")]:
            value = boot[metric].to_numpy()
            rows.append(
                {
                    "comparator": comparator,
                    "metric": metric,
                    "mean": float(value.mean()),
                    "ci_low": float(np.quantile(value, 0.025)),
                    "ci_high": float(np.quantile(value, 0.975)),
                    "probability_positive": float((value > 0).mean()),
                }
            )
    pd.DataFrame(rows).to_csv(output_dir / "external_baseline_bootstrap_summary.csv", index=False)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--classical-dir", type=Path, default=Path("results/tuned_strong_baselines_v1")
    )
    parser.add_argument(
        "--deep-dir", type=Path, default=Path("results/expanded_event_baselines_v5_strict")
    )
    parser.add_argument(
        "--selector-dir", type=Path, default=Path("results/asoc_risk_shift_encoder_selector_v1")
    )
    parser.add_argument(
        "--output-dir", type=Path, default=Path("results/asoc_selector_fairness_revision_v1")
    )
    parser.add_argument("--device", default="auto")
    parser.add_argument("--reuse-neural", type=Path, help="Existing risk-first neural results with identical splits and seeds")
    parser.add_argument("--bootstrap", type=int, default=5000)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    device = choose_device(args.device)
    encoder = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2", device=str(device))
    result_rows: list[dict[str, object]] = []
    event_rows: list[pd.DataFrame] = []

    for split, directory in SPLIT_DIRS.items():
        frames = {part: pd.read_csv(directory / f"{part}.csv") for part in ["train", "valid", "test"]}
        flattened = {part: flatten(frame) for part, frame in frames.items()}
        embeddings = {}
        for part in ["train", "valid", "test"]:
            texts, _, positions, numeric = flattened[part]
            semantic = encoder.encode(
                texts, batch_size=64, show_progress_bar=False, normalize_embeddings=True
            )
            embeddings[part] = np.ascontiguousarray(
                np.concatenate([semantic, structured_features(positions, numeric)], axis=1),
                dtype=np.float32,
            )
        y = {part: flattened[part][1] for part in frames}
        groups = np.repeat(frames["test"].sample_id.map(root_group).to_numpy(), 4)

        for seed in SEEDS:
            probability_sets: dict[str, tuple[np.ndarray, np.ndarray, dict[str, object]]] = {}
            for model in CLASSICAL_MODELS:
                checkpoint = args.classical_dir / "checkpoints" / split / f"{model}_seed{seed}.joblib"
                probability_sets[model] = (
                    classical_probabilities(model, checkpoint, frames["valid"], embeddings["valid"]),
                    classical_probabilities(model, checkpoint, frames["test"], embeddings["test"]),
                    {"checkpoint": str(checkpoint)},
                )
            if args.reuse_neural is None:
                for model in DEEP_MODELS:
                    checkpoint = args.deep_dir / "checkpoints" / split / f"{model}_seed{seed}_best.pt"
                    probability_sets[model] = (
                        deep_probabilities(model, checkpoint, frames["valid"], device),
                        deep_probabilities(model, checkpoint, frames["test"], device),
                        {"checkpoint": str(checkpoint)},
                    )

                valid_probability, test_probability, metadata = fit_frozen_mlp(
                    split,
                    seed,
                    embeddings["train"],
                    y["train"],
                    embeddings["valid"],
                    y["valid"],
                    embeddings["test"],
                    device,
                    args.output_dir,
                )
                probability_sets["frozen_minilm_mlp"] = (
                    valid_probability,
                    test_probability,
                    metadata,
                )

            for model, (valid_probability, test_probability, metadata) in probability_sets.items():
                for decoder in ["pointwise", "sitd"]:
                    threshold, validation_metric = select_threshold(
                        y["valid"], valid_probability, decoder
                    )
                    prediction = decode(test_probability, threshold, decoder)
                    test_metric = metrics(y["test"], prediction)
                    result_rows.append(
                        {
                            "split": split,
                            "model": model,
                            "seed": seed,
                            "decoder": decoder,
                            "threshold": threshold,
                            "validation_macro_f1": validation_metric["macro_f1"],
                            "validation_benign_event_fpr": validation_metric["benign_event_fpr"],
                            **test_metric,
                            **metadata,
                        }
                    )
                    event_rows.append(
                        pd.DataFrame(
                            {
                                "split": split,
                                "model": model,
                                "seed": seed,
                                "decoder": decoder,
                                "event_index": np.arange(len(y["test"])),
                                "y_true": y["test"],
                                "prediction": prediction,
                                "group": groups,
                            }
                        )
                    )
            pd.DataFrame(result_rows).to_csv(args.output_dir / "fair_baseline_results.partial.csv", index=False)
            print(f"completed split={split} seed={seed}", flush=True)

    if args.reuse_neural:
        old = pd.read_csv(args.reuse_neural / "fair_baseline_results.csv")
        rows = old[~old.model.isin(CLASSICAL_MODELS)]
        assert len(rows) == 210
        result_rows.extend(rows.to_dict("records"))
        old_events = pd.read_csv(args.reuse_neural / "fair_baseline_event_predictions.csv")
        event_rows.append(old_events[~old_events.model.isin(CLASSICAL_MODELS)])
    results = pd.DataFrame(result_rows)
    events = pd.concat(event_rows, ignore_index=True)
    results.to_csv(args.output_dir / "fair_baseline_results.csv", index=False)
    events.to_csv(args.output_dir / "fair_baseline_event_predictions.csv", index=False)
    metrics_to_aggregate = [
        "macro_f1",
        "attack_event_recall",
        "attack_detection_recall",
        "benign_event_fpr",
        "risk_utility",
        "exact_trajectory_accuracy",
        "exact_attack_trajectory_recall",
    ]
    aggregations = {f"{name}_mean": (name, "mean") for name in metrics_to_aggregate}
    aggregations.update({f"{name}_std": (name, "std") for name in metrics_to_aggregate})
    summary = results.groupby(["split", "model", "decoder"], as_index=False).agg(**aggregations)
    summary.to_csv(args.output_dir / "fair_baseline_summary.csv", index=False)
    bootstrap_against_rs(
        events,
        pd.read_csv(args.selector_dir / "selected_event_predictions.csv"),
        args.output_dir,
        args.bootstrap,
    )
    protocol = {
        "models": CLASSICAL_MODELS + DEEP_MODELS + ["frozen_minilm_mlp"],
        "decoders": ["pointwise", "sitd"],
        "threshold_selection": "validation Macro-F1 subject to benign-event FPR <= 0.10, separately for each decoder",
        "decision_rule": "risk-first: threshold p(stealthy)+p(destructive), then classify the attack subtype by the larger attack posterior",
        "attack_event_recall": "exact event-level recall requiring the predicted attack subtype to match the reference subtype",
        "attack_detection_recall": "binary event-level recall that counts either attack subtype as detected",
        "seeds": SEEDS,
        "frozen_minilm_mlp_search": {"hidden": [128, 256], "dropout": [0.10, 0.30]},
        "frozen_minilm_mlp_training": {
            "max_epochs": 100,
            "minimum_epochs": 50,
            "early_stopping_patience": 10,
            "learning_rate": 0.001,
            "weight_decay": 0.0001,
        },
        "bootstrap": {
            "iterations": args.bootstrap,
            "group": "original attack instruction with four position variants; clean trajectories are singletons",
            "stochastic_comparator": "metric averaged over five fixed seeds inside each replicate",
        },
    }
    (args.output_dir / "fair_baseline_protocol.json").write_text(
        json.dumps(protocol, indent=2), encoding="utf-8"
    )
    partial = args.output_dir / "fair_baseline_results.partial.csv"
    if partial.exists():
        partial.unlink()
    print(summary.to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
