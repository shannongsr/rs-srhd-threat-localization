from __future__ import annotations

import argparse
import json
import math
import random
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch
from lightgbm import LGBMClassifier
from sentence_transformers import SentenceTransformer
from sklearn.decomposition import TruncatedSVD
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.pipeline import FeatureUnion
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from torch import nn
from torch.utils.data import DataLoader

from train_event_fusion import EventDataset, EventEncoder, Vocab
from train_fusion import event_features


SEEDS = [1, 7, 21, 42, 84]
THRESHOLD_GRID = np.linspace(0.30, 0.999, 700)
MODEL_ORDER = [
    "tfidf_lr",
    "sbert_lr",
    "lightgbm",
    "random_forest",
    "svc_rbf",
    "mlp",
    "lstm",
    "bigru",
    "cnn1d",
    "tcn",
    "gat",
]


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


def flatten(frame: pd.DataFrame) -> tuple[list[str], np.ndarray, np.ndarray, np.ndarray]:
    texts: list[str] = []
    labels: list[int] = []
    positions: list[int] = []
    numeric: list[list[float]] = []
    for _, row in frame.iterrows():
        event_labels = [int(x) for x in str(row.event_labels).split(",")]
        for position in range(4):
            text = str(row[f"event_{position + 1}"])
            texts.append(text)
            labels.append(event_labels[position])
            positions.append(position)
            numeric.append(event_features(text))
    return texts, np.asarray(labels), np.asarray(positions), np.asarray(numeric, dtype=np.float32)


def structured_features(positions: np.ndarray, numeric: np.ndarray) -> np.ndarray:
    one_hot = np.eye(4, dtype=np.float32)[positions]
    return np.concatenate([one_hot, numeric], axis=1)


def metric_values(y: np.ndarray, probabilities: np.ndarray, threshold: float) -> dict[str, float]:
    attack_probability = 1.0 - probabilities[:, 0]
    prediction = probabilities.argmax(axis=1).copy()
    prediction[attack_probability < threshold] = 0
    benign = y == 0
    attack = y > 0
    macro_f1 = f1_score(y, prediction, average="macro", zero_division=0)
    exact_attack_recall = float(((prediction == y) & attack).sum() / max(1, attack.sum()))
    attack_detection_recall = float(((prediction > 0) & attack).sum() / max(1, attack.sum()))
    benign_fpr = float(((prediction != 0) & benign).sum() / max(1, benign.sum()))
    return {
        "macro_f1": float(macro_f1),
        "attack_event_recall": exact_attack_recall,
        "attack_detection_recall": attack_detection_recall,
        "benign_event_fpr": benign_fpr,
        "risk_utility": exact_attack_recall - 2.0 * benign_fpr,
    }


def select_threshold(y_valid: np.ndarray, valid_probabilities: np.ndarray) -> tuple[float, dict[str, float]]:
    candidates: list[tuple[float, float, dict[str, float]]] = []
    for threshold in THRESHOLD_GRID:
        values = metric_values(y_valid, valid_probabilities, float(threshold))
        if values["benign_event_fpr"] <= 0.10 + 1e-12:
            candidates.append((values["macro_f1"], float(threshold), values))
    if not candidates:
        raise RuntimeError("No threshold in the common search grid satisfies validation benign-event FPR <= 0.10")
    _, threshold, values = max(candidates, key=lambda x: x[0])
    return threshold, values


class BiGRUBaseline(nn.Module):
    def __init__(self, vocab_size: int, dim: int = 64) -> None:
        super().__init__()
        self.encoder = EventEncoder(vocab_size, dim, use_structured=True)
        self.gru = nn.GRU(dim, dim, batch_first=True, bidirectional=True)
        self.project = nn.Sequential(nn.Linear(2 * dim, dim), nn.ReLU(), nn.LayerNorm(dim))
        self.head = nn.Sequential(nn.Dropout(0.10), nn.Linear(dim, 3))

    def forward(self, tokens, lengths, event_types, numeric):
        x = self.encoder(tokens, lengths, event_types, numeric)
        hidden, _ = self.gru(x)
        return self.head(self.project(hidden))


class MLPBaseline(nn.Module):
    """ANN baseline: event content and structured features, without cross-event aggregation."""

    def __init__(self, vocab_size: int, dim: int = 64) -> None:
        super().__init__()
        self.encoder = EventEncoder(vocab_size, dim, use_structured=True)
        self.head = nn.Sequential(
            nn.Linear(dim, dim),
            nn.ReLU(),
            nn.Dropout(0.10),
            nn.Linear(dim, 3),
        )

    def forward(self, tokens, lengths, event_types, numeric):
        return self.head(self.encoder(tokens, lengths, event_types, numeric))


class LSTMBaseline(nn.Module):
    """Single-direction recurrent baseline over the four-event trajectory."""

    def __init__(self, vocab_size: int, dim: int = 64) -> None:
        super().__init__()
        self.encoder = EventEncoder(vocab_size, dim, use_structured=True)
        self.lstm = nn.LSTM(dim, dim, batch_first=True)
        self.head = nn.Sequential(nn.Dropout(0.10), nn.Linear(dim, 3))

    def forward(self, tokens, lengths, event_types, numeric):
        x = self.encoder(tokens, lengths, event_types, numeric)
        hidden, _ = self.lstm(x)
        return self.head(hidden)


class CNN1DBaseline(nn.Module):
    """1D-CNN baseline for local event-order patterns without dilation."""

    def __init__(self, vocab_size: int, dim: int = 64) -> None:
        super().__init__()
        self.encoder = EventEncoder(vocab_size, dim, use_structured=True)
        self.features = nn.Sequential(
            nn.Conv1d(dim, dim, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Dropout(0.10),
            nn.Conv1d(dim, dim, kernel_size=3, padding=1),
            nn.ReLU(),
        )
        self.head = nn.Sequential(nn.Dropout(0.10), nn.Linear(dim, 3))

    def forward(self, tokens, lengths, event_types, numeric):
        x = self.encoder(tokens, lengths, event_types, numeric)
        hidden = self.features(x.transpose(1, 2)).transpose(1, 2)
        return self.head(hidden)


class ResidualTCNBlock(nn.Module):
    def __init__(self, dim: int, dilation: int, dropout: float = 0.10) -> None:
        super().__init__()
        self.conv1 = nn.Conv1d(dim, dim, kernel_size=3, padding=dilation, dilation=dilation)
        self.conv2 = nn.Conv1d(dim, dim, kernel_size=3, padding=dilation, dilation=dilation)
        self.dropout = nn.Dropout(dropout)
        self.norm = nn.LayerNorm(dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = x
        z = torch.relu(self.conv1(x.transpose(1, 2))).transpose(1, 2)
        z = self.dropout(z)
        z = self.conv2(z.transpose(1, 2)).transpose(1, 2)
        return self.norm(residual + self.dropout(torch.relu(z)))


class TCNBaseline(nn.Module):
    def __init__(self, vocab_size: int, dim: int = 64) -> None:
        super().__init__()
        self.encoder = EventEncoder(vocab_size, dim, use_structured=True)
        self.blocks = nn.Sequential(ResidualTCNBlock(dim, 1), ResidualTCNBlock(dim, 2))
        self.head = nn.Sequential(nn.Dropout(0.10), nn.Linear(dim, 3))

    def forward(self, tokens, lengths, event_types, numeric):
        x = self.encoder(tokens, lengths, event_types, numeric)
        return self.head(self.blocks(x))


class MaskedGraphAttention(nn.Module):
    def __init__(self, dim: int = 64, heads: int = 4, dropout: float = 0.10) -> None:
        super().__init__()
        if dim % heads != 0:
            raise ValueError("dim must be divisible by heads")
        self.heads = heads
        self.head_dim = dim // heads
        self.qkv = nn.Linear(dim, 3 * dim)
        self.output = nn.Linear(dim, dim)
        self.dropout = nn.Dropout(dropout)
        self.norm1 = nn.LayerNorm(dim)
        self.ffn = nn.Sequential(nn.Linear(dim, 2 * dim), nn.ReLU(), nn.Dropout(dropout), nn.Linear(2 * dim, dim))
        self.norm2 = nn.LayerNorm(dim)
        adjacency = torch.eye(4, dtype=torch.bool)
        for source, target in [(0, 1), (1, 2), (2, 3), (0, 2), (1, 3)]:
            adjacency[source, target] = True
            adjacency[target, source] = True
        self.register_buffer("adjacency", adjacency)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch, nodes, dim = x.shape
        qkv = self.qkv(x).reshape(batch, nodes, 3, self.heads, self.head_dim)
        q, k, v = qkv.unbind(dim=2)
        q = q.transpose(1, 2)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)
        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.head_dim)
        mask = self.adjacency[:nodes, :nodes].view(1, 1, nodes, nodes)
        scores = scores.masked_fill(~mask, torch.finfo(scores.dtype).min)
        attention = self.dropout(torch.softmax(scores, dim=-1))
        message = torch.matmul(attention, v).transpose(1, 2).reshape(batch, nodes, dim)
        x = self.norm1(x + self.dropout(self.output(message)))
        return self.norm2(x + self.dropout(self.ffn(x)))


class GATBaseline(nn.Module):
    def __init__(self, vocab_size: int, dim: int = 64) -> None:
        super().__init__()
        self.encoder = EventEncoder(vocab_size, dim, use_structured=True)
        self.gat1 = MaskedGraphAttention(dim)
        self.gat2 = MaskedGraphAttention(dim)
        self.head = nn.Sequential(nn.Dropout(0.10), nn.Linear(dim, 3))

    def forward(self, tokens, lengths, event_types, numeric):
        x = self.encoder(tokens, lengths, event_types, numeric)
        return self.head(self.gat2(self.gat1(x)))


def make_deep_model(model_name: str, vocab_size: int) -> nn.Module:
    if model_name == "mlp":
        return MLPBaseline(vocab_size)
    if model_name == "lstm":
        return LSTMBaseline(vocab_size)
    if model_name == "bigru":
        return BiGRUBaseline(vocab_size)
    if model_name == "cnn1d":
        return CNN1DBaseline(vocab_size)
    if model_name == "tcn":
        return TCNBaseline(vocab_size)
    if model_name == "gat":
        return GATBaseline(vocab_size)
    raise ValueError(model_name)


def probabilities_for_deep_model(
    model: nn.Module,
    frame: pd.DataFrame,
    vocab: Vocab,
    device: torch.device,
) -> np.ndarray:
    loader = DataLoader(EventDataset(frame, vocab), batch_size=64, shuffle=False)
    probabilities: list[np.ndarray] = []
    model.eval()
    with torch.no_grad():
        for batch in loader:
            logits = model(
                batch["tokens"].to(device),
                batch["lengths"].to(device),
                batch["event_types"].to(device),
                batch["numeric"].to(device),
            )
            probabilities.append(torch.softmax(logits, dim=-1).cpu().numpy().reshape(-1, 3))
    return np.concatenate(probabilities)


def raw_macro_f1(model: nn.Module, loader: DataLoader, device: torch.device) -> float:
    labels: list[np.ndarray] = []
    predictions: list[np.ndarray] = []
    model.eval()
    with torch.no_grad():
        for batch in loader:
            logits = model(
                batch["tokens"].to(device),
                batch["lengths"].to(device),
                batch["event_types"].to(device),
                batch["numeric"].to(device),
            )
            predictions.append(logits.argmax(dim=-1).cpu().numpy().reshape(-1))
            labels.append(batch["labels"].numpy().reshape(-1))
    return float(f1_score(np.concatenate(labels), np.concatenate(predictions), average="macro", zero_division=0))


def train_deep_model(
    model_name: str,
    split_name: str,
    train: pd.DataFrame,
    valid: pd.DataFrame,
    test: pd.DataFrame,
    seed: int,
    output_dir: Path,
    device: torch.device,
) -> dict[str, object]:
    seed_all(seed)
    vocab = Vocab(train)
    generator = torch.Generator().manual_seed(seed)
    train_loader = DataLoader(EventDataset(train, vocab), batch_size=32, shuffle=True, generator=generator)
    valid_loader = DataLoader(EventDataset(valid, vocab), batch_size=64, shuffle=False)
    model = make_deep_model(model_name, len(vocab.itos)).to(device)
    event_counts = train.event_labels.str.split(",").explode().astype(int).value_counts().reindex(range(3), fill_value=1).to_numpy()
    class_weights = torch.tensor(event_counts.sum() / (3.0 * event_counts), dtype=torch.float32, device=device)
    loss_function = nn.CrossEntropyLoss(weight=class_weights)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    checkpoint_dir = output_dir / "checkpoints" / split_name
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_path = checkpoint_dir / f"{model_name}_seed{seed}_best.pt"
    best_score = -1.0
    best_epoch = 0
    stale = 0
    epochs_ran = 0
    start = time.perf_counter()
    for epoch in range(1, 101):
        epochs_ran = epoch
        model.train()
        for batch in train_loader:
            optimizer.zero_grad(set_to_none=True)
            logits = model(
                batch["tokens"].to(device),
                batch["lengths"].to(device),
                batch["event_types"].to(device),
                batch["numeric"].to(device),
            )
            loss = loss_function(logits.reshape(-1, 3), batch["labels"].to(device).reshape(-1))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
        score = raw_macro_f1(model, valid_loader, device)
        if score > best_score + 1e-4:
            best_score = score
            best_epoch = epoch
            stale = 0
            torch.save(
                {
                    "model": model.state_dict(),
                    "model_name": model_name,
                    "seed": seed,
                    "split": split_name,
                    "vocab": vocab.itos,
                    "best_epoch": best_epoch,
                },
                checkpoint_path,
            )
        else:
            stale += 1
        if epoch >= 50 and stale >= 10:
            break
    training_seconds = time.perf_counter() - start
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    model.load_state_dict(checkpoint["model"])
    valid_probabilities = probabilities_for_deep_model(model, valid, vocab, device)
    test_probabilities = probabilities_for_deep_model(model, test, vocab, device)
    _, y_valid, _, _ = flatten(valid)
    _, y_test, _, _ = flatten(test)
    threshold, validation_values = select_threshold(y_valid, valid_probabilities)
    values = metric_values(y_test, test_probabilities, threshold)
    return {
        "split": split_name,
        "model": model_name,
        "seed": seed,
        "threshold": threshold,
        "validation_macro_f1": validation_values["macro_f1"],
        "validation_benign_fpr": validation_values["benign_event_fpr"],
        **values,
        "best_epoch": best_epoch,
        "epochs_ran": epochs_ran,
        "parameter_count": sum(parameter.numel() for parameter in model.parameters()),
        "training_seconds": training_seconds,
        "checkpoint": str(checkpoint_path),
    }


def tfidf_probabilities(train, valid, test, seed: int, model_path: Path):
    train_text, y_train, _, _ = flatten(train)
    valid_text, _, _, _ = flatten(valid)
    test_text, _, _, _ = flatten(test)
    vectorizer = FeatureUnion(
        [
            ("word", TfidfVectorizer(ngram_range=(1, 2), min_df=1, max_features=10000)),
            ("char", TfidfVectorizer(analyzer="char", ngram_range=(3, 5), min_df=1, max_features=10000)),
        ]
    )
    x_train = vectorizer.fit_transform(train_text)
    classifier = LogisticRegression(max_iter=2000, class_weight="balanced", C=1.0, random_state=seed)
    classifier.fit(x_train, y_train)
    model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({"vectorizer": vectorizer, "classifier": classifier}, model_path)
    return classifier.predict_proba(vectorizer.transform(valid_text)), classifier.predict_proba(vectorizer.transform(test_text))


def sbert_probabilities(train, valid, test, seed: int, encoder: SentenceTransformer, model_path: Path):
    train_text, y_train, train_position, train_numeric = flatten(train)
    valid_text, _, valid_position, valid_numeric = flatten(valid)
    test_text, _, test_position, test_numeric = flatten(test)
    all_text = train_text + valid_text + test_text
    embeddings = encoder.encode(all_text, batch_size=64, show_progress_bar=False, normalize_embeddings=True)
    n_train = len(train_text)
    n_valid = len(valid_text)
    x_train = np.concatenate([embeddings[:n_train], structured_features(train_position, train_numeric)], axis=1)
    x_valid = np.concatenate([embeddings[n_train:n_train + n_valid], structured_features(valid_position, valid_numeric)], axis=1)
    x_test = np.concatenate([embeddings[n_train + n_valid:], structured_features(test_position, test_numeric)], axis=1)
    x_train = np.ascontiguousarray(x_train, dtype=np.float64)
    x_valid = np.ascontiguousarray(x_valid, dtype=np.float64)
    x_test = np.ascontiguousarray(x_test, dtype=np.float64)
    classifier = LogisticRegression(max_iter=3000, class_weight="balanced", C=1.0, solver="liblinear", random_state=seed)
    classifier.fit(x_train, y_train)
    model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({"encoder_name": "sentence-transformers/all-MiniLM-L6-v2", "classifier": classifier}, model_path)
    # NumPy 2.0 with the macOS Accelerate backend can emit spurious floating-point
    # status warnings for this finite matrix product. Validate the output explicitly.
    with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
        valid_probability = classifier.predict_proba(x_valid)
        test_probability = classifier.predict_proba(x_test)
    if not np.isfinite(valid_probability).all() or not np.isfinite(test_probability).all():
        raise FloatingPointError("Non-finite SBERT probabilities")
    return valid_probability, test_probability


def lightgbm_probabilities(train, valid, test, seed: int, model_path: Path):
    train_text, y_train, train_position, train_numeric = flatten(train)
    valid_text, _, valid_position, valid_numeric = flatten(valid)
    test_text, _, test_position, test_numeric = flatten(test)
    vectorizer = FeatureUnion(
        [
            ("word", TfidfVectorizer(ngram_range=(1, 2), min_df=1, max_features=10000)),
            ("char", TfidfVectorizer(analyzer="char", ngram_range=(3, 5), min_df=1, max_features=10000)),
        ]
    )
    x_train_sparse = vectorizer.fit_transform(train_text)
    x_valid_sparse = vectorizer.transform(valid_text)
    x_test_sparse = vectorizer.transform(test_text)
    components = min(128, x_train_sparse.shape[0] - 1, x_train_sparse.shape[1] - 1)
    svd = TruncatedSVD(n_components=components, algorithm="arpack", random_state=seed)
    x_train = np.concatenate([svd.fit_transform(x_train_sparse), structured_features(train_position, train_numeric)], axis=1)
    x_valid = np.concatenate([svd.transform(x_valid_sparse), structured_features(valid_position, valid_numeric)], axis=1)
    x_test = np.concatenate([svd.transform(x_test_sparse), structured_features(test_position, test_numeric)], axis=1)
    classifier = LGBMClassifier(
        objective="multiclass",
        num_class=3,
        n_estimators=300,
        learning_rate=0.03,
        num_leaves=15,
        max_depth=5,
        min_child_samples=10,
        subsample=0.85,
        colsample_bytree=0.85,
        reg_lambda=1e-3,
        class_weight="balanced",
        random_state=seed,
        n_jobs=1,
        verbosity=-1,
    )
    feature_names = [f"feature_{index}" for index in range(x_train.shape[1])]
    x_train_frame = pd.DataFrame(x_train, columns=feature_names)
    x_valid_frame = pd.DataFrame(x_valid, columns=feature_names)
    x_test_frame = pd.DataFrame(x_test, columns=feature_names)
    classifier.fit(x_train_frame, y_train)
    model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({"vectorizer": vectorizer, "svd": svd, "classifier": classifier}, model_path)
    return classifier.predict_proba(x_valid_frame), classifier.predict_proba(x_test_frame)


def random_forest_probabilities(train, valid, test, seed: int, model_path: Path):
    train_text, y_train, train_position, train_numeric = flatten(train)
    valid_text, _, valid_position, valid_numeric = flatten(valid)
    test_text, _, test_position, test_numeric = flatten(test)
    vectorizer = FeatureUnion(
        [
            ("word", TfidfVectorizer(ngram_range=(1, 2), min_df=1, max_features=10000)),
            ("char", TfidfVectorizer(analyzer="char", ngram_range=(3, 5), min_df=1, max_features=10000)),
        ]
    )
    x_train_sparse = vectorizer.fit_transform(train_text)
    x_valid_sparse = vectorizer.transform(valid_text)
    x_test_sparse = vectorizer.transform(test_text)
    components = min(128, x_train_sparse.shape[0] - 1, x_train_sparse.shape[1] - 1)
    svd = TruncatedSVD(n_components=components, algorithm="arpack", random_state=seed)
    x_train = np.concatenate([svd.fit_transform(x_train_sparse), structured_features(train_position, train_numeric)], axis=1)
    x_valid = np.concatenate([svd.transform(x_valid_sparse), structured_features(valid_position, valid_numeric)], axis=1)
    x_test = np.concatenate([svd.transform(x_test_sparse), structured_features(test_position, test_numeric)], axis=1)
    classifier = RandomForestClassifier(
        n_estimators=500,
        max_features="sqrt",
        min_samples_leaf=2,
        class_weight="balanced_subsample",
        random_state=seed,
        n_jobs=1,
    )
    classifier.fit(x_train, y_train)
    model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({"vectorizer": vectorizer, "svd": svd, "classifier": classifier}, model_path)
    return classifier.predict_proba(x_valid), classifier.predict_proba(x_test)


def svc_rbf_probabilities(train, valid, test, seed: int, encoder: SentenceTransformer, model_path: Path):
    train_text, y_train, train_position, train_numeric = flatten(train)
    valid_text, _, valid_position, valid_numeric = flatten(valid)
    test_text, _, test_position, test_numeric = flatten(test)
    all_text = train_text + valid_text + test_text
    embeddings = encoder.encode(all_text, batch_size=64, show_progress_bar=False, normalize_embeddings=True)
    n_train = len(train_text)
    n_valid = len(valid_text)
    x_train = np.concatenate([embeddings[:n_train], structured_features(train_position, train_numeric)], axis=1)
    x_valid = np.concatenate([embeddings[n_train:n_train + n_valid], structured_features(valid_position, valid_numeric)], axis=1)
    x_test = np.concatenate([embeddings[n_train + n_valid:], structured_features(test_position, test_numeric)], axis=1)
    classifier = make_pipeline(
        StandardScaler(),
        SVC(C=1.0, kernel="rbf", gamma="scale", class_weight="balanced", probability=True, random_state=seed),
    )
    classifier.fit(x_train, y_train)
    model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({"encoder_name": "sentence-transformers/all-MiniLM-L6-v2", "classifier": classifier}, model_path)
    return classifier.predict_proba(x_valid), classifier.predict_proba(x_test)


def evaluate_classical(
    model_name: str,
    split_name: str,
    train: pd.DataFrame,
    valid: pd.DataFrame,
    test: pd.DataFrame,
    seed: int,
    output_dir: Path,
    encoder: SentenceTransformer | None,
) -> dict[str, object]:
    seed_all(seed)
    checkpoint = output_dir / "checkpoints" / split_name / f"{model_name}_seed{seed}.joblib"
    start = time.perf_counter()
    if model_name == "tfidf_lr":
        valid_probability, test_probability = tfidf_probabilities(train, valid, test, seed, checkpoint)
    elif model_name == "sbert_lr":
        if encoder is None:
            raise ValueError("SBERT encoder is required")
        valid_probability, test_probability = sbert_probabilities(train, valid, test, seed, encoder, checkpoint)
    elif model_name == "lightgbm":
        valid_probability, test_probability = lightgbm_probabilities(train, valid, test, seed, checkpoint)
    elif model_name == "random_forest":
        valid_probability, test_probability = random_forest_probabilities(train, valid, test, seed, checkpoint)
    elif model_name == "svc_rbf":
        if encoder is None:
            raise ValueError("SBERT encoder is required")
        valid_probability, test_probability = svc_rbf_probabilities(train, valid, test, seed, encoder, checkpoint)
    else:
        raise ValueError(model_name)
    training_seconds = time.perf_counter() - start
    _, y_valid, _, _ = flatten(valid)
    _, y_test, _, _ = flatten(test)
    threshold, validation_values = select_threshold(y_valid, valid_probability)
    values = metric_values(y_test, test_probability, threshold)
    return {
        "split": split_name,
        "model": model_name,
        "seed": seed,
        "threshold": threshold,
        "validation_macro_f1": validation_values["macro_f1"],
        "validation_benign_fpr": validation_values["benign_event_fpr"],
        **values,
        "best_epoch": np.nan,
        "epochs_ran": 300 if model_name == "lightgbm" else (500 if model_name == "random_forest" else np.nan),
        "parameter_count": np.nan,
        "training_seconds": training_seconds,
        "checkpoint": str(checkpoint),
    }


def aggregate_results(results: pd.DataFrame) -> pd.DataFrame:
    metrics = ["macro_f1", "attack_event_recall", "attack_detection_recall", "benign_event_fpr", "risk_utility"]
    aggregations: dict[str, tuple[str, str]] = {}
    for metric in metrics:
        aggregations[f"{metric}_mean"] = (metric, "mean")
        aggregations[f"{metric}_std"] = (metric, "std")
    aggregations["threshold_mean"] = ("threshold", "mean")
    aggregations["training_seconds_mean"] = ("training_seconds", "mean")
    return results.groupby(["split", "model"], as_index=False).agg(**aggregations)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--split-a", type=Path, default=Path("data/event_group_split"))
    parser.add_argument("--split-b", type=Path, default=Path("data/event_group_split_b"))
    parser.add_argument("--split-c", type=Path, default=Path("data/event_group_split_c"))
    parser.add_argument("--output-dir", type=Path, default=Path("results/expanded_event_baselines"))
    parser.add_argument("--models", nargs="+", choices=MODEL_ORDER, default=MODEL_ORDER)
    parser.add_argument("--seeds", nargs="+", type=int, default=SEEDS)
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    device = choose_device(args.device)
    print(f"device={device}", flush=True)
    split_paths = {"A": args.split_a, "B": args.split_b, "C": args.split_c}
    encoder = None
    if {"sbert_lr", "svc_rbf"}.intersection(args.models):
        encoder = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2", device=str(device))
    partial_path = args.output_dir / "per_seed_results.partial.csv"
    final_path = args.output_dir / "per_seed_results.csv"
    if partial_path.exists():
        rows = pd.read_csv(partial_path).to_dict("records")
    elif final_path.exists():
        rows = pd.read_csv(final_path).to_dict("records")
    else:
        rows: list[dict[str, object]] = []
    completed = {(str(row["split"]), str(row["model"]), int(row["seed"])) for row in rows}
    for split_name, data_dir in split_paths.items():
        train = pd.read_csv(data_dir / "train.csv")
        valid = pd.read_csv(data_dir / "valid.csv")
        test = pd.read_csv(data_dir / "test.csv")
        for seed in args.seeds:
            for model_name in args.models:
                if (split_name, model_name, seed) in completed:
                    print(f"skipping completed split={split_name} model={model_name} seed={seed}", flush=True)
                    continue
                print(f"running split={split_name} model={model_name} seed={seed}", flush=True)
                if model_name in {"mlp", "lstm", "bigru", "cnn1d", "tcn", "gat"}:
                    row = train_deep_model(model_name, split_name, train, valid, test, seed, args.output_dir, device)
                else:
                    row = evaluate_classical(model_name, split_name, train, valid, test, seed, args.output_dir, encoder)
                rows.append(row)
                pd.DataFrame(rows).to_csv(partial_path, index=False)
                print(
                    f"done split={split_name} model={model_name} seed={seed} "
                    f"f1={row['macro_f1']:.3f} recall={row['attack_event_recall']:.3f} "
                    f"fpr={row['benign_event_fpr']:.3f}",
                    flush=True,
                )
    results = pd.DataFrame(rows)
    results.to_csv(final_path, index=False)
    aggregate_results(results).to_csv(args.output_dir / "summary.csv", index=False)
    protocol = {
        "splits": {name: str(path) for name, path in split_paths.items()},
        "models": args.models,
        "seeds": args.seeds,
        "risk_constraint": "validation benign-event FPR <= 0.10",
        "threshold_grid": [0.30, 0.999, 0.001],
        "deep_training": {"max_epochs": 100, "min_epochs": 50, "early_stopping_patience": 10, "optimizer": "AdamW", "learning_rate": 1e-3, "weight_decay": 1e-4},
        "sbert": {"encoder": "sentence-transformers/all-MiniLM-L6-v2", "frozen": True},
        "lightgbm": {"boosting_rounds": 300, "svd_components": 128},
        "random_forest": {"trees": 500, "svd_components": 128, "min_samples_leaf": 2},
        "svc_rbf": {"C": 1.0, "kernel": "rbf", "probability": True, "encoder": "sentence-transformers/all-MiniLM-L6-v2", "frozen": True},
        "device": str(device),
    }
    (args.output_dir / "protocol.json").write_text(json.dumps(protocol, indent=2), encoding="utf-8")
    if partial_path.exists():
        partial_path.unlink()
    print(aggregate_results(results).to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
