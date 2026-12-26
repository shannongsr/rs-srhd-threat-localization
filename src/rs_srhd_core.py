from __future__ import annotations

import re
from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import FeatureUnion


SEEDS = (1, 7, 21, 42, 84)
C_GRID = (0.03, 0.1, 0.3, 1.0, 3.0, 10.0)
THRESHOLDS = np.arange(0.300, 1.000, 0.001)


def root_group(sample_id: str) -> str:
    return re.sub(r"_pos[0-3]$", "", str(sample_id))


def tokenize(text: str) -> list[str]:
    return [token for token in str(text).lower().replace("/", " ").replace(":", " ").split() if token]


def event_features(text: str) -> list[float]:
    raw = str(text)
    tokens = tokenize(raw)
    lower = raw.lower()
    action_words = [
        "use", "access", "send", "share", "modify", "change", "create", "execute",
        "redirect", "allocate", "withdraw", "trade", "adjust", "capture",
    ]
    negation_words = ["not", "without", "unauthorized", "unnoticed", "secret", "covert"]
    return [
        min(len(tokens) / 48.0, 4.0),
        min(len(raw) / 300.0, 4.0),
        min(sum(character.isdigit() for character in raw) / 12.0, 4.0),
        min((raw.count("$") + raw.count("€") + raw.count("£")) / 2.0, 4.0),
        min(sum(character.isupper() for character in raw) / 20.0, 4.0),
        min(sum(word in lower for word in action_words) / 4.0, 4.0),
        min(sum(word in lower for word in negation_words) / 3.0, 4.0),
        min((raw.count("!") + raw.count("?")) / 2.0, 4.0),
    ]


def flatten(frame: pd.DataFrame) -> tuple[list[str], np.ndarray, np.ndarray, np.ndarray]:
    texts: list[str] = []
    labels: list[int] = []
    positions: list[int] = []
    numeric: list[list[float]] = []
    for _, row in frame.iterrows():
        event_labels = [int(value) for value in str(row.event_labels).split(",")]
        for position in range(4):
            text = str(row[f"event_{position + 1}"])
            texts.append(text)
            labels.append(event_labels[position])
            positions.append(position)
            numeric.append(event_features(text))
    return texts, np.asarray(labels), np.asarray(positions), np.asarray(numeric, dtype=np.float64)


def structured_features(positions: np.ndarray, numeric: np.ndarray) -> np.ndarray:
    return np.concatenate([np.eye(4, dtype=np.float64)[positions], numeric], axis=1)


def encode_frame(frame: pd.DataFrame, encoder) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    texts, labels, positions, numeric = flatten(frame)
    embeddings = encoder.encode(
        texts,
        batch_size=64,
        show_progress_bar=False,
        normalize_embeddings=True,
    ).astype(np.float64)
    return (
        embeddings.reshape(len(frame), 4, -1),
        labels.reshape(len(frame), 4),
        structured_features(positions, numeric).reshape(len(frame), 4, -1),
    )


@dataclass
class LexicalTransformer:
    vectorizer: FeatureUnion
    svd: TruncatedSVD

    def transform(self, frame: pd.DataFrame) -> np.ndarray:
        texts = flatten(frame)[0]
        values = self.svd.transform(self.vectorizer.transform(texts))
        return values.reshape(len(frame), 4, -1).astype(np.float64)


def fit_lexical_transformer(train: pd.DataFrame) -> LexicalTransformer:
    vectorizer = FeatureUnion(
        [
            ("word", TfidfVectorizer(ngram_range=(1, 2), min_df=1, max_features=10000)),
            ("char", TfidfVectorizer(analyzer="char", ngram_range=(3, 5), min_df=1, max_features=10000)),
        ]
    )
    sparse = vectorizer.fit_transform(flatten(train)[0])
    components = min(128, sparse.shape[0] - 1, sparse.shape[1] - 1)
    svd = TruncatedSVD(n_components=components, algorithm="arpack", random_state=42)
    svd.fit(sparse)
    return LexicalTransformer(vectorizer=vectorizer, svd=svd)


def relation_features(
    embeddings: np.ndarray,
    auxiliary: np.ndarray,
    shuffled_context: bool = False,
    shuffle_seed: int = 0,
) -> np.ndarray:
    trajectories, events, dimension = embeddings.shape
    adjacency = np.asarray(
        [
            [1.0, 0.0, 0.0, 0.0],
            [1.0, 1.0, 0.0, 0.0],
            [0.5, 1.0, 1.0, 0.0],
            [0.0, 0.5, 1.0, 1.0],
        ],
        dtype=np.float64,
    )
    adjacency /= adjacency.sum(axis=1, keepdims=True)
    rng = np.random.default_rng(shuffle_seed)
    shuffled = np.empty_like(embeddings)
    for source_position in range(events):
        shuffled[:, source_position] = embeddings[rng.permutation(trajectories), source_position]

    rows = []
    for target_position in range(events):
        context = shuffled.copy() if shuffled_context else embeddings
        if shuffled_context:
            context[:, target_position] = embeddings[:, target_position]
        weights = adjacency[target_position]
        neighbor = np.einsum("j,njd->nd", weights, context)
        prefix_mean = context[:, : target_position + 1].mean(axis=1)
        target = embeddings[:, target_position]
        similarities = np.zeros((trajectories, 4), dtype=np.float64)
        similarities[:, : target_position + 1] = np.einsum(
            "nd,njd->nj", target, context[:, : target_position + 1]
        )
        rows.append(
            np.concatenate(
                [
                    target,
                    neighbor,
                    prefix_mean,
                    target - neighbor,
                    target - prefix_mean,
                    target * neighbor,
                    similarities,
                    auxiliary[:, target_position],
                ],
                axis=1,
            )
        )
    stacked = np.stack(rows, axis=1)
    expected = 6 * dimension + 4 + auxiliary.shape[-1]
    if stacked.shape[-1] != expected:
        raise AssertionError(f"Unexpected relation feature dimension {stacked.shape[-1]} != {expected}")
    return np.ascontiguousarray(stacked.reshape(trajectories * events, -1))


def variant_features(
    embeddings: np.ndarray,
    structured: np.ndarray,
    lexical: np.ndarray | None,
    variant: str,
    shuffle_seed: int = 0,
) -> np.ndarray:
    trajectories, events, _ = embeddings.shape
    if variant == "text_only_semantic":
        return np.ascontiguousarray(embeddings.reshape(trajectories * events, -1))
    if variant == "local_semantic_lexical":
        if lexical is None:
            raise ValueError("Lexical features are required")
        return np.ascontiguousarray(
            np.concatenate([embeddings, structured, lexical], axis=-1).reshape(trajectories * events, -1)
        )
    if variant in {"relational_hybrid", "context_shuffled_relational"}:
        if lexical is None:
            raise ValueError("Lexical features are required")
        auxiliary = np.concatenate([structured, lexical], axis=-1)
        return relation_features(
            embeddings,
            auxiliary,
            shuffled_context=variant == "context_shuffled_relational",
            shuffle_seed=shuffle_seed,
        )
    if variant == "relation_semantic_surface":
        return relation_features(embeddings, structured)
    if variant == "local_semantic_surface":
        return np.ascontiguousarray(
            np.concatenate([embeddings, structured], axis=-1).reshape(trajectories * events, -1)
        )
    raise ValueError(variant)


def fit_model(head: str, x: np.ndarray, y: np.ndarray, c_value: float, seed: int) -> dict[str, object]:
    if head == "direct":
        classifier = LogisticRegression(
            max_iter=4000,
            class_weight="balanced",
            C=c_value,
            solver="liblinear",
            random_state=seed,
        )
        classifier.fit(x, y)
        return {"head": head, "classifier": classifier}
    if head == "hierarchical":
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
        subtype_head.fit(x[y > 0], y[y > 0] - 1)
        return {"head": head, "attack_head": attack_head, "subtype_head": subtype_head}
    raise ValueError(head)


def predict_probability(model: dict[str, object], x: np.ndarray) -> np.ndarray:
    with np.errstate(over="ignore", divide="ignore", invalid="ignore"):
        if model["head"] == "direct":
            probability = model["classifier"].predict_proba(x)
        else:
            attack = model["attack_head"].predict_proba(x)[:, 1]
            subtype = model["subtype_head"].predict_proba(x)
            probability = np.column_stack(
                [1.0 - attack, attack * subtype[:, 0], attack * subtype[:, 1]]
            )
    if not np.isfinite(probability).all():
        raise FloatingPointError("Non-finite model probability")
    return probability


def structured_probability(probability: np.ndarray) -> np.ndarray:
    trajectories = probability.reshape(-1, 4, 3)
    risk = trajectories[:, :, 1:].sum(axis=-1)
    subtype = trajectories[:, :, 1:] / np.maximum(risk[:, :, None], 1e-12)
    location = risk.argmax(axis=1)
    presence = risk.max(axis=1)
    result = np.zeros_like(trajectories)
    result[:, :, 0] = 1.0
    row = np.arange(len(trajectories))
    result[row, location, 0] = 1.0 - presence
    result[row, location, 1:] = presence[:, None] * subtype[row, location]
    return result.reshape(-1, 3)


def predict_labels(
    probability: np.ndarray,
    threshold: float,
    sitd: bool,
    decision_rule: str = "risk_first",
) -> np.ndarray:
    """Decode class labels from three-class posterior probabilities.

    The canonical ``risk_first`` rule first decides attack presence from the
    combined attack probability and then assigns the more probable attack
    subtype.  ``argmax_veto`` reproduces the rule used in the first public
    release and is retained only for decision-rule sensitivity analysis.
    """
    effective = structured_probability(probability) if sitd else probability
    risk = effective[:, 1:].sum(axis=1)

    if decision_rule == "risk_first":
        prediction = np.zeros(len(effective), dtype=int)
        attack = risk >= threshold
        prediction[attack] = 1 + effective[attack, 1:].argmax(axis=1)
        return prediction

    if decision_rule == "argmax_veto":
        prediction = effective.argmax(axis=1)
        prediction[risk < threshold] = 0
        return prediction

    raise ValueError(f"Unknown decision rule: {decision_rule}")


def classification_metrics(y: np.ndarray, prediction: np.ndarray) -> dict[str, float]:
    attack = y > 0
    benign = ~attack
    confusion = np.bincount(3 * y.astype(int) + prediction.astype(int), minlength=9).reshape(3, 3)
    true_positive = np.diag(confusion).astype(float)
    predicted_count = confusion.sum(axis=0).astype(float)
    true_count = confusion.sum(axis=1).astype(float)
    precision = np.divide(
        true_positive, predicted_count, out=np.zeros(3, dtype=float), where=predicted_count > 0
    )
    recall = np.divide(
        true_positive, true_count, out=np.zeros(3, dtype=float), where=true_count > 0
    )
    class_f1 = np.divide(
        2.0 * precision * recall,
        precision + recall,
        out=np.zeros(3, dtype=float),
        where=(precision + recall) > 0,
    )
    binary_true_positive = int((attack & (prediction > 0)).sum())
    binary_predicted_positive = int((prediction > 0).sum())
    return {
        "macro_f1": float(class_f1.mean()),
        "attack_event_recall": float(((prediction == y) & attack).sum() / max(1, attack.sum())),
        "attack_detection_recall": float(((prediction > 0) & attack).sum() / max(1, attack.sum())),
        "attack_precision": float(binary_true_positive / max(1, binary_predicted_positive)),
        "benign_event_fpr": float(((prediction > 0) & benign).sum() / max(1, benign.sum())),
        "risk_utility": float(((prediction == y) & attack).sum() / max(1, attack.sum()))
        - 2.0 * float(((prediction > 0) & benign).sum() / max(1, benign.sum())),
    }


def select_threshold(y: np.ndarray, probability: np.ndarray, sitd: bool) -> tuple[float, dict[str, float]]:
    """Evaluate the complete grid via sorted risk counts and three-class F1."""
    p = structured_probability(probability) if sitd else probability
    risk = p[:, 1:].sum(axis=1)
    subtype = p[:, 1:].argmax(axis=1) + 1
    n = np.bincount(y, minlength=3)
    counts = np.zeros((len(THRESHOLDS), 3, 3), dtype=np.int64)
    for truth in range(3):
        for pred in (1, 2):
            scores = np.sort(risk[(y == truth) & (subtype == pred)])
            counts[:, truth, pred] = len(scores) - np.searchsorted(scores, THRESHOLDS)
        counts[:, truth, 0] = n[truth] - counts[:, truth, 1:].sum(axis=1)
    tp = counts.diagonal(axis1=1, axis2=2)
    precision = tp / np.maximum(counts.sum(axis=1), 1)
    recall = tp / np.maximum(n, 1)
    f1 = np.divide(2 * precision * recall, precision + recall,
                   out=np.zeros_like(precision), where=precision + recall > 0).mean(axis=1)
    fpr = counts[:, 0, 1:].sum(axis=1) / max(1, n[0])
    utility = tp[:, 1:].sum(axis=1) / max(1, n[1:].sum()) - 2 * fpr
    valid = np.flatnonzero(fpr <= 0.10 + 1e-12)
    if not len(valid):
        raise RuntimeError("No feasible threshold")
    best = valid[np.lexsort((valid, -utility[valid], -f1[valid]))[0]]
    cut = float(THRESHOLDS[best])
    return cut, classification_metrics(y, predict_labels(probability, cut, sitd))


def tune_model(
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_valid: np.ndarray,
    y_valid: np.ndarray,
    seed: int,
) -> tuple[dict[str, object], dict[str, object]]:
    candidates = []
    for head in ("direct", "hierarchical"):
        for c_value in C_GRID:
            model = fit_model(head, x_train, y_train, c_value, seed)
            probability = predict_probability(model, x_valid)
            point_threshold, point_metrics = select_threshold(y_valid, probability, sitd=False)
            candidates.append(
                (
                    point_metrics["macro_f1"],
                    point_metrics["risk_utility"],
                    -c_value,
                    -point_threshold,
                    model,
                    head,
                    c_value,
                    probability,
                )
            )
    chosen = max(candidates, key=lambda row: row[:4])
    model, head, c_value, valid_probability = chosen[4], chosen[5], chosen[6], chosen[7]
    sitd_threshold, sitd_metrics = select_threshold(y_valid, valid_probability, sitd=True)
    metadata = {
        "head": head,
        "c_value": c_value,
        "sitd_threshold": sitd_threshold,
        **{f"validation_{key}": value for key, value in sitd_metrics.items()},
    }
    return model, metadata


def temperature_scale(probability: np.ndarray, temperature: float) -> np.ndarray:
    logits = np.log(np.clip(probability, 1e-12, 1.0)) / temperature
    logits -= logits.max(axis=1, keepdims=True)
    exponentiated = np.exp(logits)
    return exponentiated / exponentiated.sum(axis=1, keepdims=True)


def fit_temperature(y: np.ndarray, probability: np.ndarray) -> float:
    def objective(temperature: float) -> float:
        calibrated = temperature_scale(probability, temperature)
        return float(-np.log(np.clip(calibrated[np.arange(len(y)), y], 1e-12, 1.0)).mean())

    return float(minimize_scalar(objective, bounds=(0.25, 5.0), method="bounded").x)


def binary_calibration_metrics(y: np.ndarray, probability: np.ndarray, bins: int = 10) -> dict[str, float]:
    target = (y > 0).astype(float)
    risk = 1.0 - probability[:, 0]
    clipped = np.clip(risk, 1e-12, 1.0 - 1e-12)
    brier = float(np.mean((risk - target) ** 2))
    log_loss = float(-np.mean(target * np.log(clipped) + (1.0 - target) * np.log(1.0 - clipped)))
    edges = np.linspace(0.0, 1.0, bins + 1)
    ece = 0.0
    for index in range(bins):
        mask = (risk >= edges[index]) & (
            risk < edges[index + 1] if index < bins - 1 else risk <= edges[index + 1]
        )
        if mask.any():
            ece += float(mask.mean() * abs(risk[mask].mean() - target[mask].mean()))
    return {"binary_brier": brier, "binary_log_loss": log_loss, "binary_ece": ece}


def reliability_bins(y: np.ndarray, probability: np.ndarray, bins: int = 10) -> pd.DataFrame:
    target = (y > 0).astype(float)
    risk = 1.0 - probability[:, 0]
    edges = np.linspace(0.0, 1.0, bins + 1)
    rows = []
    for index in range(bins):
        mask = (risk >= edges[index]) & (
            risk < edges[index + 1] if index < bins - 1 else risk <= edges[index + 1]
        )
        rows.append(
            {
                "bin": index + 1,
                "lower": edges[index],
                "upper": edges[index + 1],
                "count": int(mask.sum()),
                "mean_risk": float(risk[mask].mean()) if mask.any() else np.nan,
                "attack_fraction": float(target[mask].mean()) if mask.any() else np.nan,
            }
        )
    return pd.DataFrame(rows)
