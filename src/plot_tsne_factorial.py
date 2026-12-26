from __future__ import annotations

import argparse
import json
import warnings
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer
from sklearn.manifold import TSNE
from sklearn.metrics import silhouette_score

from plotting import PALETTE, add_panel_label, apply_paper_style, save_figure, style_axes
from train_expanded_event_baselines import flatten
from train_sbert_relational_hierarchy import choose_device, encode_frame, feature_matrix, predict_probability


CLASS_NAMES = ["Benign", "Stealthy", "Destructive"]
CLASS_COLORS = {0: PALETTE["direct"], 1: PALETTE["conditional"], 2: PALETTE["risk"]}
CLASS_MARKERS = {0: "o", 1: "^", 2: "s"}
CONFIGURATIONS = [
    ("local_multiclass", "Local + direct", "(a)"),
    ("local_hierarchical", "Local + hierarchical", "(b)"),
    ("hybrid_multiclass", "Hybrid relational + direct", "(c)"),
    ("hybrid_hierarchical", "Hybrid relational + hierarchical", "(d)"),
]


def balanced_indices(labels: np.ndarray, per_class: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return np.concatenate(
        [rng.choice(np.flatnonzero(labels == class_id), size=per_class, replace=False) for class_id in range(3)]
    )


def build_feature_cache(
    frame: pd.DataFrame,
    encoded: tuple[np.ndarray, np.ndarray, np.ndarray],
    transformer: dict[str, object],
    context_mode: str,
) -> dict[str, np.ndarray]:
    embeddings, _, structured = encoded
    local = feature_matrix(embeddings, structured, "local", context_mode)
    texts = flatten(frame)[0]
    lexical = transformer["svd"].transform(transformer["vectorizer"].transform(texts))
    lexical_events = lexical.reshape(len(frame), 4, -1)
    hybrid_auxiliary = np.concatenate([structured, lexical_events], axis=-1)
    hybrid = feature_matrix(embeddings, hybrid_auxiliary, "relation", context_mode)
    return {"local": local, "hybrid": hybrid}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, default=Path("data/event_group_split_v2"))
    parser.add_argument("--model-dir", type=Path, default=Path("results/sbert_relational_hierarchy_prefix_v1"))
    parser.add_argument("--result-dir", type=Path, default=Path("results/final_relational_model_prefix_v1"))
    parser.add_argument("--output", type=Path, default=Path("figures/final_tsne"))
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()

    args.result_dir.mkdir(parents=True, exist_ok=True)
    lock = json.loads((args.model_dir / "model_lock.json").read_text(encoding="utf-8"))
    context_mode = lock.get("context_mode", "prefix")
    encoder = SentenceTransformer(lock["encoder"], device=choose_device(args.device))
    test = pd.read_csv(args.data_dir / "test.csv")
    encoded = encode_frame(test, encoder)
    labels = encoded[1].reshape(-1)
    transformer = joblib.load(args.model_dir / "feature_transformers" / "split_A_tfidf_svd.joblib")
    feature_cache = build_feature_cache(test, encoded, transformer, context_mode)

    selected = balanced_indices(labels, per_class=80, seed=20260801)
    selected_labels = labels[selected]
    points_rows: list[dict[str, object]] = []
    summaries: dict[str, float | int | str] = {
        "split": "A",
        "seed": args.seed,
        "balanced_events_per_class": 80,
        "sample_seed": 20260801,
        "tsne_random_state": 42,
        "perplexity": 25,
        "input_space": "three-class posterior probability",
    }
    coordinates: dict[str, np.ndarray] = {}

    for candidate, _, _ in CONFIGURATIONS:
        family = candidate.split("_")[0]
        bundle = joblib.load(args.model_dir / "checkpoints" / "A" / f"{candidate}_seed{args.seed}.joblib")
        probability = predict_probability(bundle, feature_cache[family])
        selected_probability = probability[selected]
        summaries[f"{candidate}_silhouette"] = float(silhouette_score(selected_probability, selected_labels))
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", category=FutureWarning)
            coordinates[candidate] = TSNE(
                n_components=2,
                perplexity=25,
                learning_rate="auto",
                init="random",
                random_state=42,
            ).fit_transform(selected_probability)
        for local_index, source_index in enumerate(selected):
            points_rows.append(
                {
                    "configuration": candidate,
                    "source_index": int(source_index),
                    "y_true": int(selected_labels[local_index]),
                    "x": float(coordinates[candidate][local_index, 0]),
                    "y": float(coordinates[candidate][local_index, 1]),
                }
            )

    apply_paper_style()
    fig, axes = plt.subplots(2, 2, figsize=(10.2, 8.2))
    for ax, (candidate, title, label) in zip(axes.ravel(), CONFIGURATIONS):
        points = coordinates[candidate]
        for class_id in range(3):
            mask = selected_labels == class_id
            ax.scatter(
                points[mask, 0],
                points[mask, 1],
                s=33,
                alpha=0.82,
                color=CLASS_COLORS[class_id],
                marker=CLASS_MARKERS[class_id],
                edgecolor="white",
                linewidth=0.38,
                label=CLASS_NAMES[class_id],
            )
        score = float(summaries[f"{candidate}_silhouette"])
        ax.set_title(f"{title}\nSilhouette = {score:.3f}", fontsize=13.5, pad=8)
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_box_aspect(0.78)
        style_axes(ax)
        add_panel_label(ax, label)

    handles, legend_labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, legend_labels, loc="upper center", ncol=3, bbox_to_anchor=(0.5, 0.995), fontsize=12.5)
    fig.subplots_adjust(top=0.89, bottom=0.04, left=0.035, right=0.99, wspace=0.10, hspace=0.20)
    save_figure(fig, args.output)

    pd.DataFrame(points_rows).to_csv(args.result_dir / "tsne_factorial_points_split_a.csv", index=False)
    (args.result_dir / "tsne_factorial_summary.json").write_text(
        json.dumps(summaries, indent=2), encoding="utf-8"
    )
    print(json.dumps(summaries, indent=2))


if __name__ == "__main__":
    main()
