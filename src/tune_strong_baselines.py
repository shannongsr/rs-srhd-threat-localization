from __future__ import annotations

import argparse
import itertools
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sentence_transformers import SentenceTransformer
from sklearn.decomposition import TruncatedSVD
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import FeatureUnion, make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from train_expanded_event_baselines import flatten, metric_values, select_threshold, structured_features


SEEDS = [1, 7, 21, 42, 84]
C_GRID = [0.03, 0.1, 0.3, 1.0, 3.0, 10.0]


def choose(probability_y_pairs, complexity_key):
    best = None
    for params, classifier, valid_probability, test_probability, y_valid in probability_y_pairs:
        threshold, values = select_threshold(y_valid, valid_probability)
        score = (values["macro_f1"], values["risk_utility"], complexity_key(params))
        if best is None or score > best[0]:
            best = (score, params, classifier, threshold, values, test_probability)
    if best is None:
        raise RuntimeError("No baseline candidate was evaluated")
    return best


def vectorizer():
    return FeatureUnion(
        [
            ("word", TfidfVectorizer(ngram_range=(1, 2), min_df=1, max_features=10000, sublinear_tf=True)),
            ("char", TfidfVectorizer(analyzer="char", ngram_range=(3, 5), min_df=1, max_features=10000, sublinear_tf=True)),
        ]
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=Path, default=Path("results/tuned_strong_baselines_v1"))
    parser.add_argument("--device", default="mps")
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    split_dirs = {
        "A": Path("data/event_group_split_v2"),
        "B": Path("data/event_group_split_b_v2"),
        "C": Path("data/event_group_split_c_v2"),
    }
    encoder = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2", device=args.device)
    rows = []
    selected_rows = []
    for split, directory in split_dirs.items():
        frames = {part: pd.read_csv(directory / f"{part}.csv") for part in ["train", "valid", "test"]}
        flattened = {part: flatten(frame) for part, frame in frames.items()}
        train_text, y_train, train_position, train_numeric = flattened["train"]
        valid_text, y_valid, valid_position, valid_numeric = flattened["valid"]
        test_text, y_test, test_position, test_numeric = flattened["test"]

        tfidf = vectorizer()
        train_sparse = tfidf.fit_transform(train_text)
        valid_sparse = tfidf.transform(valid_text)
        test_sparse = tfidf.transform(test_text)
        components = min(128, train_sparse.shape[0] - 1, train_sparse.shape[1] - 1)
        svd = TruncatedSVD(n_components=components, algorithm="arpack", random_state=42)
        train_svd = np.concatenate([svd.fit_transform(train_sparse), structured_features(train_position, train_numeric)], axis=1)
        valid_svd = np.concatenate([svd.transform(valid_sparse), structured_features(valid_position, valid_numeric)], axis=1)
        test_svd = np.concatenate([svd.transform(test_sparse), structured_features(test_position, test_numeric)], axis=1)

        all_text = train_text + valid_text + test_text
        embedding = encoder.encode(all_text, batch_size=64, show_progress_bar=False, normalize_embeddings=True)
        n_train, n_valid = len(train_text), len(valid_text)
        train_sbert = np.ascontiguousarray(np.concatenate([embedding[:n_train], structured_features(train_position, train_numeric)], axis=1), dtype=np.float64)
        valid_sbert = np.ascontiguousarray(np.concatenate([embedding[n_train:n_train+n_valid], structured_features(valid_position, valid_numeric)], axis=1), dtype=np.float64)
        test_sbert = np.ascontiguousarray(np.concatenate([embedding[n_train+n_valid:], structured_features(test_position, test_numeric)], axis=1), dtype=np.float64)

        for seed in SEEDS:
            candidates = []
            for c_value in C_GRID:
                classifier = LogisticRegression(max_iter=4000, class_weight="balanced", C=c_value, solver="liblinear", random_state=seed)
                classifier.fit(train_sparse, y_train)
                candidates.append(({"C": c_value}, classifier, classifier.predict_proba(valid_sparse), classifier.predict_proba(test_sparse), y_valid))
            best = choose(candidates, lambda params: -params["C"])
            model_sets = [("tfidf_lr", best, {"vectorizer": tfidf})]

            candidates = []
            for c_value in C_GRID:
                classifier = LogisticRegression(max_iter=4000, class_weight="balanced", C=c_value, solver="liblinear", random_state=seed)
                classifier.fit(train_sbert, y_train)
                candidates.append(({"C": c_value}, classifier, classifier.predict_proba(valid_sbert), classifier.predict_proba(test_sbert), y_valid))
            best = choose(candidates, lambda params: -params["C"])
            model_sets.append(("sbert_lr", best, {"encoder_name": "sentence-transformers/all-MiniLM-L6-v2"}))

            candidates = []
            for c_value, gamma in itertools.product([0.1, 1.0, 10.0], ["scale", 0.01, 0.1]):
                classifier = make_pipeline(StandardScaler(), SVC(C=c_value, gamma=gamma, kernel="rbf", class_weight="balanced", probability=True, random_state=seed))
                classifier.fit(train_sbert, y_train)
                candidates.append(({"C": c_value, "gamma": gamma}, classifier, classifier.predict_proba(valid_sbert), classifier.predict_proba(test_sbert), y_valid))
            best = choose(candidates, lambda params: -float(params["C"]))
            model_sets.append(("svc_rbf", best, {"encoder_name": "sentence-transformers/all-MiniLM-L6-v2"}))

            candidates = []
            for leaves, depth in itertools.product([15, 31], [5, -1]):
                classifier = LGBMClassifier(objective="multiclass", num_class=3, n_estimators=300, learning_rate=0.03, num_leaves=leaves, max_depth=depth, min_child_samples=10, subsample=0.85, colsample_bytree=0.85, reg_lambda=1e-3, class_weight="balanced", random_state=seed, n_jobs=1, verbosity=-1)
                classifier.fit(train_svd, y_train)
                params = {"num_leaves": leaves, "max_depth": depth, "n_estimators": 300, "learning_rate": 0.03}
                candidates.append((params, classifier, classifier.predict_proba(valid_svd), classifier.predict_proba(test_svd), y_valid))
            best = choose(candidates, lambda params: -float(params["num_leaves"]))
            model_sets.append(("lightgbm", best, {"vectorizer": tfidf, "svd": svd}))

            candidates = []
            for depth, leaf in itertools.product([None, 12], [1, 2]):
                classifier = RandomForestClassifier(n_estimators=500, max_depth=depth, max_features="sqrt", min_samples_leaf=leaf, class_weight="balanced_subsample", random_state=seed, n_jobs=1)
                classifier.fit(train_svd, y_train)
                params = {"n_estimators": 500, "max_depth": depth, "min_samples_leaf": leaf}
                candidates.append((params, classifier, classifier.predict_proba(valid_svd), classifier.predict_proba(test_svd), y_valid))
            best = choose(candidates, lambda params: -float(params["min_samples_leaf"]))
            model_sets.append(("random_forest", best, {"vectorizer": tfidf, "svd": svd}))

            for model_name, best, metadata in model_sets:
                _, params, classifier, threshold, validation_values, test_probability = best
                values = metric_values(y_test, test_probability, threshold)
                checkpoint = args.output_dir / "checkpoints" / split / f"{model_name}_seed{seed}.joblib"
                checkpoint.parent.mkdir(parents=True, exist_ok=True)
                joblib.dump({**metadata, "classifier": classifier, "selected_params": params}, checkpoint)
                row = {
                    "split": split,
                    "model": model_name,
                    "seed": seed,
                    "threshold": threshold,
                    "validation_macro_f1": validation_values["macro_f1"],
                    "validation_benign_fpr": validation_values["benign_event_fpr"],
                    "selected_params": json.dumps(params, sort_keys=True),
                    **values,
                    "checkpoint": str(checkpoint),
                }
                rows.append(row)
                selected_rows.append({key: row[key] for key in ["split", "model", "seed", "selected_params", "threshold", "validation_macro_f1"]})
                print(split, seed, model_name, params, values["macro_f1"], flush=True)

    results = pd.DataFrame(rows)
    results.to_csv(args.output_dir / "per_seed_results.csv", index=False)
    metrics = ["macro_f1", "attack_event_recall", "attack_detection_recall", "benign_event_fpr", "risk_utility"]
    aggregations = {f"{metric}_mean": (metric, "mean") for metric in metrics}
    aggregations.update({f"{metric}_std": (metric, "std") for metric in metrics})
    aggregations["threshold_mean"] = ("threshold", "mean")
    results.groupby(["split", "model"], as_index=False).agg(**aggregations).to_csv(args.output_dir / "summary.csv", index=False)
    pd.DataFrame(selected_rows).to_csv(args.output_dir / "selected_hyperparameters.csv", index=False)
    protocol = {
        "selection": "hyperparameters and attack threshold selected on validation data independently within each outer split",
        "C_grid": C_GRID,
        "svc_grid": {"C": [0.1, 1.0, 10.0], "gamma": ["scale", 0.01, 0.1]},
        "lightgbm_grid": {"num_leaves": [15, 31], "max_depth": [5, -1]},
        "random_forest_grid": {"max_depth": [None, 12], "min_samples_leaf": [1, 2]},
        "seeds": SEEDS,
    }
    (args.output_dir / "protocol.json").write_text(json.dumps(protocol, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
