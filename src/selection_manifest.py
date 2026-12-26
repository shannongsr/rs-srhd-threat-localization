"""Use only the validation screen and unlabeled risk distances for selection."""
from pathlib import Path
import pandas as pd

MODELS = {"BGE": "BAAI/bge-base-en-v1.5", "MiniLM": "sentence-transformers/all-MiniLM-L6-v2",
          "MPNet": "sentence-transformers/all-mpnet-base-v2"}
FAMILIES = {"local": "local_semantic_surface", "relation": "relation_semantic_surface",
            "hybrid": "relational_hybrid"}
ROOT = Path(__file__).resolve().parents[1] / "results_round2/search"


def build():
    rows = []
    for expert in MODELS:
        folder = ROOT / expert
        scores = pd.read_csv(folder / "candidate_validation_summary.csv")
        distances = pd.read_csv(folder / "locked_test_results.csv",
                                usecols=["split","model","seed","unlabeled_risk_wasserstein"])
        for split in "ABC":
            grid = scores[scores.split == split]
            if grid.candidate.nunique() != 6:
                raise ValueError("Six configurations required")
            best = grid.sort_values(["validation_macro_f1_mean","validation_risk_utility_mean","candidate"],
                                    ascending=[False,False,True]).iloc[0]
            record = distances[(distances.split == split) & (distances.seed == 42)].iloc[0]
            if record.model != best.candidate:
                raise ValueError("Distance and candidate do not match")
            family, head = best.candidate.split("_")
            rows.append(dict(expert=expert, split=split, candidate=best.candidate,
                             feature=FAMILIES[family], head="direct" if head=="multiclass" else head,
                             validation_f1=best.validation_macro_f1_mean,
                             distance=record.unlabeled_risk_wasserstein))
    frame = pd.DataFrame(rows).sort_values(["split","distance","expert"])
    frame["selected"] = ~frame.duplicated("split")
    frame.to_csv(ROOT/"selection.csv", index=False)
    print(frame.to_string(index=False))


def settings():
    df = pd.read_csv(ROOT/"selection.csv")
    selected = df[df.selected].set_index("split")
    encoders = {s: (row.expert, MODELS[row.expert]) for s,row in selected.iterrows()}
    return encoders, selected.feature.to_dict(), df.set_index(["expert","split"])


if __name__ == "__main__":
    build()
