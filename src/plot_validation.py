from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Rectangle

from plotting import PALETTE, STYLE, add_panel_label, apply_paper_style, heatmap_text_color, save_figure, style_axes

CANDIDATE_ORDER = ["local_multiclass", "local_hierarchical", "relation_multiclass", "relation_hierarchical", "hybrid_multiclass", "hybrid_hierarchical"]
CANDIDATE_LABELS = {
    "local_multiclass": "Local + multiclass",
    "local_hierarchical": "Local + hierarchy",
    "relation_multiclass": "Relation + multiclass",
    "relation_hierarchical": "Relation + hierarchy",
    "hybrid_multiclass": "Hybrid relation + multiclass",
    "hybrid_hierarchical": "Hybrid relation + hierarchy",
}
CANDIDATE_COLORS = {
    "local_multiclass": "#6b7280",
    "local_hierarchical": PALETTE["direct"],
    "relation_multiclass": PALETTE["conditional"],
    "relation_hierarchical": PALETTE["safe"],
    "hybrid_multiclass": PALETTE["graph"],
    "hybrid_hierarchical": PALETTE["risk"],
}
SPLIT_COLORS = {"A": PALETTE["direct"], "B": PALETTE["fusion"], "C": PALETTE["safe"]}
LABEL_NAMES = ["Benign", "Stealthy", "Destructive"]


def panel(ax: plt.Axes, label: str) -> None:
    style_axes(ax)
    add_panel_label(ax, label)


def plot_validation(validation_path: Path, validation_results_path: Path, output: Path) -> None:
    raw_frame = pd.read_csv(validation_path)
    # The current outer protocol selects one configuration within each split.
    # The figure summarizes candidate behavior across splits without using the
    # test set for selection.
    frame = raw_frame.groupby("candidate", as_index=True)[
        ["validation_macro_f1_mean", "validation_risk_utility_mean", "validation_attack_recall_mean"]
    ].mean().reindex(CANDIDATE_ORDER)
    detection_recall = (
        pd.read_csv(validation_results_path)
        .groupby("candidate")["validation_attack_detection_recall"]
        .mean()
        .reindex(CANDIDATE_ORDER)
    )
    frame["validation_attack_detection_recall_mean"] = detection_recall
    metrics = [
        ("validation_macro_f1_mean", "Mean validation Macro-F1 ↑"),
        ("validation_risk_utility_mean", "Mean validation risk utility ↑"),
        ("validation_attack_recall_mean", "Exact attack-event recall ↑"),
        ("validation_attack_detection_recall_mean", "Attack detection recall ↑"),
    ]
    fig, axes = plt.subplots(2, 2, figsize=(9.8, 7.5))
    x = np.arange(len(CANDIDATE_ORDER))
    for ax, (metric, ylabel), label in zip(axes.ravel(), metrics, ["(a)", "(b)", "(c)", "(d)"]):
        values = frame[metric].to_numpy()
        bars = ax.bar(x, values, color=[CANDIDATE_COLORS[c] for c in CANDIDATE_ORDER], width=0.68, edgecolor="white")
        for bar, value in zip(bars, values):
            ax.text(bar.get_x() + bar.get_width() / 2, value + max(0.010, values.max() * 0.030), f"{value:.3f}", ha="center", va="bottom", fontsize=11.5, bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.75, "pad": 0.5})
        ax.set_ylabel(ylabel, fontsize=13)
        ax.set_xticks(x, ["L+M", "L+H", "R+M", "R+H", "HR+M", "HR+H"])
        ax.tick_params(axis="both", labelsize=12)
        ax.set_ylim(0, values.max() * 1.18)
        panel(ax, label)
    legend = [Patch(facecolor=CANDIDATE_COLORS[c], label=CANDIDATE_LABELS[c]) for c in CANDIDATE_ORDER]
    fig.legend(handles=legend, loc="upper center", ncol=2, bbox_to_anchor=(0.5, 0.995), fontsize=12)
    fig.subplots_adjust(top=0.87, bottom=0.10, left=0.11, right=0.98, hspace=0.34, wspace=0.28)
    save_figure(fig, output)

if __name__ == "__main__":
    apply_paper_style()
    root=Path("results_round2/search/MiniLM")
    plot_validation(root/"candidate_validation_summary.csv",root/"candidate_validation_results.csv",Path("results_round2/manuscript_assets/final_candidate_validation"))
