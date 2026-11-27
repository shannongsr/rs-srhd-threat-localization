from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
import numpy as np
import pandas as pd


COLORS = {
    "wasserstein": "#d08c28",
    "validation_only": "#2a6f97",
    "fixed_ensemble": "#2a9d8f",
}
LABELS = {
    "wasserstein": "Wasserstein",
    "validation_only": "Validation only",
    "fixed_ensemble": "Fixed ensemble",
}
MARKERS = {"wasserstein": "^", "validation_only": "o", "fixed_ensemble": "s"}


def apply_style() -> None:
    available = {font.name for font in font_manager.fontManager.ttflist}
    font = next(
        (name for name in ("Times New Roman", "Times", "Nimbus Roman", "TeX Gyre Termes") if name in available),
        "DejaVu Serif",
    )
    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": [font],
            "font.size": 11,
            "font.weight": "bold",
            "axes.labelweight": "bold",
            "axes.titleweight": "bold",
            "axes.linewidth": 1.15,
            "xtick.direction": "in",
            "ytick.direction": "in",
            "legend.frameon": False,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def style_axis(axis: plt.Axes, panel: str) -> None:
    for spine in axis.spines.values():
        spine.set_visible(True)
        spine.set_linewidth(1.15)
    axis.grid(axis="y", linestyle="--", linewidth=0.55, alpha=0.22)
    axis.text(
        0.02,
        0.98,
        panel,
        transform=axis.transAxes,
        ha="left",
        va="top",
        fontsize=12,
        fontweight="bold",
        bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.86, "pad": 1.4},
    )


def save(fig: plt.Figure, stem: Path) -> None:
    stem.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(stem.with_suffix(".pdf"), bbox_inches="tight")
    fig.savefig(stem.with_suffix(".png"), bbox_inches="tight", dpi=300)
    plt.close(fig)


def plot_selector(summary: pd.DataFrame, output_dir: Path) -> None:
    apply_style()
    fig, axes = plt.subplots(2, 2, figsize=(8.2, 6.1), constrained_layout=True)
    prevalence_view = (
        summary[summary.batch_trajectories == 800]
        .groupby(["attack_trajectory_prevalence", "method"], as_index=False)
        .mean(numeric_only=True)
    )
    batch_view = (
        summary[np.isclose(summary.attack_trajectory_prevalence, 0.05)]
        .groupby(["batch_trajectories", "method"], as_index=False)
        .mean(numeric_only=True)
    )
    for method in ("wasserstein", "validation_only", "fixed_ensemble"):
        one = prevalence_view[prevalence_view.method == method].sort_values("attack_trajectory_prevalence")
        common = dict(color=COLORS[method], marker=MARKERS[method], linewidth=1.8, markersize=5.8, label=LABELS[method])
        axes[0, 0].plot(100 * one.attack_trajectory_prevalence, one.macro_f1, **common)
        axes[0, 1].plot(100 * one.attack_trajectory_prevalence, one.attack_precision, **common)
        two = batch_view[batch_view.method == method].sort_values("batch_trajectories")
        axes[1, 0].plot(two.batch_trajectories, two.macro_f1, **common)
        axes[1, 1].plot(two.batch_trajectories, two.mean_selection_regret, **common)
    axes[0, 0].set(xlabel="Attack-trajectory prevalence (%)", ylabel="Macro-F1")
    axes[0, 1].set(xlabel="Attack-trajectory prevalence (%)", ylabel="Attack precision")
    axes[1, 0].set(xlabel="Batch size (trajectories)", ylabel="Macro-F1")
    axes[1, 1].set(xlabel="Batch size (trajectories)", ylabel="Selection regret")
    axes[0, 0].legend(loc="lower right", fontsize=9)
    for axis, panel in zip(axes.flat, ("(a)", "(b)", "(c)", "(d)")):
        style_axis(axis, panel)
    save(fig, output_dir / "selector_robustness")


def plot_reliability(bins: pd.DataFrame, output_dir: Path) -> None:
    apply_style()
    fig, axes = plt.subplots(1, 3, figsize=(9.0, 3.0), constrained_layout=True)
    colors = {"A": "#2a6f97", "B": "#d08c28", "C": "#2a9d8f"}
    for axis, split, panel in zip(axes, ("A", "B", "C"), ("(a)", "(b)", "(c)")):
        one = bins[(bins.split == split) & (bins["count"] > 0)].copy()
        axis.plot([0, 1], [0, 1], color="#777777", linestyle="--", linewidth=1.0, label="Ideal")
        yerr = np.vstack(
            [
                one.attack_fraction - one.attack_fraction_ci_low,
                one.attack_fraction_ci_high - one.attack_fraction,
            ]
        )
        sizes = 28 + 90 * np.sqrt(one["count"] / one["count"].max())
        axis.errorbar(
            one.mean_risk,
            one.attack_fraction,
            yerr=yerr,
            fmt="none",
            ecolor=colors[split],
            elinewidth=1.0,
            capsize=2.3,
            alpha=0.85,
        )
        axis.scatter(
            one.mean_risk,
            one.attack_fraction,
            s=sizes,
            color=colors[split],
            edgecolor="white",
            linewidth=0.7,
            zorder=3,
            label="Observed",
        )
        axis.set_xlim(-0.03, 1.03)
        axis.set_ylim(-0.03, 1.03)
        axis.set_xlabel("Mean predicted attack risk")
        if split == "A":
            axis.set_ylabel("Observed attack fraction")
        axis.set_title(f"Split {split}")
        style_axis(axis, panel)
    axes[2].legend(loc="lower right", fontsize=8)
    save(fig, output_dir / "binary_attack_reliability")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo-root", type=Path, required=True)
    args = parser.parse_args()
    output_dir = args.repo_root / "results/figures"
    selector = pd.read_csv(args.repo_root / "results/selector_robustness/selector_batch_summary.csv")
    reliability = pd.read_csv(args.repo_root / "results/calibration_routing/reliability_bins.csv")
    plot_selector(selector, output_dir)
    plot_reliability(reliability, output_dir)


if __name__ == "__main__":
    main()
