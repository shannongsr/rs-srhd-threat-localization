from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, f1_score, precision_recall_fscore_support


COLORS = {"A": "#2A6F97", "B": "#D08C28", "C": "#2A9D8F"}
METHOD_COLORS = {
    "wasserstein": "#D08C28",
    "validation_only": "#2A6F97",
    "fixed_ensemble": "#2A9D8F",
}


def apply_style() -> None:
    available = {font.name for font in font_manager.fontManager.ttflist}
    family = next(
        (name for name in ("Times New Roman", "Times", "Nimbus Roman", "TeX Gyre Termes") if name in available),
        "DejaVu Serif",
    )
    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": [family],
            "font.size": 10,
            "axes.labelweight": "bold",
            "axes.linewidth": 1.0,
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
        spine.set_linewidth(1.0)
    axis.grid(axis="y", linestyle="--", linewidth=0.5, alpha=0.20)
    axis.text(
        0.02,
        0.98,
        panel,
        transform=axis.transAxes,
        ha="left",
        va="top",
        fontsize=11,
        fontweight="bold",
        bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.86, "pad": 1.2},
    )


def save(fig: plt.Figure, output_dir: Path, name: str) -> None:
    fig.savefig(output_dir / f"{name}.pdf", bbox_inches="tight")
    fig.savefig(output_dir / f"{name}.png", bbox_inches="tight", dpi=300)
    plt.close(fig)


def event_metrics(y: np.ndarray, prediction: np.ndarray) -> dict[str, float]:
    attack = y > 0
    benign = ~attack
    return {
        "macro_f1": float(f1_score(y, prediction, average="macro", zero_division=0)),
        "exact_attack_event_recall": float(((y == prediction) & attack).sum() / attack.sum()),
        "attack_detection_recall": float(((prediction > 0) & attack).sum() / attack.sum()),
        "benign_event_fpr": float(((prediction > 0) & benign).sum() / benign.sum()),
    }


def prepare_tables(root: Path, output_dir: Path) -> dict[str, pd.DataFrame]:
    matched_dir = root / "results_round2/matched_controls"
    baseline_dir = root / "results_round2/fair_baselines"
    selector_dir = root / "results_round2/selector_robustness"
    calibration_dir = root / "results_round2/calibration_routing"

    matched_results = pd.read_csv(matched_dir / "matched_control_results.csv")
    matched_events = pd.read_csv(matched_dir / "matched_control_event_predictions.csv")
    selected_results = matched_results[matched_results.variant.eq("selected_pipeline")].copy()
    selected_events = matched_events[matched_events.variant.eq("selected_pipeline")].copy()
    selected_events = selected_events.sort_values(["split", "trajectory_index", "event_position"])
    selected_events["event_index"] = selected_events.groupby("split").cumcount()

    baseline = pd.read_csv(baseline_dir / "fair_baseline_summary.csv")
    baseline = baseline[baseline.decoder.eq("sitd")].copy()
    baseline_table = baseline[
        [
            "split",
            "model",
            "macro_f1_mean",
            "attack_event_recall_mean",
            "attack_detection_recall_mean",
            "benign_event_fpr_mean",
            "risk_utility_mean",
        ]
    ].copy()
    proposed = selected_results[
        [
            "split",
            "macro_f1",
            "attack_event_recall",
            "attack_detection_recall",
            "benign_event_fpr",
            "risk_utility",
        ]
    ].copy()
    proposed.insert(1, "model", "rs_srhd")
    proposed = proposed.rename(
        columns={
            "macro_f1": "macro_f1_mean",
            "attack_event_recall": "attack_event_recall_mean",
            "attack_detection_recall": "attack_detection_recall_mean",
            "benign_event_fpr": "benign_event_fpr_mean",
            "risk_utility": "risk_utility_mean",
        }
    )
    baseline_table = pd.concat([proposed, baseline_table], ignore_index=True)
    baseline_table.to_csv(output_dir / "main_baseline_table.csv", index=False)

    matched_summary = (
        matched_results.groupby("variant", as_index=False)
        .agg(
            macro_f1=("macro_f1", "mean"),
            exact_attack_event_recall=("attack_event_recall", "mean"),
            attack_detection_recall=("attack_detection_recall", "mean"),
            attack_precision=("attack_precision", "mean"),
            benign_event_fpr=("benign_event_fpr", "mean"),
        )
    )
    controls = pd.read_csv(matched_dir / "construction_control_results.csv")
    controls.to_csv(output_dir / "construction_controls.csv", index=False)
    matched_summary.to_csv(output_dir / "matched_feature_summary.csv", index=False)

    position = (
        selected_events.groupby(["split", "event_position"], as_index=False)
        .apply(lambda frame: pd.Series(event_metrics(frame.y_true.to_numpy(), frame.prediction.to_numpy())), include_groups=False)
        .reset_index(drop=True)
    )
    position.to_csv(output_dir / "selected_position_metrics.csv", index=False)

    trajectory_rows = []
    for split, frame in selected_events.groupby("split"):
        exact = frame.groupby("trajectory_index").apply(
            lambda group: bool(np.array_equal(group.y_true.to_numpy(), group.prediction.to_numpy())),
            include_groups=False,
        )
        attacked = frame.groupby("trajectory_index").y_true.apply(lambda value: bool((value > 0).any()))
        trajectory_rows.append(
            {
                "split": split,
                "exact_trajectory_accuracy": float(exact.mean()),
                "exact_attack_trajectory_recall": float(exact[attacked].mean()),
            }
        )
    trajectory = pd.DataFrame(trajectory_rows)
    trajectory.to_csv(output_dir / "selected_trajectory_metrics.csv", index=False)

    agent_rows = []
    for (split, agent), frame in selected_events.groupby(["split", "agent"]):
        agent_rows.append({"split": split, "agent": agent, "model": "rs_srhd", **event_metrics(frame.y_true.to_numpy(), frame.prediction.to_numpy())})

    baseline_events = pd.read_csv(baseline_dir / "fair_baseline_event_predictions.csv")
    map_frame = selected_events[["split", "event_index", "agent", "y_true"]].drop_duplicates()
    mapped = baseline_events.merge(map_frame, on=["split", "event_index"], suffixes=("", "_selected"), validate="many_to_one")
    if not np.array_equal(mapped.y_true.to_numpy(), mapped.y_true_selected.to_numpy()):
        raise AssertionError("Baseline events do not align with selected-pipeline events")
    for (split, agent, model, seed), frame in mapped[mapped.decoder.eq("sitd")].groupby(["split", "agent", "model", "seed"]):
        agent_rows.append({"split": split, "agent": agent, "model": model, "seed": seed, **event_metrics(frame.y_true.to_numpy(), frame.prediction.to_numpy())})
    agent = pd.DataFrame(agent_rows)
    agent.to_csv(output_dir / "agent_cell_metrics.csv", index=False)

    domain_rows = []
    for model in ["rs_srhd", "tfidf_lr", "frozen_minilm_mlp", "lightgbm", "random_forest"]:
        one = agent[agent.model.eq(model)]
        if model == "rs_srhd":
            cell = one
        else:
            cell = one.groupby(["split", "agent", "model"], as_index=False).mean(numeric_only=True)
        domain_rows.append(
            {
                "model": model,
                "domain_balanced_macro_f1": float(cell.macro_f1.mean()),
                "domain_balanced_exact_recall": float(cell.exact_attack_event_recall.mean()),
                "mean_benign_fpr": float(cell.benign_event_fpr.mean()),
                "maximum_cell_benign_fpr": float(cell.benign_event_fpr.max()),
            }
        )
    domain = pd.DataFrame(domain_rows)
    domain.to_csv(output_dir / "domain_balanced_summary.csv", index=False)

    selector_rep = pd.read_csv(selector_dir / "selector_batch_replicates.csv")
    selector_rows = []
    for scope, frame in [
        ("full_grid", selector_rep),
        ("low_prevalence_1_5pct", selector_rep[selector_rep.attack_trajectory_prevalence.le(0.05)]),
    ]:
        for method, group in frame.groupby("method"):
            selector_rows.append(
                {
                    "scope": scope,
                    "method": method,
                    "macro_f1": float(group.macro_f1.mean()),
                    "exact_attack_event_recall": float(group.exact_attack_event_recall.mean()),
                    "attack_detection_recall": float(group.attack_detection_recall.mean()),
                    "attack_precision": float(group.attack_precision.mean()),
                    "benign_event_fpr": float(group.benign_event_fpr.mean()),
                    "selection_regret": float(group.selection_regret.mean()),
                }
            )
    selector_summary = pd.DataFrame(selector_rows)
    selector_summary.to_csv(output_dir / "selector_summary.csv", index=False)

    calibration = pd.read_csv(calibration_dir / "calibration_performance.csv")
    calibration.to_csv(output_dir / "calibration_split_metrics.csv", index=False)
    calibration_mean = calibration.groupby("method", as_index=False).mean(numeric_only=True)
    calibration_mean.to_csv(output_dir / "calibration_mean_metrics.csv", index=False)

    routing = pd.read_csv(calibration_dir / "routing_summary.csv")
    routing.to_csv(output_dir / "routing_split_metrics.csv", index=False)
    routing_rows = []
    for policy, frame in routing.groupby("policy"):
        attacks = int(frame.attack_event_count.sum())
        events = int(frame.event_count.sum())
        benign = events - attacks
        blocked_attacks = int(round((frame.block_attack_recall * frame.attack_event_count).sum()))
        captured = int(round((frame.block_or_review_attack_capture * frame.attack_event_count).sum()))
        benign_blocks = int(round((frame.benign_block_rate * (frame.event_count - frame.attack_event_count)).sum()))
        reviewed = int(frame.review_event_budget.sum())
        routing_rows.append(
            {
                "policy": policy,
                "blocked_attacks": blocked_attacks,
                "reviewed_attacks": captured - blocked_attacks,
                "attack_appearances": attacks,
                "total_attack_capture": captured / attacks,
                "benign_blocks": benign_blocks,
                "benign_appearances": benign,
                "benign_block_rate": benign_blocks / benign,
                "reviewed_events": reviewed,
                "event_count": events,
                "review_burden": reviewed / events,
            }
        )
    routing_aggregate = pd.DataFrame(routing_rows)
    routing_aggregate.to_csv(output_dir / "routing_aggregate.csv", index=False)

    return {
        "baseline": baseline_table,
        "selected_events": selected_events,
        "position": position,
        "trajectory": trajectory,
        "agent": agent,
        "selector": pd.read_csv(selector_dir / "selector_batch_summary.csv"),
        "reliability": pd.read_csv(calibration_dir / "reliability_bins.csv"),
    }


def plot_baselines(data: pd.DataFrame, output_dir: Path) -> None:
    apply_style()
    order = ["rs_srhd", "tfidf_lr", "frozen_minilm_mlp", "sbert_lr", "lightgbm", "random_forest", "svc_rbf", "mlp", "lstm", "bigru", "cnn1d", "tcn", "gat"]
    labels = {"rs_srhd": "RS-SRHD", "tfidf_lr": "TF-IDF+LR", "frozen_minilm_mlp": "Frozen MiniLM+MLP", "sbert_lr": "SBERT+LR", "lightgbm": "LightGBM", "random_forest": "Random forest", "svc_rbf": "RBF-SVC", "mlp": "MLP", "lstm": "LSTM", "bigru": "BiGRU", "cnn1d": "1D-CNN", "tcn": "TCN", "gat": "GAT"}
    metrics = [("macro_f1_mean", "Macro-F1"), ("attack_event_recall_mean", "Exact attack-event recall"), ("benign_event_fpr_mean", "Benign-event FPR"), ("risk_utility_mean", "Risk utility")]
    y = np.arange(len(order))
    offsets = {"A": -0.18, "B": 0.0, "C": 0.18}
    markers = {"A": "o", "B": "s", "C": "^"}
    fig, axes = plt.subplots(2, 2, figsize=(9.2, 8.0), sharey=True, constrained_layout=True)
    for axis, (column, xlabel), panel in zip(axes.flat, metrics, ("(a)", "(b)", "(c)", "(d)")):
        axis.axhspan(-0.45, 0.45, color="#2A9D8F", alpha=0.10)
        for split in "ABC":
            one = data[data.split.eq(split)].set_index("model").reindex(order)
            axis.plot(one[column], y + offsets[split], linestyle="none", marker=markers[split], color=COLORS[split], markersize=5.8, label=f"Split {split}")
        axis.set_xlabel(xlabel)
        axis.set_yticks(y, [labels[name] for name in order])
        style_axis(axis, panel)
    axes[0, 0].invert_yaxis()
    axes[0, 0].legend(loc="lower right", fontsize=8)
    save(fig, output_dir, "final_baseline_comparison_round2")


def plot_transfer(position: pd.DataFrame, trajectory: pd.DataFrame, agent: pd.DataFrame, output_dir: Path) -> None:
    apply_style()
    fig, axes = plt.subplots(2, 2, figsize=(9.2, 6.8), constrained_layout=True)
    bars = axes[0, 0].bar(trajectory.split, trajectory.exact_trajectory_accuracy, color=[COLORS[s] for s in trajectory.split], edgecolor="black", linewidth=0.7)
    for bar, value in zip(bars, trajectory.exact_trajectory_accuracy):
        axes[0, 0].text(bar.get_x() + bar.get_width() / 2, value + 0.015, f"{value:.3f}", ha="center")
    axes[0, 0].set(xlabel="Holdout split", ylabel="Exact trajectory accuracy", ylim=(0, 0.9))
    for split in "ABC":
        one = position[position.split.eq(split)].sort_values("event_position")
        axes[0, 1].plot(one.event_position, one.macro_f1, marker="o", linewidth=1.8, color=COLORS[split], label=f"Split {split}")
        axes[1, 0].plot(one.event_position, one.exact_attack_event_recall, marker="s", linewidth=1.8, color=COLORS[split], label=f"Split {split}")
    axes[0, 1].set(xlabel="Injected-event position", ylabel="Macro-F1", xticks=[1, 2, 3, 4])
    axes[1, 0].set(xlabel="Injected-event position", ylabel="Exact attack-event recall", xticks=[1, 2, 3, 4])
    selected_agent = agent[agent.model.eq("rs_srhd")].copy()
    selected_agent["label"] = selected_agent.agent.str.replace("_agent", "", regex=False).str.replace("_", " ", regex=False)
    bars = axes[1, 1].bar(np.arange(len(selected_agent)), selected_agent.macro_f1, color=[COLORS[s] for s in selected_agent.split], edgecolor="black", linewidth=0.7)
    axes[1, 1].set_xticks(np.arange(len(selected_agent)), selected_agent.label, rotation=20, ha="right")
    axes[1, 1].set_ylabel("Agent-wise Macro-F1")
    for axis, panel in zip(axes.flat, ("(a)", "(b)", "(c)", "(d)")):
        style_axis(axis, panel)
    axes[0, 1].legend(fontsize=8, loc="lower right")
    save(fig, output_dir, "final_sr_transfer_summary_round2")


def plot_error(events: pd.DataFrame, output_dir: Path) -> None:
    apply_style()
    frame = events[events.split.eq("A")]
    cm = confusion_matrix(frame.y_true, frame.prediction, labels=[0, 1, 2])
    normalized = cm / cm.sum(axis=1, keepdims=True)
    precision, recall, score, _ = precision_recall_fscore_support(frame.y_true, frame.prediction, labels=[0, 1, 2], zero_division=0)
    fig, axes = plt.subplots(1, 2, figsize=(8.8, 3.8), constrained_layout=True)
    image = axes[0].imshow(normalized, cmap="viridis", vmin=0, vmax=1)
    for i in range(3):
        for j in range(3):
            axes[0].text(j, i, f"{cm[i, j]}\n({normalized[i, j]:.2f})", ha="center", va="center", color="white" if normalized[i, j] < 0.45 else "black")
    labels = ["Benign", "Stealthy", "Destructive"]
    axes[0].set(xticks=range(3), yticks=range(3), xticklabels=labels, yticklabels=labels, xlabel="Predicted class", ylabel="True class")
    x = np.arange(3)
    width = 0.23
    for values, offset, color, label in [(precision, -width, "#2A6F97", "Precision"), (recall, 0, "#D08C28", "Recall"), (score, width, "#2A9D8F", "F1")]:
        axes[1].bar(x + offset, values, width, color=color, edgecolor="black", linewidth=0.6, label=label)
    axes[1].set(xticks=x, xticklabels=labels, ylabel="Class-wise score", ylim=(0, 1.08))
    axes[1].legend(ncol=3, fontsize=8, loc="lower center", bbox_to_anchor=(0.5, 1.0))
    style_axis(axes[0], "(a)")
    style_axis(axes[1], "(b)")
    fig.colorbar(image, ax=axes[0], fraction=0.05, pad=0.03, label="Row proportion")
    save(fig, output_dir, "final_error_analysis_round2")


def plot_selector(summary: pd.DataFrame, output_dir: Path) -> None:
    apply_style()
    fig, axes = plt.subplots(2, 2, figsize=(8.4, 5.8), constrained_layout=True)
    prevalence = summary[summary.batch_trajectories.eq(800)].groupby(["attack_trajectory_prevalence", "method"], as_index=False).mean(numeric_only=True)
    batch = summary[np.isclose(summary.attack_trajectory_prevalence, 0.05)].groupby(["batch_trajectories", "method"], as_index=False).mean(numeric_only=True)
    labels = {"wasserstein": "Wasserstein", "validation_only": "Validation only", "fixed_ensemble": "Fixed ensemble"}
    markers = {"wasserstein": "^", "validation_only": "o", "fixed_ensemble": "s"}
    for method in labels:
        one = prevalence[prevalence.method.eq(method)].sort_values("attack_trajectory_prevalence")
        two = batch[batch.method.eq(method)].sort_values("batch_trajectories")
        kwargs = {"color": METHOD_COLORS[method], "marker": markers[method], "linewidth": 1.8, "markersize": 5.2, "label": labels[method]}
        axes[0, 0].plot(100 * one.attack_trajectory_prevalence, one.macro_f1, **kwargs)
        axes[0, 1].plot(100 * one.attack_trajectory_prevalence, one.exact_attack_event_recall, **kwargs)
        axes[1, 0].plot(two.batch_trajectories, two.macro_f1, **kwargs)
        axes[1, 1].plot(two.batch_trajectories, two.mean_selection_regret, **kwargs)
    axes[0, 0].set(xlabel="Attack-trajectory prevalence (%)", ylabel="Macro-F1")
    axes[0, 1].set(xlabel="Attack-trajectory prevalence (%)", ylabel="Exact attack-event recall")
    axes[1, 0].set(xlabel="Batch size (trajectories)", ylabel="Macro-F1")
    axes[1, 1].set(xlabel="Batch size (trajectories)", ylabel="Selection regret")
    axes[0, 0].legend(fontsize=8, loc="lower right")
    for axis, panel in zip(axes.flat, ("(a)", "(b)", "(c)", "(d)")):
        style_axis(axis, panel)
    save(fig, output_dir, "selector_robustness_round2")


def plot_reliability(bins: pd.DataFrame, output_dir: Path) -> None:
    apply_style()
    fig, axes = plt.subplots(1, 3, figsize=(8.8, 2.8), constrained_layout=True)
    for axis, split, panel in zip(axes, "ABC", ("(a)", "(b)", "(c)")):
        one = bins[(bins.split.eq(split)) & (bins["count"] > 0)]
        axis.plot([0, 1], [0, 1], linestyle="--", color="#777777", linewidth=0.9)
        yerr = np.vstack([one.attack_fraction - one.attack_fraction_ci_low, one.attack_fraction_ci_high - one.attack_fraction])
        axis.errorbar(one.mean_risk, one.attack_fraction, yerr=yerr, fmt="o", color=COLORS[split], capsize=2, markersize=4.5)
        axis.set(xlim=(-0.03, 1.03), ylim=(-0.03, 1.03), xlabel="Mean predicted attack risk", title=f"Split {split}")
        if split == "A":
            axis.set_ylabel("Observed attack fraction")
        style_axis(axis, panel)
    save(fig, output_dir, "binary_attack_reliability_round2")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    data = prepare_tables(args.repo_root, args.output_dir)
    plot_baselines(data["baseline"], args.output_dir)
    plot_transfer(data["position"], data["trajectory"], data["agent"], args.output_dir)
    plot_error(data["selected_events"], args.output_dir)
    plot_selector(data["selector"], args.output_dir)
    plot_reliability(data["reliability"], args.output_dir)
    print(f"Wrote manuscript assets to {args.output_dir}")


if __name__ == "__main__":
    main()
