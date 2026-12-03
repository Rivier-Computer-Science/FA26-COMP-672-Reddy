import json
import os
import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = PROJECT_ROOT / "data" / "processed"

DISTILBERT_DIR = PROJECT_ROOT / "outputs" / "distilbert"
BASELINE_METRICS_PATH =  PROJECT_ROOT /"outputs" / "baseline" /"metrics_baseline.json"
FIG_DIR =  PROJECT_ROOT / "outputs" / "figures"
TARGET_NAMES = ["Joy", "Anger", "Sadness", "Fear", "Neutral"]


def plot_training_curves(train_summary: dict) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8), dpi=300)
    colors = {"frozen": "#1f77b4", "top2": "#d62728"}
    labels = {"frozen": "Frozen DistilBERT", "top2": "Top-2 Unfrozen DistilBERT"}

    for mode in ["frozen", "top2"]:
        runs = [r for r in train_summary["individual_runs"] if r["mode"] == mode]
        epochs = [h["epoch"] for h in runs[0]["history"]]

        val_losses = np.array([[h["val_loss"] for h in r["history"]] for r in runs])
        val_f1s = np.array([[h["val_macro_f1"] for h in r["history"]] for r in runs])

        # Left subplot (axes[0]): Validation Loss
        mean_loss, std_loss = val_losses.mean(axis=0), val_losses.std(axis=0)
        axes[0].plot(epochs, mean_loss, marker="o", color=colors[mode], label=labels[mode])
        axes[0].fill_between(epochs, mean_loss - std_loss, mean_loss + std_loss, color=colors[mode], alpha=0.15)

        # Right subplot (axes[1]): Validation Macro F1
        mean_f1, std_f1 = val_f1s.mean(axis=0), val_f1s.std(axis=0)
        axes[1].plot(epochs, mean_f1, marker="s", color=colors[mode], label=labels[mode])
        axes[1].fill_between(epochs, mean_f1 - std_f1, mean_f1 + std_f1, color=colors[mode], alpha=0.15)

    axes[0].set_title("Validation Cross-Entropy Loss (Mean ± 1 SD)")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Weighted Cross-Entropy Loss")
    axes[0].set_xticks(epochs)
    axes[0].grid(True, linestyle="--", alpha=0.4)
    axes[0].legend()

    axes[1].set_title("Validation Macro F1 Progression (Mean ± 1 SD)")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Macro F1-Score")
    axes[1].set_xticks(epochs)
    axes[1].grid(True, linestyle="--", alpha=0.4)
    axes[1].legend()

    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "fig1_training_curves.png"))
    plt.close()



def plot_model_comparison(baseline_metrics: dict, eval_summary: dict) -> None:
    models = ["TF-IDF +\nLogReg (Baseline)", "Frozen\nDistilBERT", "Top-2 Unfrozen\nDistilBERT"]
    means = [
        baseline_metrics["test_macro_f1"],
        eval_summary["models"]["frozen"]["test_macro_f1_mean"],
        eval_summary["models"]["top2"]["test_macro_f1_mean"],
    ]
    stds = [
        0.0,
        eval_summary["models"]["frozen"]["test_macro_f1_std"],
        eval_summary["models"]["top2"]["test_macro_f1_std"],
    ]
    bar_colors = ["#7f7f7f", "#1f77b4", "#2ca02c"]

    fig, ax = plt.subplots(figsize=(7.5, 4.8), dpi=300)
    bars = ax.bar(models, means, yerr=stds, capsize=6, color=bar_colors, width=0.52, edgecolor="black")

    for bar, mean, std in zip(bars, means, stds):
        label_txt = f"{mean:.4f}" if std == 0 else f"{mean:.4f}\n(±{std:.4f})"
        ax.text(
            bar.get_x() + bar.get_width() / 2.0,
            bar.get_height() + std + 0.015,
            label_txt,
            ha="center",
            va="bottom",
            fontsize=9.5,
            fontweight="bold",
        )

    ax.set_ylim(0, 0.82)
    ax.set_ylabel("Held-Out Test Macro F1-Score")
    ax.set_title("Held-Out Test Macro F1 Comparison (n = 3,127 Comments)")
    ax.grid(axis="y", linestyle="--", alpha=0.4)

    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "fig2_model_comparison.png"))
    plt.close()


def plot_confusion_matrices(eval_summary: dict) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(13.2, 5.4), dpi=300)
    configs = [
        ("frozen", "Frozen DistilBERT (Seed 42)"),
        ("top2", "Top-2 Unfrozen DistilBERT (Seed 42)"),
    ]

    for idx, (ax, (mode, title)) in enumerate(zip(axes, configs)):
        cm = np.array(eval_summary["models"][mode]["seed42_confusion_matrix"], dtype=float)
        cm_norm = cm / cm.sum(axis=1, keepdims=True)

        im = ax.imshow(cm_norm, cmap="Blues", vmin=0.0, vmax=1.0)
        ax.set_title(title, fontsize=11.5, fontweight="bold", pad=10)
        ax.set_xticks(range(len(TARGET_NAMES)))
        ax.set_yticks(range(len(TARGET_NAMES)))
        ax.set_xticklabels(TARGET_NAMES, rotation=30, ha="right", fontsize=9.5)
        ax.set_yticklabels(TARGET_NAMES, fontsize=9.5)
        ax.set_xlabel("Predicted Label", fontsize=10.5, fontweight="bold", labelpad=6)
        if idx == 0:
            ax.set_ylabel("True Ground-Truth Label", fontsize=10.5, fontweight="bold", labelpad=8)

        for i in range(len(TARGET_NAMES)):
            for j in range(len(TARGET_NAMES)):
                pct = cm_norm[i, j] * 100
                cnt = int(cm[i, j])
                txt_color = "white" if cm_norm[i, j] > 0.55 else "black"
                ax.text(
                    j, i, f"{pct:.1f}%\n({cnt})",
                    ha="center", va="center", color=txt_color, fontsize=8.5
                )

    plt.subplots_adjust(left=0.09, right=0.88, top=0.90, bottom=0.18, wspace=0.24)
    cbar_ax = fig.add_axes([0.90, 0.18, 0.02, 0.72])
    cbar = fig.colorbar(im, cax=cbar_ax)
    cbar.set_label("Row-Normalized Recall", fontsize=10, fontweight="bold")

    plt.savefig(os.path.join(FIG_DIR, "fig3_confusion_matrices.png"), dpi=300, bbox_inches="tight")
    plt.close()

def main():
    os.makedirs(FIG_DIR, exist_ok=True)
    with open(os.path.join(DISTILBERT_DIR, "training_summary.json"), "r") as f:
        train_summary = json.load(f)
    with open(os.path.join(DISTILBERT_DIR, "test_evaluation_summary.json"), "r") as f:
        eval_summary = json.load(f)
    with open(BASELINE_METRICS_PATH, "r") as f:
        baseline_metrics = json.load(f)

    plot_training_curves(train_summary)
    plot_model_comparison(baseline_metrics, eval_summary)
    plot_confusion_matrices(eval_summary)
    print(f"Saved 3 report figures to {FIG_DIR}/")


if __name__ == "__main__":
    main()