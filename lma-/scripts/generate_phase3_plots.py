#!/usr/bin/env python3
"""
generate_phase3_plots.py

Generates publication-quality figures for Phase 3:
1. reasoning_accuracy_comparison.png: Pretrained vs Finetuned accuracy across categories.
2. reasoning_finetuning_curves.png: Train/Val loss and validation accuracy curves.
3. reasoning_attention_entropy_distance.png: Attention entropy and distance pre- vs post-finetune.
"""

import csv
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns

PROJECT_ROOT = Path(__file__).resolve().parent.parent
FIGURES_DIR = PROJECT_ROOT / "report" / "figures"
FIGURES_DIR.mkdir(parents=True, exist_ok=True)

sns.set_theme(style="whitegrid")
plt.rcParams.update({
    "font.size": 11,
    "axes.labelsize": 12,
    "axes.titlesize": 13,
    "xtick.labelsize": 10,
    "ytick.labelsize": 10,
    "legend.fontsize": 11,
    "figure.titlesize": 14,
})


def plot_reasoning_accuracy():
    summary_path = PROJECT_ROOT / "report" / "reasoning_comparison_summary.json"
    if not summary_path.exists():
        print(f"[!] {summary_path} not found. Skipping reasoning accuracy plot.")
        return

    with open(summary_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    categories = ["transitive_ordering", "numeric_comparison", "multihop_inequality", "OVERALL"]
    cat_labels = ["Transitive (3-Entity)", "Numeric Comparison", "Multi-Hop Chaining", "Overall Average"]

    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5), dpi=300, sharey=True)

    for idx, (lang, title) in enumerate([("hindi", "Model H (Hindi)"), ("assamese", "Model L (Assamese)")]):
        ax = axes[idx]
        if lang not in data:
            continue
        lang_data = data[lang]
        pre_accs = []
        ft_accs = []

        for c in categories[:-1]:
            pre_accs.append(lang_data["pretrained"]["categories"].get(c, {}).get("accuracy", 0.0))
            ft_accs.append(lang_data["finetuned"]["categories"].get(c, {}).get("accuracy", 0.0))
        # Overall
        pre_accs.append(lang_data["pretrained"].get("accuracy", 0.0))
        ft_accs.append(lang_data["finetuned"].get("accuracy", 0.0))

        x = np.arange(len(categories))
        width = 0.35

        rects1 = ax.bar(x - width/2, pre_accs, width, label="Pretrained (Zero-Shot)", color="#4575b4", alpha=0.9)
        rects2 = ax.bar(x + width/2, ft_accs, width, label="Reasoning Finetuned", color="#d73027", alpha=0.9)

        ax.set_title(title, fontweight="bold")
        ax.set_xticks(x)
        ax.set_xticklabels(cat_labels, rotation=20, ha="right")
        ax.set_ylim(0, 105)
        ax.set_ylabel("Exact Match Accuracy (%)" if idx == 0 else "")
        ax.legend(loc="upper left")

        # Annotate bars
        for rect in rects1:
            h = rect.get_height()
            ax.annotate(f"{h:.1f}%", xy=(rect.get_x() + rect.get_width() / 2, h),
                        xytext=(0, 3), textcoords="offset points", ha="center", va="bottom", fontsize=8)
        for rect in rects2:
            h = rect.get_height()
            ax.annotate(f"{h:.1f}%", xy=(rect.get_x() + rect.get_width() / 2, h),
                        xytext=(0, 3), textcoords="offset points", ha="center", va="bottom", fontsize=8, fontweight="bold")

    plt.suptitle("Reasoning Benchmark Performance: Pretrained vs. Finetuned", fontweight="bold", y=1.02)
    plt.tight_layout()
    out_path = FIGURES_DIR / "reasoning_accuracy_comparison.png"
    plt.savefig(out_path, bbox_inches="tight")
    plt.close()
    print(f"Saved: {out_path}")


def plot_finetuning_curves():
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5), dpi=300)

    for lang, color, label in [("hindi", "#2b83ba", "Model H (Hindi)"), ("assamese", "#fdae61", "Model L (Assamese)")]:
        log_file = PROJECT_ROOT / "models" / lang / "finetune_training_log.csv"
        if not log_file.exists():
            continue

        steps, t_loss, v_loss, v_acc = [], [], [], []
        with open(log_file, "r", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for row in reader:
                steps.append(int(row["step"]))
                t_loss.append(float(row["train_loss"]))
                v_loss.append(float(row["val_loss"]))
                v_acc.append(float(row["val_accuracy"]))

        if steps:
            ax1.plot(steps, v_loss, label=f"{label} Val Loss", color=color, linewidth=2)
            ax2.plot(steps, v_acc, label=f"{label} Val Acc", color=color, linewidth=2)

    ax1.set_title("Finetuning Validation Loss Trajectory", fontweight="bold")
    ax1.set_xlabel("Finetuning Steps")
    ax1.set_ylabel("Cross-Entropy Loss (nats)")
    ax1.legend()
    ax1.grid(True, linestyle="--", alpha=0.6)

    ax2.set_title("Validation Exact Match Accuracy (%)", fontweight="bold")
    ax2.set_xlabel("Finetuning Steps")
    ax2.set_ylabel("Accuracy (%)")
    ax2.legend()
    ax2.grid(True, linestyle="--", alpha=0.6)

    plt.tight_layout()
    out_path = FIGURES_DIR / "reasoning_finetuning_curves.png"
    plt.savefig(out_path, bbox_inches="tight")
    plt.close()
    print(f"Saved: {out_path}")


def plot_attention_metrics_comparison():
    summary_file = PROJECT_ROOT / "report" / "attention_reasoning_summary.json"
    if not summary_file.exists():
        return

    with open(summary_file, "r", encoding="utf-8") as f:
        data = json.load(f)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5), dpi=300)

    layers = list(range(8))

    for lang, marker, style in [("hindi", "o", "-"), ("assamese", "s", "--")]:
        if lang not in data:
            continue
        pre_ent = data[lang]["pretrained"]["entropy_per_layer"]
        ft_ent = data[lang]["finetuned"]["entropy_per_layer"]
        pre_dist = data[lang]["pretrained"]["distance_per_layer"]
        ft_dist = data[lang]["finetuned"]["distance_per_layer"]

        ax1.plot(layers, pre_ent, marker=marker, linestyle=style, label=f"{lang.capitalize()} (Pretrained)", alpha=0.7)
        ax1.plot(layers, ft_ent, marker=marker, linestyle=style, label=f"{lang.capitalize()} (Finetuned)", linewidth=2.2)

        ax2.plot(layers, pre_dist, marker=marker, linestyle=style, label=f"{lang.capitalize()} (Pretrained)", alpha=0.7)
        ax2.plot(layers, ft_dist, marker=marker, linestyle=style, label=f"{lang.capitalize()} (Finetuned)", linewidth=2.2)

    ax1.set_title("Mean Attention Entropy Across Layers", fontweight="bold")
    ax1.set_xlabel("Transformer Layer Index (0 = Early, 7 = Output)")
    ax1.set_ylabel("Shannon Entropy (nats)")
    ax1.legend()
    ax1.grid(True, linestyle="--", alpha=0.6)

    ax2.set_title("Mean Attention Distance Across Layers", fontweight="bold")
    ax2.set_xlabel("Transformer Layer Index (0 = Early, 7 = Output)")
    ax2.set_ylabel("Mean Distance (tokens backward)")
    ax2.legend()
    ax2.grid(True, linestyle="--", alpha=0.6)

    plt.tight_layout()
    out_path = FIGURES_DIR / "reasoning_attention_entropy_distance.png"
    plt.savefig(out_path, bbox_inches="tight")
    plt.close()
    print(f"Saved: {out_path}")


def main():
    plot_reasoning_accuracy()
    plot_finetuning_curves()
    plot_attention_metrics_comparison()
    print("[SUCCESS] All Phase 3 publication plots generated!")


if __name__ == "__main__":
    main()
