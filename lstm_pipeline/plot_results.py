"""
Publication-quality figures for the Experiments & Evaluation section.

Generates:
  1. Training convergence curve (loss vs epoch)
  2. Macro ROC curve (from saved predictions)
  3. Macro Precision-Recall curve
  4. Confusion matrix (normalised %)
  5. Per-recipe F1 / Recall heatmap (the zero-day breakdown)
  6. Per-attack-type grouped bar chart (Precision / Recall / F1)

All figures saved to  lstm_pipeline/plots/paper/
Run from the lstm_pipeline/ directory:
    python3 plot_results.py
"""

import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import seaborn as sns
from sklearn.metrics import (
    roc_curve, auc, precision_recall_curve, average_precision_score,
    confusion_matrix,
)
import torch

try:
    from .dataset import get_dataloaders
    from .model import FDIModel
except ImportError:
    from dataset import get_dataloaders
    from model import FDIModel

# ── Paths ──────────────────────────────────────────────────────────────────────
PLOTS_DIR   = "plots/paper"
MODELS_DIR  = "models"
HISTORY_CSV = os.path.join(MODELS_DIR, "training_history.csv")
RECIPE_CSV  = "plots/per_recipe_metrics.csv"
CSV_PATH    = os.path.abspath("output/ids_dataset_30days.csv")
WINDOW_SIZE = 10
BATCH_SIZE  = 256

os.makedirs(PLOTS_DIR, exist_ok=True)

# ── Style ──────────────────────────────────────────────────────────────────────
PALETTE = {
    "economic":        "#e07b39",
    "line_overload":   "#4c78a8",
    "voltage_collapse":"#72b7b2",
    "none":            "#aaaaaa",
}

plt.rcParams.update({
    "font.family":      "DejaVu Sans",
    "font.size":        11,
    "axes.titlesize":   13,
    "axes.labelsize":   11,
    "legend.fontsize":  10,
    "xtick.labelsize":  9,
    "ytick.labelsize":  9,
    "figure.dpi":       150,
    "savefig.dpi":      300,
    "savefig.bbox":     "tight",
})


# ══════════════════════════════════════════════════════════════════════════════
# 1. Training Convergence
# ══════════════════════════════════════════════════════════════════════════════
def plot_training_curve():
    df = pd.read_csv(HISTORY_CSV)
    fig, ax = plt.subplots(figsize=(6, 3.8))

    ax.plot(df["epoch"], df["train_loss"], label="Train Loss",
            color="#4c78a8", linewidth=2, marker="o", markersize=4)
    ax.plot(df["epoch"], df["val_loss"],   label="Val Loss",
            color="#e07b39", linewidth=2, linestyle="--", marker="s", markersize=4)

    # Mark best epoch (min val_loss)
    best_ep = df.loc[df["val_loss"].idxmin(), "epoch"]
    best_vl = df["val_loss"].min()
    ax.axvline(best_ep, color="green", linestyle=":", linewidth=1.5,
               label=f"Best model (Epoch {int(best_ep)})")
    ax.annotate(f"  Val={best_vl:.2e}", xy=(best_ep, best_vl),
                fontsize=9, color="green")

    ax.set_yscale("log")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("BCE Loss (log scale)")
    ax.set_title("Training Convergence")
    ax.legend()
    ax.xaxis.set_major_locator(mticker.MaxNLocator(integer=True))
    ax.grid(True, which="both", linestyle="--", alpha=0.4)
    fig.tight_layout()
    out = os.path.join(PLOTS_DIR, "training_convergence.pdf")
    fig.savefig(out)
    fig.savefig(out.replace(".pdf", ".png"))
    print(f"  [1] Training convergence → {out}")
    plt.close(fig)


# ══════════════════════════════════════════════════════════════════════════════
# Helper: load model + collect raw predictions on the test split
# ══════════════════════════════════════════════════════════════════════════════
def load_predictions():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    _, _, test_loader, num_features, data_info = get_dataloaders(
        csv_path=CSV_PATH,
        window_size=WINDOW_SIZE,
        batch_size=BATCH_SIZE,
        save_dir=MODELS_DIR,
        label_strategy="fraction",
        label_threshold=0.5,
        split_mode="zone",
        split_seed=42,
        test_size=0.15,
        val_size=0.15,
        drop_features="bdd_residual,load_pct",
        return_meta=True,
    )
    model = FDIModel(input_size=num_features).to(device)
    model.load_state_dict(
        torch.load(os.path.join(MODELS_DIR, "best_lstm.pth"),
                   map_location=device, weights_only=True)
    )
    model.eval()

    all_scores, all_labels = [], []
    with torch.no_grad():
        for batch in test_loader:
            X_batch, y_batch = batch[0], batch[1]
            scores = model(X_batch.to(device)).cpu().numpy().reshape(-1)
            labels = y_batch.numpy().reshape(-1)
            all_scores.extend(scores.tolist())
            all_labels.extend(labels.tolist())

    return np.asarray(all_labels, dtype=int), np.asarray(all_scores, dtype=float)


# ══════════════════════════════════════════════════════════════════════════════
# 2. ROC Curve
# ══════════════════════════════════════════════════════════════════════════════
def plot_roc(labels, scores):
    fpr, tpr, _ = roc_curve(labels, scores)
    roc_auc = auc(fpr, tpr)

    fig, ax = plt.subplots(figsize=(5, 4.5))
    ax.plot(fpr, tpr, color="#4c78a8", linewidth=2.5,
            label=f"LSTM  (AUC = {roc_auc:.4f})")
    ax.plot([0, 1], [0, 1], "k--", linewidth=1, label="Random classifier")
    ax.fill_between(fpr, tpr, alpha=0.08, color="#4c78a8")
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title("Receiver Operating Characteristic (Zero-Day Test)")
    ax.legend(loc="lower right")
    ax.grid(True, linestyle="--", alpha=0.4)
    fig.tight_layout()
    out = os.path.join(PLOTS_DIR, "roc_curve.pdf")
    fig.savefig(out);  fig.savefig(out.replace(".pdf", ".png"))
    print(f"  [2] ROC curve → {out}")
    plt.close(fig)


# ══════════════════════════════════════════════════════════════════════════════
# 3. Precision-Recall Curve
# ══════════════════════════════════════════════════════════════════════════════
def plot_pr(labels, scores):
    prec, rec, _ = precision_recall_curve(labels, scores)
    pr_auc = average_precision_score(labels, scores)
    baseline = labels.mean()

    fig, ax = plt.subplots(figsize=(5, 4.5))
    ax.plot(rec, prec, color="#e07b39", linewidth=2.5,
            label=f"LSTM  (AP = {pr_auc:.4f})")
    ax.axhline(baseline, color="grey", linestyle="--", linewidth=1,
               label=f"No-skill baseline ({baseline:.2f})")
    ax.fill_between(rec, prec, alpha=0.08, color="#e07b39")
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_title("Precision-Recall Curve (Zero-Day Test)")
    ax.legend(loc="lower left")
    ax.set_xlim([0, 1]);  ax.set_ylim([0, 1.02])
    ax.grid(True, linestyle="--", alpha=0.4)
    fig.tight_layout()
    out = os.path.join(PLOTS_DIR, "pr_curve.pdf")
    fig.savefig(out);  fig.savefig(out.replace(".pdf", ".png"))
    print(f"  [3] PR curve → {out}")
    plt.close(fig)


# ══════════════════════════════════════════════════════════════════════════════
# 4. Normalised Confusion Matrix
# ══════════════════════════════════════════════════════════════════════════════
def plot_confusion(labels, scores, threshold=0.5):
    pred = (scores >= threshold).astype(int)
    cm = confusion_matrix(labels, pred)
    cm_norm = cm.astype(float) / cm.sum(axis=1, keepdims=True) * 100

    fig, ax = plt.subplots(figsize=(4.5, 3.8))
    sns.heatmap(cm_norm, annot=True, fmt=".1f", cmap="Blues", ax=ax,
                xticklabels=["Normal", "Attack"],
                yticklabels=["Normal", "Attack"],
                cbar_kws={"label": "% of true class"},
                linewidths=0.5, linecolor="white")
    # Add raw counts as secondary annotation
    for i in range(2):
        for j in range(2):
            ax.text(j + 0.5, i + 0.72, f"(n={cm[i,j]:,})",
                    ha="center", va="center", fontsize=8, color="dimgray")
    ax.set_xlabel("Predicted label")
    ax.set_ylabel("True label")
    ax.set_title("Confusion Matrix — Normalised (%)")
    fig.tight_layout()
    out = os.path.join(PLOTS_DIR, "confusion_matrix.pdf")
    fig.savefig(out);  fig.savefig(out.replace(".pdf", ".png"))
    print(f"  [4] Confusion matrix → {out}")
    plt.close(fig)


# ══════════════════════════════════════════════════════════════════════════════
# 5. Per-Recipe Heatmap (the zero-day breakdown)
# ══════════════════════════════════════════════════════════════════════════════
def plot_recipe_heatmap():
    df = pd.read_csv(RECIPE_CSV)
    # Drop clean row (no attack metrics)
    df = df[df["attack_type"] != "none"].copy()
    df[["precision","recall","f1","roc_auc","pr_auc"]] = \
        df[["precision","recall","f1","roc_auc","pr_auc"]].apply(pd.to_numeric, errors="coerce")

    # Build a short display label
    df["label"] = df["recipe_id"].str[:20] + "\n(" + df["attack_type"].str[:4] + ")"
    df = df.sort_values(["attack_type", "recall"])

    metrics = ["precision", "recall", "f1", "roc_auc", "pr_auc"]
    metric_labels = ["Precision", "Recall", "F1", "ROC\nAUC", "PR\nAUC"]
    heat_data = df[metrics].values.T          # shape (5, n_recipes)

    fig, ax = plt.subplots(figsize=(max(7, len(df) * 1.1), 3.5))
    im = ax.imshow(heat_data, aspect="auto", cmap="RdYlGn", vmin=0.6, vmax=1.0)

    ax.set_xticks(range(len(df)));  ax.set_xticklabels(df["label"].tolist(), fontsize=8)
    ax.set_yticks(range(len(metrics)));  ax.set_yticklabels(metric_labels)
    ax.set_title("Detection Performance on Unseen Zero-Day Attack Recipes")

    # Annotate cells
    for i, met in enumerate(metrics):
        for j, val in enumerate(df[met]):
            color = "black" if 0.65 < val < 0.95 else "white"
            ax.text(j, i, f"{val:.3f}", ha="center", va="center",
                    fontsize=8, color=color, fontweight="bold")

    # Colour code x-labels by attack type
    for tick, (_, row) in zip(ax.get_xticklabels(), df.iterrows()):
        tick.set_color(PALETTE.get(row["attack_type"], "black"))

    cbar = fig.colorbar(im, ax=ax, fraction=0.03, pad=0.02)
    cbar.set_label("Score")

    # Add legend for attack type colours
    from matplotlib.patches import Patch
    handles = [Patch(facecolor=PALETTE[k], label=k.replace("_", " ").title())
               for k in ["economic", "line_overload", "voltage_collapse"]]
    ax.legend(handles=handles, loc="lower left", bbox_to_anchor=(0, -0.42),
              ncol=3, fontsize=9, frameon=True)

    fig.tight_layout()
    out = os.path.join(PLOTS_DIR, "per_recipe_heatmap.pdf")
    fig.savefig(out);  fig.savefig(out.replace(".pdf", ".png"))
    print(f"  [5] Per-recipe heatmap → {out}")
    plt.close(fig)


# ══════════════════════════════════════════════════════════════════════════════
# 6. Per-Attack-Type Grouped Bar Chart
# ══════════════════════════════════════════════════════════════════════════════
def plot_attack_type_bars():
    df = pd.read_csv(RECIPE_CSV)
    df = df[df["attack_type"] != "none"].copy()
    df[["precision","recall","f1"]] = \
        df[["precision","recall","f1"]].apply(pd.to_numeric, errors="coerce")

    grouped = df.groupby("attack_type")[["precision","recall","f1"]].mean().reset_index()
    grouped = grouped.sort_values("f1", ascending=False)

    x = np.arange(len(grouped))
    width = 0.25
    metrics = ["precision", "recall", "f1"]
    colors  = ["#4c78a8", "#72b7b2", "#e07b39"]
    labels  = ["Precision", "Recall", "F1"]

    fig, ax = plt.subplots(figsize=(6.5, 4))
    for k, (met, col, lab) in enumerate(zip(metrics, colors, labels)):
        bars = ax.bar(x + k * width, grouped[met], width, label=lab,
                      color=col, edgecolor="white", linewidth=0.6)
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 0.005,
                    f"{h:.3f}", ha="center", va="bottom", fontsize=8)

    ax.set_xticks(x + width)
    ax.set_xticklabels([t.replace("_", "\n") for t in grouped["attack_type"]])
    ax.set_ylabel("Score")
    ax.set_ylim([0.5, 1.08])
    ax.set_title("Mean Precision / Recall / F1 by Attack Objective\n(Averaged over Zero-Day Test Recipes)")
    ax.legend(loc="lower right")
    ax.grid(True, axis="y", linestyle="--", alpha=0.4)
    ax.spines["top"].set_visible(False);  ax.spines["right"].set_visible(False)
    fig.tight_layout()
    out = os.path.join(PLOTS_DIR, "attack_type_bars.pdf")
    fig.savefig(out);  fig.savefig(out.replace(".pdf", ".png"))
    print(f"  [6] Attack-type bar chart → {out}")
    plt.close(fig)


# ══════════════════════════════════════════════════════════════════════════════
# Main
# ══════════════════════════════════════════════════════════════════════════════
if __name__ == "__main__":
    print("Generating publication figures …\n")

    print("[1/6] Training convergence …")
    plot_training_curve()

    print("[2-4] Loading model predictions (this may take ~2 min) …")
    labels, scores = load_predictions()

    plot_roc(labels, scores)
    plot_pr(labels, scores)
    plot_confusion(labels, scores)

    print("[5/6] Per-recipe heatmap …")
    plot_recipe_heatmap()

    print("[6/6] Attack-type grouped bars …")
    plot_attack_type_bars()

    print(f"\nDone! All figures saved to {PLOTS_DIR}/")
