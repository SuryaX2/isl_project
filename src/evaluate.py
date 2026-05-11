import argparse
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # no display needed
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import seaborn as sns
import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    matthews_corrcoef,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
    auc,
)
from sklearn.preprocessing import label_binarize

sys.path.insert(0, str(Path(__file__).parent))
from dataset import get_loaders, VAL_NOISE_STD
from model import build_model

# ── Clean Light Theme ─────────────────────────────────────────────────────────
plt.rcParams.update(
    {
        "figure.dpi": 200,
        "figure.facecolor": "#ffffff",
        "axes.facecolor": "#f8f9fa",
        "axes.edgecolor": "#dee2e6",
        "axes.labelcolor": "#212529",
        "axes.titlecolor": "#212529",
        "xtick.color": "#495057",
        "ytick.color": "#495057",
        "text.color": "#212529",
        "grid.color": "#e9ecef",
        "grid.linestyle": "-",
        "grid.alpha": 0.8,
        "font.family": "sans-serif",
    }
)

ACCENT = "#0d6efd"  # Clean Blue
GREEN = "#198754"  # Clean Green
RED = "#dc3545"  # Clean Red
YELLOW = "#ffc107"
PURPLE = "#6f42c1"
ORANGE = "#fd7e14"


# ── CLI ───────────────────────────────────────────────────────────────────────
def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="saved_models/best_model.pth")
    p.add_argument("--data_root", default="data/ISL_Keypoints")
    p.add_argument("--results_dir", default="results")
    p.add_argument("--batch_size", type=int, default=128)
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--top_confusions", type=int, default=15)
    return p.parse_args()


# ── Inference pass ────────────────────────────────────────────────────────────
@torch.no_grad()
def run_inference(model, loader, device):
    model.eval()
    all_labels, all_preds, all_probs = [], [], []

    for clips, labels in loader:
        clips = clips.to(device)
        logits = model(clips)
        probs = F.softmax(logits, dim=1).cpu().numpy()
        preds = probs.argmax(axis=1)

        all_labels.extend(labels.numpy())
        all_preds.extend(preds)
        all_probs.append(probs)

    return (
        np.array(all_labels),
        np.array(all_preds),
        np.vstack(all_probs),
    )


# ── 1. Confusion matrix (Seaborn Gridded Heatmap) ─────────────────────────────
def plot_confusion_matrix(y_true, y_pred, classes, out_path):
    cm = confusion_matrix(y_true, y_pred, labels=range(len(classes)))
    cm_norm = cm.astype(float) / (cm.sum(axis=1, keepdims=True) + 1e-6)

    n = len(classes)
    fig_size = max(16, n * 0.55)
    fig, ax = plt.subplots(figsize=(fig_size, fig_size * 0.85))

    annot_labels = np.asarray(
        [["0" if v == 0 else f"{v:.2f}" for v in row] for row in cm_norm]
    )

    sns.heatmap(
        cm_norm,
        annot=annot_labels,
        fmt="",
        cmap="Blues",
        linewidths=0.5,
        linecolor="#dee2e6",
        xticklabels=classes,
        yticklabels=classes,
        vmin=-0.15,
        vmax=1,
        cbar_kws={"label": "Recall (row-normalised)"},
        ax=ax,
    )

    ax.set_xlabel("Predicted Label", labelpad=15, fontweight="bold", fontsize=14)
    ax.set_ylabel("True Label", labelpad=15, fontweight="bold", fontsize=14)
    ax.set_title("ISL Model Confusion Matrix", pad=20, fontsize=18, fontweight="bold")

    ax.set_xticklabels(ax.get_xticklabels(), rotation=45, ha="right", fontsize=10)
    ax.set_yticklabels(ax.get_yticklabels(), rotation=0, fontsize=10)

    plt.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    print(f"  ✓ confusion_matrix.png (Fully gridded)")


# ── 2. Per-class metrics ─────────────────────────────────────────────────────
def plot_per_class_metrics(y_true, y_pred, classes, out_path):
    prec = precision_score(
        y_true, y_pred, labels=range(len(classes)), average=None, zero_division=0
    )
    rec = recall_score(
        y_true, y_pred, labels=range(len(classes)), average=None, zero_division=0
    )
    f1 = f1_score(
        y_true, y_pred, labels=range(len(classes)), average=None, zero_division=0
    )

    n = len(classes)
    x = np.arange(n)
    w = 0.26

    fig, ax = plt.subplots(figsize=(max(16, n * 0.55), 6))
    ax.bar(x - w, prec, w, label="Precision", color=ACCENT, alpha=0.9)
    ax.bar(x, rec, w, label="Recall", color=GREEN, alpha=0.9)
    ax.bar(x + w, f1, w, label="F1 Score", color=ORANGE, alpha=0.9)

    ax.set_xticks(x)
    ax.set_xticklabels(classes, rotation=0, fontsize=10)
    ax.set_ylim(0, 1.08)
    ax.set_ylabel("Score", fontweight="bold")
    ax.set_title(
        "Per-Class Precision, Recall, and F1-Score",
        fontsize=16,
        pad=12,
        fontweight="bold",
    )
    ax.legend(loc="lower right", facecolor="white", framealpha=1)
    ax.yaxis.set_major_formatter(mticker.PercentFormatter(xmax=1))
    ax.grid(axis="y")

    plt.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    print(f"  ✓ per_class_metrics.png")


# ── 3. ROC curves (Grid View per Class) ───────────────────────────────────────
def plot_roc_curves(y_true, y_probs, classes, out_path):
    n = len(classes)
    y_bin = label_binarize(y_true, classes=range(n))

    cols = 6
    rows = (n + cols - 1) // cols
    fig, axes = plt.subplots(
        rows, cols, figsize=(cols * 3.2, rows * 2.8), facecolor="#ffffff"
    )

    axes_flat = axes.flatten()
    auc_scores = []

    for i, cls_name in enumerate(classes):
        ax = axes_flat[i]
        ax.set_facecolor("#f8f9fa")

        if y_bin[:, i].sum() == 0:
            ax.set_title(cls_name, fontsize=10, fontweight="bold")
            auc_scores.append(float("nan"))
            continue

        fpr, tpr, _ = roc_curve(y_bin[:, i], y_probs[:, i])
        try:
            auc_val = roc_auc_score(y_bin[:, i], y_probs[:, i])
        except Exception:
            auc_val = float("nan")
        auc_scores.append(auc_val)

        ax.plot(fpr, tpr, color=ACCENT, lw=2, label=f"AUC={auc_val:.2f}")
        ax.plot([0, 1], [0, 1], color="#adb5bd", lw=1.5, linestyle="--")
        ax.set_title(
            f"Class: {cls_name}", fontsize=10, fontweight="bold", color="#212529"
        )
        ax.legend(fontsize=8, loc="lower right", facecolor="white", framealpha=1)
        ax.set_xticks([0.0, 0.5, 1.0])
        ax.set_yticks([0.0, 0.5, 1.0])
        ax.tick_params(labelsize=8)

        for spine in ax.spines.values():
            spine.set_edgecolor("#dee2e6")
        ax.grid(True, linestyle="--", alpha=0.6)

    # Hide unused subplots
    for j in range(n, len(axes_flat)):
        axes_flat[j].set_visible(False)

    fig.suptitle(
        "ROC Curves — One-vs-Rest per Class",
        fontsize=16,
        fontweight="bold",
        color="#212529",
        y=1.02,
    )
    plt.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    print(f"  ✓ roc_curves.png (Grid View)")

    return auc_scores


# ── 4. Confidence distribution ────────────────────────────────────────────────
def plot_confidence_distribution(y_true, y_pred, y_probs, out_path):
    max_conf = y_probs.max(axis=1)
    correct = y_true == y_pred

    fig, ax = plt.subplots(figsize=(10, 5))
    bins = np.linspace(0, 1, 41)

    ax.hist(
        max_conf[correct],
        bins=bins,
        color=GREEN,
        alpha=0.8,
        label=f"Correct Predictions (n={correct.sum()})",
        density=True,
        edgecolor="white",
    )
    ax.hist(
        max_conf[~correct],
        bins=bins,
        color=RED,
        alpha=0.8,
        label=f"Incorrect Predictions (n={(~correct).sum()})",
        density=True,
        edgecolor="white",
    )

    ax.axvline(
        0.70,
        color="black",
        lw=2,
        linestyle="--",
        label="App Inference Threshold (0.70)",
    )
    ax.set_xlabel("Model Confidence (Max Softmax Probability)", fontweight="bold")
    ax.set_ylabel("Density", fontweight="bold")
    ax.set_title(
        "Confidence Distribution: Correct vs Incorrect Predictions",
        fontsize=14,
        fontweight="bold",
        pad=12,
    )
    ax.legend(facecolor="white", framealpha=1)
    ax.grid(axis="y")

    plt.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    print(f"  ✓ confidence_distribution.png")


# ── 5. Top confused pairs ─────────────────────────────────────────────────────
def plot_top_confusions(y_true, y_pred, classes, top_n, out_path):
    cm = confusion_matrix(y_true, y_pred, labels=range(len(classes)))
    np.fill_diagonal(cm, 0)

    pairs = []
    for i in range(len(classes)):
        for j in range(len(classes)):
            if cm[i, j] > 0:
                pairs.append((cm[i, j], classes[i], classes[j]))

    pairs.sort(reverse=True)
    pairs = pairs[:top_n]

    if not pairs:
        print("  · No confusions found — skipping top_confusions.png")
        return

    counts = [p[0] for p in pairs]
    labels = [f"{p[1]} (True) → {p[2]} (Pred)" for p in pairs]

    fig, ax = plt.subplots(figsize=(10, max(5, len(pairs) * 0.4)))
    bars = ax.barh(range(len(pairs)), counts, color=ACCENT, alpha=0.9)
    ax.set_yticks(range(len(pairs)))
    ax.set_yticklabels(labels, fontsize=10)
    ax.invert_yaxis()
    ax.set_xlabel("Misclassification Count", fontweight="bold")
    ax.set_title(
        f"Top {top_n} Most Confused Class Pairs", fontsize=14, fontweight="bold", pad=12
    )
    ax.bar_label(bars, padding=4, fontsize=10, color="black")
    ax.grid(axis="x")

    plt.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    print(f"  ✓ top_confusions.png")


# ── 6. Training curves ────────────────────────────────────────────────────────
def plot_training_curves(history_path: Path, out_path: Path):
    if not history_path.exists():
        print(f"  · No training_history.json found — skipping training_curves.png")
        return

    with open(history_path) as f:
        h = json.load(f)

    epochs = h["epoch"]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

    ax1.plot(epochs, h["train_loss"], color=ACCENT, lw=2.5, label="Train Loss")
    ax1.plot(
        epochs, h["val_loss"], color=ORANGE, lw=2.5, label="Val Loss", linestyle="--"
    )
    ax1.set_xlabel("Epoch", fontweight="bold")
    ax1.set_ylabel("Loss", fontweight="bold")
    ax1.set_title("Loss Curves", fontsize=14, fontweight="bold")
    ax1.legend()
    ax1.grid()

    ax2.plot(epochs, h["train_acc"], color=GREEN, lw=2.5, label="Train Accuracy")
    ax2.plot(
        epochs, h["val_acc"], color=PURPLE, lw=2.5, label="Val Accuracy", linestyle="--"
    )
    ax2.set_xlabel("Epoch", fontweight="bold")
    ax2.set_ylabel("Accuracy", fontweight="bold")
    ax2.yaxis.set_major_formatter(mticker.PercentFormatter(xmax=1))
    ax2.set_title("Accuracy Curves", fontsize=14, fontweight="bold")
    ax2.legend()
    ax2.grid()

    fig.suptitle("Model Training History", fontsize=16, fontweight="bold", y=1.05)
    plt.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    print(f"  ✓ training_curves.png")


# ── 7. Scalar metrics summary ─────────────────────────────────────────────────
def compute_scalar_metrics(y_true, y_pred, y_probs, classes, auc_scores):
    n = len(classes)
    metrics = {
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "balanced_accuracy": round(float(balanced_accuracy_score(y_true, y_pred)), 4),
        "macro_precision": round(
            float(precision_score(y_true, y_pred, average="macro", zero_division=0)), 4
        ),
        "macro_recall": round(
            float(recall_score(y_true, y_pred, average="macro", zero_division=0)), 4
        ),
        "macro_f1": round(
            float(f1_score(y_true, y_pred, average="macro", zero_division=0)), 4
        ),
        "weighted_precision": round(
            float(precision_score(y_true, y_pred, average="weighted", zero_division=0)),
            4,
        ),
        "weighted_recall": round(
            float(recall_score(y_true, y_pred, average="weighted", zero_division=0)), 4
        ),
        "weighted_f1": round(
            float(f1_score(y_true, y_pred, average="weighted", zero_division=0)), 4
        ),
        "matthews_corrcoef": round(float(matthews_corrcoef(y_true, y_pred)), 4),
        "mean_auc_ovr": round(float(np.nanmean(auc_scores)), 4),
        "num_classes": n,
        "total_val_samples": int(len(y_true)),
        "correct_predictions": int((y_true == y_pred).sum()),
        "incorrect_predictions": int((y_true != y_pred).sum()),
    }

    per_class = {}
    for i, cls_name in enumerate(classes):
        tp = int(((y_pred == i) & (y_true == i)).sum())
        fp = int(((y_pred == i) & (y_true != i)).sum())
        fn = int(((y_pred != i) & (y_true == i)).sum())
        tn = int(len(y_true) - tp - fp - fn)
        per_class[cls_name] = {
            "TP": tp,
            "TN": tn,
            "FP": fp,
            "FN": fn,
            "precision": round(tp / (tp + fp + 1e-9), 4),
            "recall": round(tp / (tp + fn + 1e-9), 4),
            "f1": round(2 * tp / (2 * tp + fp + fn + 1e-9), 4),
            "auc": (
                round(float(auc_scores[i]), 4) if not np.isnan(auc_scores[i]) else None
            ),
        }

    metrics["per_class"] = per_class
    return metrics


# ── Main ──────────────────────────────────────────────────────────────────────
def main():
    args = parse_args()
    results = Path(args.results_dir)
    results.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"\nDevice     : {device}")
    print(f"Model      : {args.model}")
    print(f"Data       : {args.data_root}")
    print(f"Output     : {results}\n")

    ckpt = torch.load(args.model, map_location="cpu", weights_only=True)
    num_classes = ckpt["num_classes"]
    num_frames = ckpt.get("num_frames", 8)
    classes = ckpt["classes"]

    model = build_model(num_classes=num_classes, num_frames=num_frames)
    model.load_state_dict(ckpt["model"])
    model.to(device)

    _, val_loader, _, _, _ = get_loaders(
        args.data_root,
        batch_size=args.batch_size,
        num_workers=args.workers,
        num_frames=num_frames,
    )

    print("Running inference...", end=" ", flush=True)
    y_true, y_pred, y_probs = run_inference(model, val_loader, device)
    print(f"done.\n")

    print("Generating beautifully styled plots:")
    plot_confusion_matrix(y_true, y_pred, classes, results / "confusion_matrix.png")
    plot_per_class_metrics(y_true, y_pred, classes, results / "per_class_metrics.png")
    auc_scores = plot_roc_curves(y_true, y_probs, classes, results / "roc_curves.png")
    plot_confidence_distribution(
        y_true, y_pred, y_probs, results / "confidence_distribution.png"
    )
    plot_top_confusions(
        y_true, y_pred, classes, args.top_confusions, results / "top_confusions.png"
    )
    plot_training_curves(
        Path("results") / "training_history.json", results / "training_curves.png"
    )

    report = classification_report(
        y_true,
        y_pred,
        labels=range(len(classes)),
        target_names=classes,
        zero_division=0,
        digits=4,
    )
    with open(results / "classification_report.txt", "w") as f:
        f.write("ISL Keypoint Transformer — Classification Report\n")
        f.write("=" * 60 + "\n\n")
        f.write(report)
    print(f"  ✓ classification_report.txt")

    scalar = compute_scalar_metrics(y_true, y_pred, y_probs, classes, auc_scores)
    with open(results / "metrics_summary.json", "w") as f:
        json.dump(scalar, f, indent=2)
    print(f"  ✓ metrics_summary.json")

    print(f"\nAll results saved to: {results.resolve()}")


if __name__ == "__main__":
    main()
