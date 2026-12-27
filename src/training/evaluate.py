"""Evaluation metrics, Expected Calibration Error (ECE), Temperature Scaling, and plotting."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score


def compute_ece(
    probs: np.ndarray,
    labels: np.ndarray,
    n_bins: int = 15,
) -> float:
    """Compute Expected Calibration Error (ECE) over probability predictions."""
    confidences = np.max(probs, axis=1)
    predictions = np.argmax(probs, axis=1)
    accuracies = (predictions == labels).astype(np.float64)

    bin_boundaries = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(labels)
    if n == 0:
        return 0.0

    for i in range(n_bins):
        lo, hi = bin_boundaries[i], bin_boundaries[i + 1]
        if i == 0:
            in_bin = (confidences >= lo) & (confidences <= hi)
        else:
            in_bin = (confidences > lo) & (confidences <= hi)
        prop = float(np.mean(in_bin))
        if prop > 0.0:
            acc_in_bin = float(np.mean(accuracies[in_bin]))
            conf_in_bin = float(np.mean(confidences[in_bin]))
            ece += abs(acc_in_bin - conf_in_bin) * prop

    return float(ece)


def fit_temperature(
    logits: np.ndarray,
    labels: np.ndarray,
) -> Tuple[float, float, float]:
    """Fit post-hoc temperature scaling scalar T > 0 on validation logits.

    Returns (temperature, ece_before, ece_after).
    """
    logits_t = torch.tensor(logits, dtype=torch.float32)
    labels_t = torch.tensor(labels, dtype=torch.long)

    probs_before = torch.softmax(logits_t, dim=1).numpy()
    ece_before = compute_ece(probs_before, labels)

    log_temp = nn.Parameter(torch.zeros(1))
    nll = nn.CrossEntropyLoss()
    optimizer = torch.optim.LBFGS([log_temp], lr=0.05, max_iter=50)

    def _closure():
        optimizer.zero_grad()
        temp = torch.exp(log_temp).clamp(min=0.05, max=10.0)
        loss = nll(logits_t / temp, labels_t)
        loss.backward()
        return loss

    optimizer.step(_closure)
    temperature = float(torch.exp(log_temp).clamp(min=0.05, max=10.0).item())

    probs_after = torch.softmax(logits_t / temperature, dim=1).numpy()
    ece_after = compute_ece(probs_after, labels)

    return temperature, ece_before, ece_after


def evaluate_predictions(
    logits: np.ndarray,
    labels: np.ndarray,
    class_names: List[str],
    temperature: float = 1.0,
    min_confidence: float = 0.60,
    min_margin: float = 0.15,
) -> Dict[str, Any]:
    """Compute full metrics dictionary from raw logits and ground-truth integer labels."""
    scaled = logits / max(temperature, 1e-6)
    shifted = scaled - np.max(scaled, axis=1, keepdims=True)
    exp_l = np.exp(shifted)
    probs = exp_l / np.sum(exp_l, axis=1, keepdims=True)

    preds = np.argmax(probs, axis=1)
    sorted_probs = np.sort(probs, axis=1)
    top1 = sorted_probs[:, -1]
    top2 = sorted_probs[:, -2] if probs.shape[1] >= 2 else np.zeros_like(top1)
    margins = top1 - top2
    flagged = (top1 < min_confidence) | (margins < min_margin)

    acc = float(accuracy_score(labels, preds) * 100.0)
    macro_f1 = float(f1_score(labels, preds, average="macro", zero_division=0))
    weighted_f1 = float(f1_score(labels, preds, average="weighted", zero_division=0))
    ece = compute_ece(probs, labels)

    all_label_ids = list(range(len(class_names)))
    report = classification_report(
        labels,
        preds,
        labels=all_label_ids,
        target_names=class_names,
        output_dict=True,
        zero_division=0,
    )
    cm = confusion_matrix(labels, preds, labels=all_label_ids)

    per_class_f1 = {
        name: float(report[name]["f1-score"]) for name in class_names if name in report
    }
    per_class_recall = {
        name: float(report[name]["recall"]) for name in class_names if name in report
    }

    return {
        "accuracy": acc,
        "macro_f1": macro_f1,
        "weighted_f1": weighted_f1,
        "ece": ece,
        "temperature": float(temperature),
        "guardrail_flag_rate": float(np.mean(flagged) * 100.0),
        "per_class_f1": per_class_f1,
        "per_class_recall": per_class_recall,
        "confusion_matrix": cm.tolist(),
    }


def save_confusion_matrix_plot(
    cm: np.ndarray,
    class_names: List[str],
    output_path: str | Path,
    title: str = "Confusion Matrix",
) -> None:
    """Save a publication-ready confusion matrix figure."""
    fig, ax = plt.subplots(figsize=(9, 7.5))
    im = ax.imshow(cm, interpolation="nearest", cmap=plt.cm.Blues)
    ax.figure.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    short_names = [n.replace("_painting", "").replace("_art_drawing", "").replace("_", " ").title() for n in class_names]
    ax.set(
        xticks=np.arange(len(short_names)),
        yticks=np.arange(len(short_names)),
        xticklabels=short_names,
        yticklabels=short_names,
        title=title,
        ylabel="True Style",
        xlabel="Predicted Style",
    )
    plt.setp(ax.get_xticklabels(), rotation=35, ha="right", rotation_mode="anchor")

    thresh = cm.max() / 2.0 if cm.max() > 0 else 0.5
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(
                j,
                i,
                format(int(cm[i, j]), "d"),
                ha="center",
                va="center",
                color="white" if cm[i, j] > thresh else "black",
                fontsize=9,
            )

    fig.tight_layout()
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=200)
    plt.close(fig)


def save_training_curves(
    history: Dict[str, List[float]],
    stage1_epochs: int,
    output_path: str | Path,
    title: str = "Two-Stage Training Curves",
) -> None:
    """Save Train/Val Loss and Val Macro-F1 curves with Stage 1 -> Stage 2 marker."""
    epochs = list(range(1, len(history["train_loss"]) + 1))
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))

    axes[0].plot(epochs, history["train_loss"], label="Train Loss", marker="o", markersize=3)
    axes[0].plot(epochs, history["val_loss"], label="Val Loss", marker="o", markersize=3)
    if 0 < stage1_epochs < len(epochs):
        axes[0].axvline(stage1_epochs + 0.5, color="gray", linestyle="--", label="Stage 2 Start")
    axes[0].set_title("Loss")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Cross-Entropy Loss")
    axes[0].legend()
    axes[0].grid(alpha=0.3)

    axes[1].plot(epochs, history["val_acc"], label="Val Accuracy (%)", marker="o", markersize=3)
    axes[1].plot(
        epochs,
        [f * 100.0 for f in history["val_macro_f1"]],
        label="Val Macro F1 (%)",
        marker="s",
        markersize=3,
    )
    if 0 < stage1_epochs < len(epochs):
        axes[1].axvline(stage1_epochs + 0.5, color="gray", linestyle="--", label="Stage 2 Start")
    axes[1].set_title("Validation Performance")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Score (%)")
    axes[1].legend()
    axes[1].grid(alpha=0.3)

    fig.suptitle(title)
    fig.tight_layout()
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=180)
    plt.close(fig)
