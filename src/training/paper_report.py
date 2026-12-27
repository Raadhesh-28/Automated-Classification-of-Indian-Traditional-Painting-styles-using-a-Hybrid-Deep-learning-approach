"""Generate all IEEE research paper tables and 300-DPI figures from Colab runs.

Reads completed fold outputs in `--experiments-dir` and writes to `--output-dir`:
  - paper_tables.json        : All structured numbers for Abstract, Tables IV-VI, Sec. VI-D/E/F
  - paper_tables.md          : Clean Markdown summary ready to copy into LaTeX
  - fig2_oof_confusion_matrix.png  (300 DPI)
  - fig3_reliability_diagram.png   (300 DPI)
  - fig4_mean_abs_shap.png         (300 DPI)

Usage:
    python -m src.training.paper_report \
        --experiments-dir /content/drive/MyDrive/IndianArtMajorProject/experiments \
        --proposed-run convnext_tiny_A4 \
        --output-dir /content/drive/MyDrive/IndianArtMajorProject/paper_outputs
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy import stats
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score

from src.features.extract_features import FEATURE_NAMES
from src.inference.predictor import ArtStylePredictor
from src.training.evaluate import compute_ece, save_confusion_matrix_plot
from src.utils.config import invert_class_mapping, load_class_mapping


def _load_cv_summary(run_dir: Path) -> Dict[str, Any] | None:
    p = run_dir / "cv_summary.json"
    if not p.exists():
        return None
    with p.open("r", encoding="utf-8") as f:
        return json.load(f)


def _load_oof_bundle(run_dir: Path) -> Dict[str, Any]:
    probs_list, labels_list, gates_list, paths_list = [], [], [], []
    fold_dirs = sorted(run_dir.glob("fold_*"))
    for fd in fold_dirs:
        npz_path = fd / "oof_predictions.npz"
        if not npz_path.exists():
            continue
        data = np.load(npz_path, allow_pickle=True)
        probs_list.append(data["probs"])
        labels_list.append(data["labels"])
        if len(data["gate_means"]) > 0:
            gates_list.append(data["gate_means"])
        paths_list.extend(list(data["image_paths"]))

    if not probs_list:
        raise FileNotFoundError(f"No oof_predictions.npz found inside {run_dir}")

    return {
        "probs": np.concatenate(probs_list, axis=0),
        "labels": np.concatenate(labels_list, axis=0),
        "gates": np.concatenate(gates_list, axis=0) if gates_list else None,
        "paths": paths_list,
    }


def _save_reliability_diagram(
    probs: np.ndarray,
    labels: np.ndarray,
    output_path: Path,
    n_bins: int = 10,
) -> None:
    confidences = np.max(probs, axis=1)
    predictions = np.argmax(probs, axis=1)
    accuracies = (predictions == labels).astype(np.float64)

    bins = np.linspace(0.0, 1.0, n_bins + 1)
    bin_centers = 0.5 * (bins[:-1] + bins[1:])
    bin_accs = []
    for i in range(n_bins):
        lo, hi = bins[i], bins[i + 1]
        mask = (confidences >= lo) & (confidences <= hi) if i == 0 else (confidences > lo) & (confidences <= hi)
        bin_accs.append(float(np.mean(accuracies[mask])) if np.any(mask) else 0.0)

    fig, ax = plt.subplots(figsize=(5.5, 4.5))
    ax.plot([0, 1], [0, 1], "k--", linewidth=1.2, label="Perfect calibration")
    ax.bar(
        bin_centers,
        bin_accs,
        width=1.0 / n_bins * 0.85,
        color="#3b6ea5",
        edgecolor="#1f3b5c",
        alpha=0.85,
        label="Proposed (A4)",
    )
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_xlabel("Confidence")
    ax.set_ylabel("Accuracy")
    ax.set_title("Reliability Diagram — Proposed Model (A4)")
    ax.legend(loc="upper left")
    ax.grid(alpha=0.25)
    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=300)
    plt.close(fig)


def _save_shap_bar_chart(
    mean_abs_shap: Dict[str, float],
    output_path: Path,
    top_n: int = 10,
) -> None:
    items = sorted(mean_abs_shap.items(), key=lambda kv: kv[1], reverse=True)[:top_n]
    names = [k for k, _ in items][::-1]
    vals = [v for _, v in items][::-1]

    fig, ax = plt.subplots(figsize=(6.5, 4.5))
    ax.barh(names, vals, color="#2f7d4c", edgecolor="#1b4d2e", alpha=0.9)
    ax.set_xlabel("Mean |SHAP| (log-odds)")
    ax.set_title(f"Top {top_n} Most Influential Handcrafted Descriptors")
    ax.grid(axis="x", alpha=0.25)
    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=300)
    plt.close(fig)


def generate_paper_report(
    experiments_dir: Path,
    proposed_run: str,
    class_mapping_path: Path,
    output_dir: Path,
    xai_sample_count: int = 40,
    min_confidence: float = 0.60,
    min_margin: float = 0.15,
) -> Dict[str, Any]:
    output_dir.mkdir(parents=True, exist_ok=True)
    class_mapping = load_class_mapping(class_mapping_path)
    id_to_class = invert_class_mapping(class_mapping)
    class_names = [id_to_class[i] for i in range(len(class_mapping))]

    # 1. Table IV: Ablation Study (A1 - A4)
    ablation_table = []
    fold_accs_by_tier: Dict[str, List[float]] = {}
    for tier, label in [
        ("A1", "Deep-only"),
        ("A2", "Naive concat. + MLP"),
        ("A3", "Projected concat. (256-D)"),
        ("A4", "Proposed (gated, 128-D)"),
    ]:
        summary = _load_cv_summary(experiments_dir / f"convnext_tiny_{tier}")
        if summary is not None:
            ablation_table.append(
                {
                    "id": tier,
                    "configuration": label,
                    "acc_mean": summary["accuracy_mean"],
                    "acc_std": summary["accuracy_std"],
                    "macro_f1_mean": summary["macro_f1_mean"],
                    "macro_f1_std": summary["macro_f1_std"],
                    "ece_mean": summary["ece_mean"],
                }
            )
            fold_accs_by_tier[tier] = [f["accuracy"] for f in summary["folds"]]

    # Paired t-test (A4 vs A3) if both 5-fold runs exist
    paired_p_value = None
    if (
        "A4" in fold_accs_by_tier
        and "A3" in fold_accs_by_tier
        and len(fold_accs_by_tier["A4"]) == len(fold_accs_by_tier["A3"])
        and len(fold_accs_by_tier["A4"]) >= 2
    ):
        _, p_val = stats.ttest_rel(fold_accs_by_tier["A4"], fold_accs_by_tier["A3"])
        paired_p_value = float(p_val)

    # 2. Table V: Backbone Comparison
    backbone_table = []
    for bb_tag, bb_label in [
        ("resnet50", "ResNet50"),
        ("swin_tiny_patch4_window7_224", "Swin-T"),
        ("convnext_tiny", "ConvNeXt-Tiny"),
    ]:
        s_a1 = _load_cv_summary(experiments_dir / f"{bb_tag}_A1")
        s_a4 = _load_cv_summary(experiments_dir / f"{bb_tag}_A4")
        if s_a1 is not None or s_a4 is not None:
            backbone_table.append(
                {
                    "backbone": bb_label,
                    "deep_only_acc": s_a1["accuracy_mean"] if s_a1 else None,
                    "gated_fusion_acc": s_a4["accuracy_mean"] if s_a4 else None,
                }
            )

    # 3. Proposed Model Out-of-Fold Analysis (Table VI, Fig. 2, Fig. 3, Gate & Guardrail)
    prop_dir = experiments_dir / proposed_run
    oof = _load_oof_bundle(prop_dir)
    probs = oof["probs"]
    labels = oof["labels"]
    preds = np.argmax(probs, axis=1)

    oof_acc = float(accuracy_score(labels, preds) * 100.0)
    oof_macro_f1 = float(f1_score(labels, preds, average="macro", zero_division=0))
    oof_ece = compute_ece(probs, labels)

    all_ids = list(range(len(class_names)))
    cls_rep = classification_report(
        labels, preds, labels=all_ids, target_names=class_names, output_dict=True, zero_division=0
    )
    per_class_table = [
        {
            "class": name,
            "precision": float(cls_rep[name]["precision"]),
            "recall": float(cls_rep[name]["recall"]),
            "f1": float(cls_rep[name]["f1-score"]),
            "support": int(cls_rep[name]["support"]),
        }
        for name in class_names
    ]

    cm = confusion_matrix(labels, preds, labels=all_ids)
    save_confusion_matrix_plot(
        cm=cm,
        class_names=class_names,
        output_path=output_dir / "fig2_oof_confusion_matrix.png",
        title=f"Out-of-Fold Confusion Matrix (N={len(labels)}, Acc={oof_acc:.1f}%)",
    )
    _save_reliability_diagram(probs, labels, output_dir / "fig3_reliability_diagram.png")

    # Guardrail Coverage vs Accuracy (Sec. VI-E)
    sorted_p = np.sort(probs, axis=1)
    top1 = sorted_p[:, -1]
    top2 = sorted_p[:, -2] if probs.shape[1] >= 2 else np.zeros_like(top1)
    flagged = (top1 < min_confidence) | ((top1 - top2) < min_margin)
    verified = ~flagged
    guardrail_stats = {
        "flag_rate_pct": float(np.mean(flagged) * 100.0),
        "verified_count": int(np.sum(verified)),
        "flagged_count": int(np.sum(flagged)),
        "verified_accuracy_pct": float(np.mean(preds[verified] == labels[verified]) * 100.0)
        if np.any(verified)
        else None,
        "flagged_accuracy_pct": float(np.mean(preds[flagged] == labels[flagged]) * 100.0)
        if np.any(flagged)
        else None,
    }

    # Gate Behaviour (Sec. VI-D)
    gate_stats: Dict[str, Any] = {}
    if oof["gates"] is not None and len(oof["gates"]) == len(labels):
        gates = oof["gates"]
        gate_stats["overall_mean_gate"] = float(np.mean(gates))
        gate_stats["per_class_mean_gate"] = {
            class_names[i]: float(np.mean(gates[labels == i]))
            for i in range(len(class_names))
            if np.any(labels == i)
        }

    # 4. XAI Summary (Fig. 4 Mean |SHAP| + Sec. VI-F Grad-CAM++ Perturbation)
    xai_stats: Dict[str, Any] = {}
    fold0_ckpt = prop_dir / "fold_0" / "fold_0_best.pt"
    if fold0_ckpt.exists() and xai_sample_count > 0:
        predictor = ArtStylePredictor(fold0_ckpt)
        valid_paths = [p for p in oof["paths"] if Path(p).exists()]
        rng = np.random.default_rng(42)
        if len(valid_paths) > xai_sample_count:
            chosen = [valid_paths[i] for i in rng.choice(len(valid_paths), size=xai_sample_count, replace=False)]
        else:
            chosen = valid_paths

        shap_accum = {name: [] for name in FEATURE_NAMES}
        sal_drops, rand_drops = [], []
        for p in chosen:
            res = predictor.predict(p, include_xai=True, shap_samples=60)
            pert = res["explainability"].get("gradcam_perturbation")
            if pert:
                sal_drops.append(pert["salient_drop_pct"])
                rand_drops.append(pert["random_drop_pct"])
            for item in res["explainability"]["kernel_shap_top_features"]:
                shap_accum[item["feature"]].append(abs(item["shap_value"]))

        mean_abs_shap = {
            name: float(np.mean(vals)) if vals else 0.0 for name, vals in shap_accum.items()
        }
        _save_shap_bar_chart(mean_abs_shap, output_dir / "fig4_mean_abs_shap.png", top_n=10)
        xai_stats = {
            "samples_evaluated": len(chosen),
            "gradcam_salient_drop_pct_mean": float(np.mean(sal_drops)) if sal_drops else None,
            "gradcam_random_drop_pct_mean": float(np.mean(rand_drops)) if rand_drops else None,
            "top10_mean_abs_shap": dict(
                sorted(mean_abs_shap.items(), key=lambda kv: kv[1], reverse=True)[:10]
            ),
        }

    report = {
        "proposed_run": proposed_run,
        "oof_total_samples": int(len(labels)),
        "oof_accuracy_pct": oof_acc,
        "oof_macro_f1": oof_macro_f1,
        "oof_ece": oof_ece,
        "table_iv_ablation": ablation_table,
        "paired_ttest_a4_vs_a3_p": paired_p_value,
        "table_v_backbones": backbone_table,
        "table_vi_per_class": per_class_table,
        "section_vi_d_gate_behaviour": gate_stats,
        "section_vi_e_guardrail": guardrail_stats,
        "section_vi_f_xai": xai_stats,
    }

    with (output_dir / "paper_tables.json").open("w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    # Write human-readable Markdown summary
    md_lines = [
        f"# Measured Paper Results ({proposed_run})",
        f"- **Out-of-Fold Samples:** {len(labels)}",
        f"- **Out-of-Fold Accuracy:** {oof_acc:.2f}%",
        f"- **Out-of-Fold Macro-F1:** {oof_macro_f1:.4f}",
        f"- **Out-of-Fold ECE:** {oof_ece:.4f}",
        "",
        "## Table IV — Ablation Results (5-Fold Mean ± Std)",
        "| ID | Configuration | Acc. (%) | Macro-F1 | ECE |",
        "| :--- | :--- | :---: | :---: | :---: |",
    ]
    for row in ablation_table:
        md_lines.append(
            f"| {row['id']} | {row['configuration']} | "
            f"{row['acc_mean']:.1f}±{row['acc_std']:.1f} | "
            f"{row['macro_f1_mean']*100:.1f}±{row['macro_f1_std']*100:.1f} | "
            f"{row['ece_mean']:.3f} |"
        )
    if paired_p_value is not None:
        md_lines.append(f"\nPaired t-test (A4 vs A3): **p = {paired_p_value:.4f}**")

    md_lines += [
        "",
        "## Table VI — Per-Class Out-of-Fold Metrics",
        "| Class | Precision | Recall | F1 | Support |",
        "| :--- | :---: | :---: | :---: | :---: |",
    ]
    for row in per_class_table:
        md_lines.append(
            f"| {row['class']} | {row['precision']:.3f} | {row['recall']:.3f} | {row['f1']:.3f} | {row['support']} |"
        )

    md_lines += [
        "",
        "## Guardrail & Gate Summary",
        f"- **Flagged for Review:** {guardrail_stats['flag_rate_pct']:.1f}% ({guardrail_stats['flagged_count']}/{len(labels)})",
        f"- **Verified Accuracy:** {guardrail_stats['verified_accuracy_pct']}",
        f"- **Flagged Accuracy:** {guardrail_stats['flagged_accuracy_pct']}",
        f"- **Overall Mean Gate:** {gate_stats.get('overall_mean_gate')}",
        f"- **Grad-CAM++ Perturbation Drop:** Salient={xai_stats.get('gradcam_salient_drop_pct_mean')} vs Random={xai_stats.get('gradcam_random_drop_pct_mean')}",
    ]

    with (output_dir / "paper_tables.md").open("w", encoding="utf-8") as f:
        f.write("\n".join(md_lines) + "\n")

    print(f"Paper tables & 300-DPI figures saved -> {output_dir}")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate IEEE paper tables and 300-DPI figures.")
    parser.add_argument("--experiments-dir", type=str, default="experiments")
    parser.add_argument("--proposed-run", type=str, default="convnext_tiny_A4")
    parser.add_argument("--class-mapping", type=str, default="data/metadata/class_mapping.json")
    parser.add_argument("--output-dir", type=str, default="experiments/paper_outputs")
    parser.add_argument("--xai-samples", type=int, default=40)
    args = parser.parse_args()

    generate_paper_report(
        experiments_dir=Path(args.experiments_dir),
        proposed_run=args.proposed_run,
        class_mapping_path=Path(args.class_mapping),
        output_dir=Path(args.output_dir),
        xai_sample_count=args.xai_samples,
    )


if __name__ == "__main__":
    main()
