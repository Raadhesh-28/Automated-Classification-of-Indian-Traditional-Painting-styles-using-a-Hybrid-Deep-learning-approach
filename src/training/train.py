"""Two-stage Stratified 5-Fold trainer aligned to Frozen Research Flow (v2) & IEEE Paper.

Key alignment guarantees:
- Primary formats: JPG/JPEG/PNG/WEBP (951 images) with group-aware duplicate folding
- Global view: EXIF-corrected letterboxed 384x384 (224x224 for Swin-T)
- Local patches: 4 deterministic 112x112 crops from 448x448 canvas -> 224x224
- Stage 1: Frozen backbone, up to 12 epochs, AdamW lr=1e-3, wd=1e-2, Cosine
- Stage 2: Unfreeze Stage 4 only, up to 8 epochs, AdamW backbone lr=5e-6, head lr=1e-4, wd=1e-4, Cosine
- Saves per-fold train-only scaler stats to `data/metadata/fold_{k}_stats.json`
- Stores representative training-fold SHAP background sample in checkpoint
- Post-hoc Temperature Scaling + ECE + Confusion Matrix + Curves + Best Bundle Export
"""

from __future__ import annotations

import argparse
import copy
import json
import random
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import joblib
import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import f1_score

from src.dataset.dataset_loader import (
    create_fold_dataloaders,
    get_stratified_folds,
    precompute_multiscale_views_cache,
    precompute_raw_features,
    scan_dataset,
)
from src.features.extract_features import FEATURE_NAMES
from src.models.gated_fusion import AdaptiveGatedFusionModel
from src.training.evaluate import (
    evaluate_predictions,
    fit_temperature,
    save_confusion_matrix_plot,
    save_training_curves,
)
from src.utils.config import invert_class_mapping, load_config, merge_overrides


def set_seed(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def select_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def compute_class_weights(train_labels: List[int], num_classes: int) -> torch.Tensor:
    counts = np.bincount(train_labels, minlength=num_classes).astype(np.float32)
    counts = np.maximum(counts, 1.0)
    weights = len(train_labels) / (num_classes * counts)
    weights = weights / np.mean(weights)
    return torch.tensor(weights, dtype=torch.float32)


def run_epoch(
    model: nn.Module,
    loader: torch.utils.data.DataLoader,
    criterion: nn.Module,
    device: torch.device,
    optimizer: torch.optim.Optimizer | None = None,
    grad_clip_norm: float = 1.0,
    use_amp: bool = False,
    grad_scaler: Optional[torch.amp.GradScaler] = None,
) -> Tuple[float, np.ndarray, np.ndarray, Optional[np.ndarray]]:
    is_train = optimizer is not None
    model.train() if is_train else model.eval()

    amp_enabled = use_amp and device.type == "cuda"
    total_loss = 0.0
    total_samples = 0
    all_logits: List[np.ndarray] = []
    all_labels: List[np.ndarray] = []
    all_gates: List[np.ndarray] = []

    context = torch.enable_grad() if is_train else torch.no_grad()
    with context:
        for global_view, patches, hand, labels in loader:
            global_view = global_view.to(device, non_blocking=True)
            patches = patches.to(device, non_blocking=True) if patches.numel() > 0 else None
            hand = hand.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)

            if is_train:
                optimizer.zero_grad(set_to_none=True)

            with torch.amp.autocast("cuda", dtype=torch.float16, enabled=amp_enabled):
                details = model(global_view, patches, hand, return_details=True)
                logits = details["logits"]
                loss = criterion(logits, labels)

            if is_train:
                if amp_enabled and grad_scaler is not None:
                    grad_scaler.scale(loss).backward()
                    if grad_clip_norm > 0:
                        grad_scaler.unscale_(optimizer)
                        nn.utils.clip_grad_norm_(model.parameters(), grad_clip_norm)
                    grad_scaler.step(optimizer)
                    grad_scaler.update()
                else:
                    loss.backward()
                    if grad_clip_norm > 0:
                        nn.utils.clip_grad_norm_(model.parameters(), grad_clip_norm)
                    optimizer.step()

            bs = labels.size(0)
            total_loss += float(loss.item()) * bs
            total_samples += bs
            all_logits.append(logits.detach().float().cpu().numpy())
            all_labels.append(labels.detach().cpu().numpy())
            if details.get("gate_mean") is not None:
                all_gates.append(details["gate_mean"].detach().float().cpu().numpy())

    avg_loss = total_loss / max(1, total_samples)
    gates_arr = np.concatenate(all_gates, axis=0) if all_gates else None
    return avg_loss, np.concatenate(all_logits, axis=0), np.concatenate(all_labels, axis=0), gates_arr


def _sample_shap_background(
    train_feats_scaled: np.ndarray,
    max_samples: int = 24,
    seed: int = 42,
) -> np.ndarray:
    """Select a deterministic representative background sample from training features."""
    n = len(train_feats_scaled)
    if n <= max_samples:
        return train_feats_scaled.astype(np.float32)
    rng = np.random.default_rng(seed)
    idx = rng.choice(n, size=max_samples, replace=False)
    return train_feats_scaled[idx].astype(np.float32)


def train_single_fold(
    fold_idx: int,
    train_idx: np.ndarray,
    val_idx: np.ndarray,
    image_paths: List[str],
    labels: List[int],
    raw_features: np.ndarray,
    class_mapping: Dict[str, int],
    cfg: Dict[str, Any],
    device: torch.device,
    run_dir: Path,
    use_amp: bool = False,
    views_cache_dir: Optional[Path] = None,
) -> Dict[str, Any]:
    ds_cfg = cfg["dataset"]
    m_cfg = cfg["model"]
    t_cfg = cfg["training"]
    g_cfg = cfg["guardrails"]

    id_to_class = invert_class_mapping(class_mapping)
    class_names = [id_to_class[i] for i in range(ds_cfg["num_classes"])]

    # Swin-Tiny-224 requires 224x224 global input; ConvNeXt-Tiny & ResNet-50 use 384x384
    backbone_lower = m_cfg["backbone"].lower()
    global_size = (
        224
        if ("swin" in backbone_lower and "224" in backbone_lower)
        else int(ds_cfg["global_image_size"])
    )

    pin_memory = device.type == "cuda"
    train_loader, val_loader, scaler, train_feats_scaled = create_fold_dataloaders(
        image_paths=image_paths,
        labels=labels,
        raw_features=raw_features,
        train_idx=train_idx,
        val_idx=val_idx,
        batch_size=t_cfg["batch_size"],
        global_size=global_size,
        patch_canvas_size=int(ds_cfg["patch_canvas_size"]),
        patch_window_size=int(ds_cfg["patch_window_size"]),
        patch_stride=int(ds_cfg["patch_stride"]),
        patch_encoder_size=int(ds_cfg["patch_encoder_size"]),
        use_multi_scale=bool(ds_cfg["use_multi_scale"]),
        handcrafted_noise_std=float(t_cfg["handcrafted_noise_std"]),
        num_workers=int(t_cfg["num_workers"]),
        pin_memory=pin_memory,
        views_cache_dir=views_cache_dir,
    )

    # Save fold-specific training-only scaler stats to data/metadata/fold_{k}_stats.json
    metadata_dir = Path(cfg["output"].get("metadata_dir", "data/metadata"))
    metadata_dir.mkdir(parents=True, exist_ok=True)
    fold_stats_path = metadata_dir / f"fold_{fold_idx}_stats.json"
    with fold_stats_path.open("w", encoding="utf-8") as f:
        json.dump(
            {
                "fold": fold_idx,
                "feature_order": FEATURE_NAMES,
                "mean": scaler.mean_.tolist(),
                "std": scaler.scale_.tolist(),
                "num_train_samples": int(len(train_idx)),
            },
            f,
            indent=2,
        )

    model = AdaptiveGatedFusionModel(
        backbone_name=m_cfg["backbone"],
        pretrained=m_cfg["pretrained"],
        num_classes=ds_cfg["num_classes"],
        num_handcrafted=m_cfg["num_handcrafted"],
        proj_dim=m_cfg["proj_dim"],
        tier=m_cfg["tier"],
        use_attention_pooling=m_cfg["use_attention_pooling"],
        dropout=m_cfg["dropout"],
    ).to(device)

    train_labels = [labels[i] for i in train_idx]
    class_weights = (
        compute_class_weights(train_labels, ds_cfg["num_classes"]).to(device)
        if t_cfg.get("use_class_weights", True)
        else None
    )
    criterion = nn.CrossEntropyLoss(
        weight=class_weights,
        label_smoothing=float(t_cfg.get("label_smoothing", 0.1)),
    )

    history: Dict[str, List[float]] = {
        "train_loss": [],
        "val_loss": [],
        "val_acc": [],
        "val_macro_f1": [],
    }

    best_f1 = -1.0
    best_state = copy.deepcopy(model.state_dict())
    best_val_logits: np.ndarray | None = None
    best_val_labels: np.ndarray | None = None
    best_val_gates: np.ndarray | None = None

    # ---------------- STAGE 1: Frozen Backbone (lr=1e-3, wd=1e-2) ----------------
    s1_wd = float(t_cfg.get("stage1_weight_decay", 1e-2))
    print(f"\n[Fold {fold_idx}] Stage 1: Frozen backbone (max {t_cfg['stage1_epochs']} epochs, wd={s1_wd})")
    model.freeze_backbone()
    s1_optimizer = torch.optim.AdamW(
        model.get_param_groups(
            backbone_lr=0.0,
            head_lr=float(t_cfg["stage1_lr"]),
            weight_decay=s1_wd,
        )
    )
    s1_scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        s1_optimizer, T_max=max(1, int(t_cfg["stage1_epochs"]))
    )

    patience = int(t_cfg.get("early_stopping_patience", 5))
    no_improve = 0
    stage1_ran = 0
    amp_scaler = torch.amp.GradScaler("cuda", enabled=(use_amp and device.type == "cuda"))

    for epoch in range(1, int(t_cfg["stage1_epochs"]) + 1):
        stage1_ran = epoch
        tr_loss, _, _, _ = run_epoch(
            model,
            train_loader,
            criterion,
            device,
            s1_optimizer,
            float(t_cfg["grad_clip_norm"]),
            use_amp=use_amp,
            grad_scaler=amp_scaler,
        )
        s1_scheduler.step()

        va_loss, va_logits, va_labels, va_gates = run_epoch(
            model, val_loader, criterion, device, use_amp=use_amp
        )
        va_preds = np.argmax(va_logits, axis=1)
        va_acc = float(np.mean(va_preds == va_labels) * 100.0)
        va_f1 = float(f1_score(va_labels, va_preds, average="macro", zero_division=0))

        history["train_loss"].append(tr_loss)
        history["val_loss"].append(va_loss)
        history["val_acc"].append(va_acc)
        history["val_macro_f1"].append(va_f1)

        print(
            f"  [S1 Ep {epoch:02d}/{t_cfg['stage1_epochs']}] "
            f"TrLoss={tr_loss:.4f} | VaLoss={va_loss:.4f} | "
            f"VaAcc={va_acc:.2f}% | MacroF1={va_f1:.4f}"
        )

        if va_f1 > best_f1:
            best_f1 = va_f1
            best_state = copy.deepcopy(model.state_dict())
            best_val_logits = va_logits
            best_val_labels = va_labels
            best_val_gates = va_gates
            no_improve = 0
        else:
            no_improve += 1
            if no_improve >= patience:
                print(f"  [S1] Early stopping triggered at epoch {epoch}.")
                break

    # ---------------- STAGE 2: Differential LR Fine-Tuning (wd=1e-4) ----------------
    if int(t_cfg["stage2_epochs"]) > 0:
        s2_wd = float(t_cfg.get("stage2_weight_decay", 1e-4))
        print(
            f"[Fold {fold_idx}] Stage 2: Unfreezing Stage 4 "
            f"(max {t_cfg['stage2_epochs']} epochs, wd={s2_wd})"
        )
        model.load_state_dict(best_state)
        model.unfreeze_last_stage()

        s2_optimizer = torch.optim.AdamW(
            model.get_param_groups(
                backbone_lr=float(t_cfg["stage2_backbone_lr"]),
                head_lr=float(t_cfg["stage2_head_lr"]),
                weight_decay=s2_wd,
            )
        )
        s2_scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            s2_optimizer, T_max=max(1, int(t_cfg["stage2_epochs"]))
        )
        no_improve = 0

        for epoch in range(1, int(t_cfg["stage2_epochs"]) + 1):
            tr_loss, _, _, _ = run_epoch(
                model,
                train_loader,
                criterion,
                device,
                s2_optimizer,
                float(t_cfg["grad_clip_norm"]),
                use_amp=use_amp,
                grad_scaler=amp_scaler,
            )
            s2_scheduler.step()

            va_loss, va_logits, va_labels, va_gates = run_epoch(
                model, val_loader, criterion, device, use_amp=use_amp
            )
            va_preds = np.argmax(va_logits, axis=1)
            va_acc = float(np.mean(va_preds == va_labels) * 100.0)
            va_f1 = float(f1_score(va_labels, va_preds, average="macro", zero_division=0))

            history["train_loss"].append(tr_loss)
            history["val_loss"].append(va_loss)
            history["val_acc"].append(va_acc)
            history["val_macro_f1"].append(va_f1)

            print(
                f"  [S2 Ep {epoch:02d}/{t_cfg['stage2_epochs']}] "
                f"TrLoss={tr_loss:.4f} | VaLoss={va_loss:.4f} | "
                f"VaAcc={va_acc:.2f}% | MacroF1={va_f1:.4f}"
            )

            if va_f1 > best_f1:
                best_f1 = va_f1
                best_state = copy.deepcopy(model.state_dict())
                best_val_logits = va_logits
                best_val_labels = va_labels
                best_val_gates = va_gates
                no_improve = 0
            else:
                no_improve += 1
                if no_improve >= patience:
                    print(f"  [S2] Early stopping triggered at epoch {epoch}.")
                    break

    assert best_val_logits is not None and best_val_labels is not None

    # ---------------- Post-Hoc Temperature Scaling ----------------
    temperature, ece_before, ece_after = fit_temperature(best_val_logits, best_val_labels)
    metrics = evaluate_predictions(
        logits=best_val_logits,
        labels=best_val_labels,
        class_names=class_names,
        temperature=temperature,
        min_confidence=float(g_cfg["min_confidence"]),
        min_margin=float(g_cfg["min_margin"]),
    )
    metrics["ece_before_calibration"] = ece_before
    metrics["ece_after_calibration"] = ece_after
    metrics["fold"] = fold_idx

    print(
        f"[Fold {fold_idx} Summary] Acc={metrics['accuracy']:.2f}% | "
        f"MacroF1={metrics['macro_f1']:.4f} | "
        f"ECE={ece_before:.4f} -> {ece_after:.4f} (T={temperature:.3f})"
    )

    fold_dir = run_dir / f"fold_{fold_idx}"
    fold_dir.mkdir(parents=True, exist_ok=True)

    shap_bg = _sample_shap_background(
        train_feats_scaled, max_samples=24, seed=int(ds_cfg["seed"]) + fold_idx
    )

    checkpoint = {
        "model_state_dict": best_state,
        "model_config": {
            "backbone_name": m_cfg["backbone"],
            "num_classes": ds_cfg["num_classes"],
            "num_handcrafted": m_cfg["num_handcrafted"],
            "proj_dim": m_cfg["proj_dim"],
            "tier": m_cfg["tier"],
            "use_attention_pooling": m_cfg["use_attention_pooling"],
            "dropout": m_cfg["dropout"],
            "global_image_size": global_size,
            "patch_canvas_size": int(ds_cfg["patch_canvas_size"]),
            "patch_window_size": int(ds_cfg["patch_window_size"]),
            "patch_stride": int(ds_cfg["patch_stride"]),
            "patch_encoder_size": int(ds_cfg["patch_encoder_size"]),
            "use_multi_scale": bool(ds_cfg["use_multi_scale"]),
        },
        "scaler_mean": scaler.mean_.tolist(),
        "scaler_scale": scaler.scale_.tolist(),
        "shap_background": shap_bg.tolist(),
        "feature_names": FEATURE_NAMES,
        "class_mapping": class_mapping,
        "temperature": temperature,
        "guardrails": g_cfg,
        "metrics": metrics,
    }
    ckpt_path = fold_dir / f"fold_{fold_idx}_best.pt"
    torch.save(checkpoint, ckpt_path)
    joblib.dump(scaler, fold_dir / f"fold_{fold_idx}_scaler.joblib")

    with (fold_dir / "metrics.json").open("w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    # Save out-of-fold predictions for paper_report.py (Tables IV-VI, Figs. 2-4, Gate & Guardrail analysis)
    val_paths_fold = [image_paths[i] for i in val_idx]
    scaled_l = best_val_logits / max(temperature, 1e-6)
    shifted_l = scaled_l - np.max(scaled_l, axis=1, keepdims=True)
    exp_l = np.exp(shifted_l)
    oof_probs = exp_l / np.sum(exp_l, axis=1, keepdims=True)
    np.savez_compressed(
        fold_dir / "oof_predictions.npz",
        logits=best_val_logits.astype(np.float32),
        probs=oof_probs.astype(np.float32),
        labels=best_val_labels.astype(np.int64),
        gate_means=(
            best_val_gates.astype(np.float32)
            if best_val_gates is not None
            else np.array([], dtype=np.float32)
        ),
        image_paths=np.array(val_paths_fold, dtype=object),
        temperature=np.array([temperature], dtype=np.float32),
    )

    save_training_curves(
        history=history,
        stage1_epochs=stage1_ran,
        output_path=fold_dir / "training_curves.png",
        title=f"Fold {fold_idx} — A{m_cfg['tier']} ({m_cfg['backbone']})",
    )
    save_confusion_matrix_plot(
        cm=np.array(metrics["confusion_matrix"]),
        class_names=class_names,
        output_path=fold_dir / "confusion_matrix.png",
        title=f"Fold {fold_idx} Confusion Matrix (Acc: {metrics['accuracy']:.1f}%)",
    )

    metrics["checkpoint_path"] = str(ckpt_path)
    return metrics


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train Dual-Stream Adaptive Gated Network with Stratified 5-Fold CV."
    )
    parser.add_argument("--config", type=str, default="configs/config.yaml")
    parser.add_argument("--data-dir", type=str, default=None)
    parser.add_argument("--output-dir", type=str, default=None)
    parser.add_argument("--export-dir", type=str, default=None)
    parser.add_argument("--backbone", type=str, default=None)
    parser.add_argument("--tier", type=int, choices=[1, 2, 3, 4], default=None)
    parser.add_argument("--folds", type=str, default="all", help="'all' or comma-separated indices e.g. '0,1'")
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--stage1-epochs", type=int, default=None)
    parser.add_argument("--stage2-epochs", type=int, default=None)
    parser.add_argument("--no-pretrained", action="store_true", help="Disable downloading pretrained weights")
    parser.add_argument("--amp", action="store_true", help="Enable CUDA FP16 mixed precision (2.5x faster on T4)")
    parser.add_argument("--views-cache-dir", type=str, default=None, help="Directory to cache lossless 384/224 views")
    parser.add_argument("--smoke-test", action="store_true", help="Fast 16-image 1-epoch verification run")
    return parser.parse_args()


def _load_duplicate_groups(
    audit_json: Path, image_paths: List[str]
) -> Optional[List[int]]:
    if not audit_json.exists():
        return None
    with audit_json.open("r", encoding="utf-8") as f:
        report = json.load(f)
    path_to_group = {
        rec["image_path"]: int(rec["group_id"]) for rec in report.get("records", [])
    }
    if all(p in path_to_group for p in image_paths):
        return [path_to_group[p] for p in image_paths]
    return None


def main() -> None:
    args = parse_args()
    cfg = load_config(args.config)

    overrides: Dict[str, Any] = {
        "dataset.raw_dir": args.data_dir,
        "output.experiments_dir": args.output_dir,
        "output.export_dir": args.export_dir,
        "model.backbone": args.backbone,
        "model.tier": args.tier,
        "training.batch_size": args.batch_size,
        "training.stage1_epochs": args.stage1_epochs,
        "training.stage2_epochs": args.stage2_epochs,
    }
    if args.no_pretrained:
        overrides["model.pretrained"] = False

    if args.smoke_test:
        overrides["training.stage1_epochs"] = 1
        overrides["training.stage2_epochs"] = 1
        overrides["training.batch_size"] = 4
        overrides["training.num_workers"] = 0

    cfg = merge_overrides(cfg, overrides)
    set_seed(int(cfg["dataset"]["seed"]))
    device = select_device()
    print(
        f"Using device: {device} | Backbone: {cfg['model']['backbone']} | "
        f"Tier: A{cfg['model']['tier']} | Global: {cfg['dataset']['global_image_size']}px"
    )

    image_paths, labels, class_mapping = scan_dataset(
        root_dir=cfg["dataset"]["raw_dir"],
        mapping_file=cfg["dataset"]["class_mapping"],
    )
    print(f"Found {len(image_paths)} primary-format images across {len(class_mapping)} classes.")

    groups: Optional[List[int]] = None
    if args.smoke_test:
        sub_paths, sub_labels = [], []
        per_class_count: Dict[int, int] = {}
        for p, y in zip(image_paths, labels):
            if per_class_count.get(y, 0) < 2:
                sub_paths.append(p)
                sub_labels.append(y)
                per_class_count[y] = per_class_count.get(y, 0) + 1
        image_paths, labels = sub_paths, sub_labels
        cfg["dataset"]["n_splits"] = 2
        print(f"[SMOKE TEST] Subsampled to {len(image_paths)} images (2 per class).")
    else:
        audit_path = Path(cfg["output"].get("metadata_dir", "data/metadata")) / "dataset_audit.json"
        groups = _load_duplicate_groups(audit_path, image_paths)
        if groups is not None:
            print(f"Loaded duplicate-aware visual groups ({len(set(groups))} unique groups) for StratifiedGroupKFold.")

    cache_path = (
        None
        if args.smoke_test
        else Path(cfg["output"]["experiments_dir"]) / "raw_features_28d_cache.npz"
    )
    print("Extracting / loading raw 28-D handcrafted features...")
    t0 = time.time()
    raw_features = precompute_raw_features(image_paths, cache_path=cache_path)
    print(f"28-D features ready ({raw_features.shape}) in {time.time() - t0:.1f}s.")

    folds = get_stratified_folds(
        image_paths=image_paths,
        labels=labels,
        n_splits=int(cfg["dataset"]["n_splits"]),
        seed=int(cfg["dataset"]["seed"]),
        groups=groups,
    )

    if args.smoke_test:
        selected_folds = [0]
    elif args.folds.lower() == "all":
        selected_folds = list(range(len(folds)))
    else:
        selected_folds = [int(x.strip()) for x in args.folds.split(",") if x.strip()]

    backbone_tag = cfg["model"]["backbone"].split(".")[0]
    run_name = f"{backbone_tag}_A{cfg['model']['tier']}" + ("_smoke" if args.smoke_test else "")
    run_dir = Path(cfg["output"]["experiments_dir"]) / run_name
    run_dir.mkdir(parents=True, exist_ok=True)

    backbone_lower = cfg["model"]["backbone"].lower()
    global_size = (
        224
        if ("swin" in backbone_lower and "224" in backbone_lower)
        else int(cfg["dataset"]["global_image_size"])
    )

    resolved_views_cache: Optional[Path] = None
    if args.views_cache_dir and not args.smoke_test:
        print(f"Preparing lossless multi-scale view cache ({global_size}px + 4x224px)...")
        tc = time.time()
        resolved_views_cache = precompute_multiscale_views_cache(
            image_paths=image_paths,
            cache_dir=args.views_cache_dir,
            global_size=global_size,
            patch_canvas_size=int(cfg["dataset"]["patch_canvas_size"]),
            patch_window_size=int(cfg["dataset"]["patch_window_size"]),
            patch_stride=int(cfg["dataset"]["patch_stride"]),
            patch_encoder_size=int(cfg["dataset"]["patch_encoder_size"]),
        )
        print(f"View cache ready in {time.time() - tc:.1f}s -> {resolved_views_cache}")

    fold_results: List[Dict[str, Any]] = []
    for fold_idx in selected_folds:
        fold_dir = run_dir / f"fold_{fold_idx}"
        existing_metrics = fold_dir / "metrics.json"
        existing_oof = fold_dir / "oof_predictions.npz"
        existing_ckpt = fold_dir / f"fold_{fold_idx}_best.pt"
        if (
            not args.smoke_test
            and existing_metrics.exists()
            and existing_oof.exists()
            and existing_ckpt.exists()
        ):
            with existing_metrics.open("r", encoding="utf-8") as f:
                res = json.load(f)
            res["checkpoint_path"] = str(existing_ckpt)
            print(
                f"[Fold {fold_idx}] Already completed on disk — auto-resuming "
                f"(Acc={res['accuracy']:.2f}%, MacroF1={res['macro_f1']:.4f})."
            )
            fold_results.append(res)
            continue

        train_idx, val_idx = folds[fold_idx]
        res = train_single_fold(
            fold_idx=fold_idx,
            train_idx=train_idx,
            val_idx=val_idx,
            image_paths=image_paths,
            labels=labels,
            raw_features=raw_features,
            class_mapping=class_mapping,
            cfg=cfg,
            device=device,
            run_dir=run_dir,
            use_amp=bool(args.amp),
            views_cache_dir=resolved_views_cache,
        )
        fold_results.append(res)

    accs = [r["accuracy"] for r in fold_results]
    f1s = [r["macro_f1"] for r in fold_results]
    eces = [r["ece_after_calibration"] for r in fold_results]

    summary = {
        "backbone": cfg["model"]["backbone"],
        "tier": cfg["model"]["tier"],
        "num_images": len(image_paths),
        "num_folds_run": len(fold_results),
        "accuracy_mean": float(np.mean(accs)),
        "accuracy_std": float(np.std(accs)),
        "macro_f1_mean": float(np.mean(f1s)),
        "macro_f1_std": float(np.std(f1s)),
        "ece_mean": float(np.mean(eces)),
        "folds": fold_results,
    }
    with (run_dir / "cv_summary.json").open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print("\n" + "=" * 60)
    print(f"CV SUMMARY ({run_name})")
    print(f"  Accuracy : {summary['accuracy_mean']:.2f}% +/- {summary['accuracy_std']:.2f}%")
    print(f"  Macro F1 : {summary['macro_f1_mean']:.4f} +/- {summary['macro_f1_std']:.4f}")
    print(f"  ECE      : {summary['ece_mean']:.4f}")
    print("=" * 60)

    best_fold = max(fold_results, key=lambda r: r["macro_f1"])
    export_dir = Path(cfg["output"]["export_dir"])
    export_dir.mkdir(parents=True, exist_ok=True)
    export_ckpt = export_dir / "best_model.pt"
    best_ckpt_data = torch.load(best_fold["checkpoint_path"], map_location="cpu", weights_only=False)
    torch.save(best_ckpt_data, export_ckpt)
    print(f"Exported best inference bundle (Fold {best_fold['fold']}) -> {export_ckpt}")


if __name__ == "__main__":
    main()
