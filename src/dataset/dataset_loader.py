"""Multi-scale dataset loader with leakage-aware Stratified 5-Fold CV.

Aligned to Frozen Research Flow (v2) & IEEE Paper:
- Primary supported extensions: .jpg, .jpeg, .png, .webp (951 images)
- Supports StratifiedGroupKFold when duplicate/source groups are provided
- Fits StandardScaler strictly on each training fold
- Global view: EXIF-corrected & letterboxed to 384x384 (224x224 for Swin-T)
- Local patches: 4 deterministic 112x112 crops from 448x448 canvas -> 224x224
- Art-safe augmentations applied ONLY to training split
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
from PIL import Image, ImageOps
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

from src.dataset.patch_extractor import extract_multiscale_views, letterbox_image
from src.features.extract_features import (
    NUM_HANDCRAFTED_FEATURES,
    VALID_IMAGE_EXTENSIONS,
    extract_28_features_from_rgb,
    load_rgb_image,
)


IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


def scan_dataset(
    root_dir: str | Path,
    mapping_file: str | Path,
) -> Tuple[List[str], List[int], Dict[str, int]]:
    """Scan class folders for primary supported formats (JPG/JPEG/PNG/WEBP)."""
    with open(mapping_file, "r", encoding="utf-8") as f:
        class_mapping: Dict[str, int] = json.load(f)

    image_paths: List[str] = []
    labels: List[int] = []

    root = Path(root_dir)
    if not root.exists():
        raise FileNotFoundError(f"Dataset root directory not found: {root}")

    for class_name in sorted(os.listdir(root)):
        if class_name.startswith("."):
            continue
        class_path = root / class_name
        if not class_path.is_dir() or class_name not in class_mapping:
            continue

        label = int(class_mapping[class_name])
        for file_name in sorted(os.listdir(class_path)):
            if file_name.startswith("."):
                continue
            ext = Path(file_name).suffix.lower()
            if ext in VALID_IMAGE_EXTENSIONS:
                image_paths.append(str(class_path / file_name))
                labels.append(label)

    return image_paths, labels, class_mapping


def get_stratified_folds(
    image_paths: List[str],
    labels: List[int],
    n_splits: int = 5,
    seed: int = 42,
    groups: Optional[List[int]] = None,
) -> List[Tuple[np.ndarray, np.ndarray]]:
    """Return deterministic Stratified (or StratifiedGroup) K-Fold index splits."""
    X_dummy = np.zeros(len(image_paths))
    y = np.array(labels)
    if groups is not None and len(set(groups)) >= n_splits:
        sgkf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
        return [(tr, va) for tr, va in sgkf.split(X_dummy, y, groups=np.array(groups))]
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    return [(tr, va) for tr, va in skf.split(X_dummy, y)]


def precompute_raw_features(
    image_paths: List[str],
    cache_path: Optional[str | Path] = None,
) -> np.ndarray:
    """Compute raw (unnormalized) 28-D feature matrix (N, 28) with optional disk cache."""
    if cache_path is not None and Path(cache_path).exists():
        data = np.load(cache_path, allow_pickle=True)
        cached_paths = list(data["image_paths"])
        if cached_paths == image_paths:
            return data["features"].astype(np.float32)

    feats = np.zeros((len(image_paths), NUM_HANDCRAFTED_FEATURES), dtype=np.float32)
    for idx, path in enumerate(image_paths):
        rgb = load_rgb_image(path)
        feats[idx] = extract_28_features_from_rgb(rgb)

    if cache_path is not None:
        Path(cache_path).parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            cache_path,
            image_paths=np.array(image_paths, dtype=object),
            features=feats,
        )
    return feats


def build_view_transform(is_train: bool = False):
    """Art-safe tensor transform (images are already letterboxed/sized)."""
    if is_train:
        return transforms.Compose(
            [
                transforms.RandomHorizontalFlip(p=0.5),
                transforms.RandomRotation(degrees=10),
                transforms.ColorJitter(brightness=0.1, contrast=0.1),
                transforms.ToTensor(),
                transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
            ]
        )
    return transforms.Compose(
        [
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ]
    )


class MultiScaleArtDataset(Dataset):
    """Dataset returning (global_tensor, patches_tensor, handcrafted_tensor, label)."""

    def __init__(
        self,
        image_paths: List[str],
        labels: List[int],
        handcrafted_features: np.ndarray,
        global_size: int = 384,
        patch_canvas_size: int = 448,
        patch_window_size: int = 112,
        patch_stride: int = 56,
        patch_encoder_size: int = 224,
        use_multi_scale: bool = True,
        is_train: bool = False,
        handcrafted_noise_std: float = 0.0,
    ):
        assert len(image_paths) == len(labels) == len(handcrafted_features)
        self.image_paths = image_paths
        self.labels = labels
        self.handcrafted_features = handcrafted_features.astype(np.float32)
        self.global_size = global_size
        self.patch_canvas_size = patch_canvas_size
        self.patch_window_size = patch_window_size
        self.patch_stride = patch_stride
        self.patch_encoder_size = patch_encoder_size
        self.use_multi_scale = use_multi_scale
        self.is_train = is_train
        self.handcrafted_noise_std = handcrafted_noise_std

        self.view_transform = build_view_transform(is_train=is_train)

    def __len__(self) -> int:
        return len(self.image_paths)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, int]:
        img_path = self.image_paths[idx]
        with Image.open(img_path) as img:
            rgb_pil = ImageOps.exif_transpose(img).convert("RGB")

        if self.use_multi_scale:
            global_pil, patches_pil, _ = extract_multiscale_views(
                rgb_pil,
                global_size=self.global_size,
                canvas_size=self.patch_canvas_size,
                window_size=self.patch_window_size,
                stride=self.patch_stride,
                patch_encoder_size=self.patch_encoder_size,
            )
            global_tensor = self.view_transform(global_pil)
            patches_tensor = torch.stack(
                [self.view_transform(p) for p in patches_pil], dim=0
            )
        else:
            global_pil, _ = letterbox_image(rgb_pil, target_size=self.global_size)
            global_tensor = self.view_transform(global_pil)
            patches_tensor = torch.empty((0, 3, self.patch_encoder_size, self.patch_encoder_size))

        hand_vec = self.handcrafted_features[idx].copy()
        if self.is_train and self.handcrafted_noise_std > 0.0:
            hand_vec = hand_vec + np.random.normal(
                0.0, self.handcrafted_noise_std, size=hand_vec.shape
            ).astype(np.float32)

        hand_tensor = torch.from_numpy(hand_vec)
        label = int(self.labels[idx])
        return global_tensor, patches_tensor, hand_tensor, label


def create_fold_dataloaders(
    image_paths: List[str],
    labels: List[int],
    raw_features: np.ndarray,
    train_idx: np.ndarray,
    val_idx: np.ndarray,
    batch_size: int = 16,
    global_size: int = 384,
    patch_canvas_size: int = 448,
    patch_window_size: int = 112,
    patch_stride: int = 56,
    patch_encoder_size: int = 224,
    use_multi_scale: bool = True,
    handcrafted_noise_std: float = 0.05,
    num_workers: int = 2,
    pin_memory: bool = True,
) -> Tuple[DataLoader, DataLoader, StandardScaler, np.ndarray]:
    """Create train/val DataLoaders with StandardScaler fit STRICTLY on train_idx.

    Returns (train_loader, val_loader, scaler, train_feats_scaled).
    """
    scaler = StandardScaler()
    train_feats = scaler.fit_transform(raw_features[train_idx]).astype(np.float32)
    val_feats = scaler.transform(raw_features[val_idx]).astype(np.float32)

    train_paths = [image_paths[i] for i in train_idx]
    val_paths = [image_paths[i] for i in val_idx]
    train_labels = [labels[i] for i in train_idx]
    val_labels = [labels[i] for i in val_idx]

    train_ds = MultiScaleArtDataset(
        image_paths=train_paths,
        labels=train_labels,
        handcrafted_features=train_feats,
        global_size=global_size,
        patch_canvas_size=patch_canvas_size,
        patch_window_size=patch_window_size,
        patch_stride=patch_stride,
        patch_encoder_size=patch_encoder_size,
        use_multi_scale=use_multi_scale,
        is_train=True,
        handcrafted_noise_std=handcrafted_noise_std,
    )
    val_ds = MultiScaleArtDataset(
        image_paths=val_paths,
        labels=val_labels,
        handcrafted_features=val_feats,
        global_size=global_size,
        patch_canvas_size=patch_canvas_size,
        patch_window_size=patch_window_size,
        patch_stride=patch_stride,
        patch_encoder_size=patch_encoder_size,
        use_multi_scale=use_multi_scale,
        is_train=False,
        handcrafted_noise_std=0.0,
    )

    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=pin_memory,
        drop_last=False,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
        drop_last=False,
    )
    return train_loader, val_loader, scaler, train_feats
