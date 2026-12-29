"""Unified 28-dimensional handcrafted aesthetic feature extractor.

Combines:
- 10 Color Palette features (`color_features.py`)
- 10 Multi-Scale Texture & Stroke features (`texture_features.py`)
-  8 Shape & Geometric Symmetry features (`shape_features.py`)

Note: Feature standardization (Z-score) is NEVER fit across the entire dataset here.
It is fit strictly inside each training fold in `src/dataset/` and `src/training/`.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Dict, List

import cv2
import numpy as np
import pandas as pd
from PIL import Image, ImageOps

from src.features.color_features import COLOR_FEATURE_NAMES, extract_color_features
from src.features.shape_features import SHAPE_FEATURE_NAMES, extract_shape_features
from src.features.texture_features import TEXTURE_FEATURE_NAMES, extract_texture_features


FEATURE_NAMES: List[str] = (
    COLOR_FEATURE_NAMES + TEXTURE_FEATURE_NAMES + SHAPE_FEATURE_NAMES
)
NUM_HANDCRAFTED_FEATURES: int = len(FEATURE_NAMES)  # 28

# Primary supported extensions per Frozen Research Flow v2 (951 candidate archive images)
VALID_IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}


def load_rgb_image(image_path: str | Path) -> np.ndarray:
    """Load an image with EXIF orientation applied and return an RGB uint8 array."""
    with Image.open(image_path) as img:
        img = ImageOps.exif_transpose(img)
        if img.mode == "P" and "transparency" in img.info:
            img = img.convert("RGBA")
        return np.asarray(img.convert("RGB"), dtype=np.uint8)


def extract_28_features_dict(rgb_img: np.ndarray) -> Dict[str, float]:
    """Extract all 28 handcrafted aesthetic features as a named dictionary."""
    if rgb_img.dtype != np.uint8:
        rgb_img = np.clip(rgb_img, 0, 255).astype(np.uint8)
    gray_img = cv2.cvtColor(rgb_img, cv2.COLOR_RGB2GRAY)

    features: Dict[str, float] = {}
    features.update(extract_color_features(rgb_img))
    features.update(extract_texture_features(gray_img))
    features.update(extract_shape_features(gray_img))

    # Guard against NaN / Inf values
    for k, v in features.items():
        if not np.isfinite(v):
            features[k] = 0.0
    return features


def extract_28_features_from_rgb(rgb_img: np.ndarray) -> np.ndarray:
    """Extract all 28 handcrafted features as an ordered float32 vector of shape (28,)."""
    feat_dict = extract_28_features_dict(rgb_img)
    vec = np.array([feat_dict[name] for name in FEATURE_NAMES], dtype=np.float32)
    return np.nan_to_num(vec, nan=0.0, posinf=0.0, neginf=0.0)


def extract_28_features_from_path(image_path: str | Path) -> np.ndarray:
    """Load an image from disk and return its 28-D handcrafted feature vector."""
    rgb = load_rgb_image(image_path)
    return extract_28_features_from_rgb(rgb)


def generate_feature_table(
    root_dir: str = "data/raw",
    output_csv: str = "data/features_28d.csv",
) -> pd.DataFrame:
    """Scan raw dataset folders and export raw (unnormalized) 28-D features to CSV.

    Useful for EDA, ANOVA/Kruskal-Wallis validation, and precomputing features.
    """
    records = []
    root = Path(root_dir)
    if not root.exists():
        raise FileNotFoundError(f"Dataset directory not found: {root}")

    for class_dir in sorted(root.iterdir()):
        if not class_dir.is_dir() or class_dir.name.startswith("."):
            continue
        for img_file in sorted(class_dir.iterdir()):
            if img_file.name.startswith("."):
                continue
            if img_file.suffix.lower() not in VALID_IMAGE_EXTENSIONS:
                continue
            try:
                rgb = load_rgb_image(img_file)
                feats = extract_28_features_dict(rgb)
                feats["image_path"] = str(img_file)
                feats["label"] = class_dir.name
                records.append(feats)
            except Exception as exc:
                print(f"[WARN] Skipping {img_file}: {exc}")

    df = pd.DataFrame(records)
    os.makedirs(Path(output_csv).parent, exist_ok=True)
    df.to_csv(output_csv, index=False)
    print(f"Extracted {len(FEATURE_NAMES)} features for {len(df)} images -> {output_csv}")
    return df


if __name__ == "__main__":
    generate_feature_table()
