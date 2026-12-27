"""Shape and geometric symmetry feature extraction (8 features).

Distinguishes radial geometric layouts (Mandana, Warli) from fluid narrative
compositions (Kangra, Kalighat) using dual-threshold Canny edge densities,
3-axis symmetry scores, and closed contour geometry.
"""

from __future__ import annotations

from typing import Dict

import cv2
import numpy as np


SHAPE_FEATURE_NAMES = [
    "edge_density_low",
    "edge_density_high",
    "symmetry_horizontal",
    "symmetry_vertical",
    "symmetry_diagonal",
    "contour_count",
    "contour_mean_area",
    "contour_compactness",
]


def _mse_symmetry(a: np.ndarray, b: np.ndarray) -> float:
    diff = a.astype(np.float32) - b.astype(np.float32)
    mse = float(np.mean(diff * diff))
    return float(max(0.0, 1.0 - (mse / (255.0 ** 2))))


def extract_shape_features(gray_img: np.ndarray) -> Dict[str, float]:
    """Compute 8 shape and geometric symmetry features from a grayscale uint8 image."""
    if gray_img.ndim != 2:
        raise ValueError(f"Expected 2D grayscale image, got shape {gray_img.shape}")

    h, w = gray_img.shape
    total_pixels = float(h * w) if (h * w) > 0 else 1.0

    # Dual Canny edge densities (fine interior linework vs. bold structural edges)
    edges_low = cv2.Canny(gray_img, 50, 150)
    edges_high = cv2.Canny(gray_img, 120, 250)
    edge_density_low = float(np.count_nonzero(edges_low) / total_pixels)
    edge_density_high = float(np.count_nonzero(edges_high) / total_pixels)

    # 3-axis symmetry (resize to square 256x256 for diagonal transpose consistency)
    sq = cv2.resize(gray_img, (256, 256), interpolation=cv2.INTER_AREA)
    symmetry_horizontal = _mse_symmetry(sq, cv2.flip(sq, 1))
    symmetry_vertical = _mse_symmetry(sq, cv2.flip(sq, 0))
    diag_main = _mse_symmetry(sq, sq.T)
    diag_anti = _mse_symmetry(sq, np.flipud(np.fliplr(sq)).T)
    symmetry_diagonal = 0.5 * (diag_main + diag_anti)

    # Contour statistics on low-threshold edge map
    contours, _ = cv2.findContours(edges_low, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    valid_areas = []
    compactness_vals = []
    min_area = 10.0
    for cnt in contours:
        area = float(cv2.contourArea(cnt))
        if area < min_area:
            continue
        perimeter = float(cv2.arcLength(cnt, True))
        valid_areas.append(area / total_pixels)  # normalized by image area
        compactness_vals.append(min((perimeter * perimeter) / max(area, 1e-6), 1e4))

    contour_count = float(len(valid_areas))
    contour_mean_area = float(np.mean(valid_areas)) if valid_areas else 0.0
    contour_compactness = float(np.mean(compactness_vals)) if compactness_vals else 0.0

    return {
        "edge_density_low": edge_density_low,
        "edge_density_high": edge_density_high,
        "symmetry_horizontal": symmetry_horizontal,
        "symmetry_vertical": symmetry_vertical,
        "symmetry_diagonal": symmetry_diagonal,
        "contour_count": contour_count,
        "contour_mean_area": contour_mean_area,
        "contour_compactness": contour_compactness,
    }
