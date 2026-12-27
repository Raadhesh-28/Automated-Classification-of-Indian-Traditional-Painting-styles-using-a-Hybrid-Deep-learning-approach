"""Color palette feature extraction (10 features).

Isolates regional pigment systems (e.g., Kerala Panchavarna, Pichwai jewel tones,
Kangra pastel washes) using RGB statistics and HSV hue/saturation descriptors.
"""

from __future__ import annotations

from typing import Dict

import cv2
import numpy as np


COLOR_FEATURE_NAMES = [
    "mean_r",
    "mean_g",
    "mean_b",
    "std_r",
    "std_g",
    "std_b",
    "color_variance",
    "mean_hue",
    "mean_saturation",
    "warm_hue_ratio",
]


def extract_color_features(rgb_img: np.ndarray) -> Dict[str, float]:
    """Compute 10 color palette features from an RGB uint8 image (H, W, 3)."""
    if rgb_img.ndim != 3 or rgb_img.shape[2] != 3:
        raise ValueError(f"Expected RGB image with shape (H, W, 3), got {rgb_img.shape}")

    rgb_f = rgb_img.astype(np.float32)

    mean_r = float(np.mean(rgb_f[:, :, 0]))
    mean_g = float(np.mean(rgb_f[:, :, 1]))
    mean_b = float(np.mean(rgb_f[:, :, 2]))

    std_r = float(np.std(rgb_f[:, :, 0]))
    std_g = float(np.std(rgb_f[:, :, 1]))
    std_b = float(np.std(rgb_f[:, :, 2]))

    color_variance = float(np.var(rgb_f))

    # OpenCV HSV: H in [0, 179], S in [0, 255], V in [0, 255]
    hsv = cv2.cvtColor(rgb_img, cv2.COLOR_RGB2HSV)
    h_cv = hsv[:, :, 0]
    s_cv = hsv[:, :, 1]

    mean_hue = float(np.mean(h_cv.astype(np.float32) * 2.0))  # [0, 358] degrees
    mean_saturation = float(np.mean(s_cv.astype(np.float32) / 255.0))

    # Frozen Eq. 4: circular red wrap-around in OpenCV HSV:
    # ((0 <= H <= 30) OR (165 <= H <= 179)) AND (S >= 40)  -> [0, 60] U [330, 360] deg
    warm_mask = ((h_cv <= 30) | (h_cv >= 165)) & (s_cv >= 40)
    warm_hue_ratio = float(np.mean(warm_mask))

    return {
        "mean_r": mean_r,
        "mean_g": mean_g,
        "mean_b": mean_b,
        "std_r": std_r,
        "std_g": std_g,
        "std_b": std_b,
        "color_variance": color_variance,
        "mean_hue": mean_hue,
        "mean_saturation": mean_saturation,
        "warm_hue_ratio": warm_hue_ratio,
    }
