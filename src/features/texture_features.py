"""Multi-scale texture and stroke feature extraction (10 features).

Distinguishes fine artistic stroke techniques (Gond stippling, Madhubani hatching,
Kalighat smooth washes) using Shannon entropy, 64-level 4-angle GLCM statistics,
and unpainted canvas ratio.
"""

from __future__ import annotations

from typing import Dict

import cv2
import numpy as np

try:
    from skimage.feature import graycomatrix, graycoprops  # type: ignore[import-not-found]

    _HAS_SKIMAGE = True
except ImportError:
    _HAS_SKIMAGE = False


TEXTURE_FEATURE_NAMES = [
    "texture_entropy",
    "glcm_contrast_0",
    "glcm_contrast_45",
    "glcm_contrast_90",
    "glcm_contrast_135",
    "glcm_homogeneity",
    "glcm_energy",
    "glcm_dissimilarity",
    "glcm_correlation",
    "empty_space_ratio",
]

_GLCM_ANGLES = [0.0, np.pi / 4.0, np.pi / 2.0, 3.0 * np.pi / 4.0]


def _shannon_entropy(gray_img: np.ndarray) -> float:
    hist, _ = np.histogram(gray_img.ravel(), bins=256, range=(0, 256))
    total = float(hist.sum())
    if total <= 0:
        return 0.0
    probs = hist / total
    probs = probs[probs > 0]
    return float(-np.sum(probs * np.log2(probs)))


def _empty_space_ratio(gray_img: np.ndarray, grad_threshold: float = 15.0) -> float:
    """Estimate fraction of flat, unpainted canvas using Sobel gradient magnitude."""
    gx = cv2.Sobel(gray_img, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray_img, cv2.CV_32F, 0, 1, ksize=3)
    mag = cv2.magnitude(gx, gy)
    return float(np.mean(mag < grad_threshold))


def _numpy_glcm_props(quantized: np.ndarray, levels: int = 64):
    """Exact pure-NumPy fallback for 4-angle symmetric normalized GLCM properties."""
    offsets = [(0, 1), (-1, 1), (-1, 0), (-1, -1)]  # 0, 45, 90, 135 deg
    idx = np.arange(levels, dtype=np.float64)
    ii, jj = np.meshgrid(idx, idx, indexing="ij")
    diff = ii - jj
    abs_diff = np.abs(diff)
    sq_diff = diff * diff

    contrasts, homogs, energies, dissims, corrs = [], [], [], [], []
    h, w = quantized.shape
    for dy, dx in offsets:
        r0 = max(0, -dy)
        r1 = min(h, h - dy)
        c0 = max(0, -dx)
        c1 = min(w, w - dx)
        a = quantized[r0:r1, c0:c1].ravel()
        b = quantized[r0 + dy : r1 + dy, c0 + dx : c1 + dx].ravel()
        mat = np.zeros((levels, levels), dtype=np.float64)
        np.add.at(mat, (a, b), 1.0)
        mat = mat + mat.T
        total = mat.sum()
        if total > 0:
            mat /= total

        contrasts.append(float(np.sum(mat * sq_diff)))
        homogs.append(float(np.sum(mat / (1.0 + sq_diff))))
        energies.append(float(np.sqrt(np.sum(mat * mat))))
        dissims.append(float(np.sum(mat * abs_diff)))

        mu_i = np.sum(ii * mat)
        mu_j = np.sum(jj * mat)
        sig_i = np.sqrt(np.sum(((ii - mu_i) ** 2) * mat))
        sig_j = np.sqrt(np.sum(((jj - mu_j) ** 2) * mat))
        denom = sig_i * sig_j
        corrs.append(float(np.sum(((ii - mu_i) * (jj - mu_j)) * mat) / denom) if denom > 1e-12 else 1.0)

    return (
        np.array(contrasts, dtype=np.float64),
        float(np.mean(homogs)),
        float(np.mean(energies)),
        float(np.mean(dissims)),
        float(np.mean(corrs)),
    )


def extract_texture_features(gray_img: np.ndarray) -> Dict[str, float]:
    """Compute 10 texture features from a grayscale uint8 image (H, W)."""
    if gray_img.ndim != 2:
        raise ValueError(f"Expected 2D grayscale image, got shape {gray_img.shape}")

    # Resize large images to max 512px on long side for consistent, fast GLCM computation
    h, w = gray_img.shape
    max_side = max(h, w)
    if max_side > 512:
        scale = 512.0 / max_side
        work_gray = cv2.resize(
            gray_img,
            (max(16, int(w * scale)), max(16, int(h * scale))),
            interpolation=cv2.INTER_AREA,
        )
    else:
        work_gray = gray_img

    texture_entropy = _shannon_entropy(work_gray)

    # Quantize to 64 gray levels (gray // 4), distance=1, 4 angles, symmetric & normalized
    quantized = (work_gray // 4).astype(np.uint8)
    if _HAS_SKIMAGE:
        glcm = graycomatrix(
            quantized,
            distances=[1],
            angles=_GLCM_ANGLES,
            levels=64,
            symmetric=True,
            normed=True,
        )
        contrast = graycoprops(glcm, "contrast")[0]  # shape (4,)
        homogeneity = float(np.mean(graycoprops(glcm, "homogeneity")[0]))
        energy = float(np.mean(graycoprops(glcm, "energy")[0]))
        dissimilarity = float(np.mean(graycoprops(glcm, "dissimilarity")[0]))
        correlation = float(np.mean(graycoprops(glcm, "correlation")[0]))
    else:
        contrast, homogeneity, energy, dissimilarity, correlation = _numpy_glcm_props(
            quantized, levels=64
        )

    empty_space = _empty_space_ratio(work_gray)

    return {
        "texture_entropy": texture_entropy,
        "glcm_contrast_0": float(contrast[0]),
        "glcm_contrast_45": float(contrast[1]),
        "glcm_contrast_90": float(contrast[2]),
        "glcm_contrast_135": float(contrast[3]),
        "glcm_homogeneity": homogeneity,
        "glcm_energy": energy,
        "glcm_dissimilarity": dissimilarity,
        "glcm_correlation": correlation,
        "empty_space_ratio": empty_space,
    }
