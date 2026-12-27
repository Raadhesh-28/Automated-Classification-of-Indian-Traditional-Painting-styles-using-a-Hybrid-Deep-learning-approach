"""KernelSHAP attribution for the 28-D handcrafted aesthetic feature stream."""

from __future__ import annotations

from typing import Any, Dict, List

import numpy as np
import torch

from src.features.extract_features import FEATURE_NAMES
from src.models.gated_fusion import AdaptiveGatedFusionModel


FEATURE_DISPLAY_NAMES: Dict[str, str] = {
    "mean_r": "Mean Red Channel",
    "mean_g": "Mean Green Channel",
    "mean_b": "Mean Blue Channel",
    "std_r": "Red Channel Spread",
    "std_g": "Green Channel Spread",
    "std_b": "Blue Channel Spread",
    "color_variance": "Global Color Variance",
    "mean_hue": "Mean Pigment Hue",
    "mean_saturation": "Mean Color Saturation",
    "warm_hue_ratio": "Warm Hue Ratio (Red/Orange/Yellow)",
    "texture_entropy": "Shannon Texture Entropy",
    "glcm_contrast_0": "GLCM Contrast (0° Horizontal)",
    "glcm_contrast_45": "GLCM Contrast (45° Diagonal)",
    "glcm_contrast_90": "GLCM Contrast (90° Vertical)",
    "glcm_contrast_135": "GLCM Contrast (135° Cross-Diag)",
    "glcm_homogeneity": "GLCM Surface Homogeneity",
    "glcm_energy": "GLCM Pattern Energy",
    "glcm_dissimilarity": "GLCM Neighborhood Dissimilarity",
    "glcm_correlation": "GLCM Directional Correlation",
    "empty_space_ratio": "Unpainted Canvas Ratio",
    "edge_density_low": "Fine Linework Edge Density",
    "edge_density_high": "Bold Structural Edge Density",
    "symmetry_horizontal": "Horizontal Axial Symmetry",
    "symmetry_vertical": "Vertical Axial Symmetry",
    "symmetry_diagonal": "Diagonal Radial Symmetry",
    "contour_count": "Closed Contour Count",
    "contour_mean_area": "Mean Contour Area",
    "contour_compactness": "Contour Angularity / Compactness",
}


def compute_handcrafted_shap(
    model: AdaptiveGatedFusionModel,
    f_deep: torch.Tensor,
    hand_scaled: np.ndarray,
    hand_raw: np.ndarray,
    target_class: int,
    temperature: float = 1.0,
    background_samples: np.ndarray | None = None,
    top_k: int = 8,
    nsamples: int = 120,
) -> List[Dict[str, Any]]:
    """Compute marginal log-odds SHAP attributions for the 28-D handcrafted stream.

    Uses a representative background sample drawn from the fold's training data
    (falling back to the zero mean vector if not provided).
    """
    device = f_deep.device
    f_deep_det = f_deep.detach()  # (1, D)
    x_instance = hand_scaled.reshape(1, -1).astype(np.float32)

    def _predict_target_logit(x_np: np.ndarray) -> np.ndarray:
        x_t = torch.tensor(x_np, dtype=torch.float32, device=device)
        f_rep = f_deep_det.expand(x_t.size(0), -1)
        with torch.no_grad():
            logits, _ = model.forward_from_embeddings(f_rep, x_t)
            scaled = logits / max(temperature, 1e-6)
        return scaled[:, target_class].cpu().numpy()

    if background_samples is not None and len(background_samples) > 0:
        background = np.asarray(background_samples, dtype=np.float32)
    else:
        background = np.zeros((1, x_instance.shape[1]), dtype=np.float32)

    try:
        import shap  # type: ignore[import-not-found]

        explainer = shap.KernelExplainer(_predict_target_logit, background)
        shap_vals = explainer.shap_values(x_instance, nsamples=nsamples, silent=True)
        shap_vec = np.asarray(shap_vals, dtype=np.float32).reshape(-1)
    except Exception:
        # Clean deterministic fallback: exact background-mean marginal ablation
        bg_mean = np.mean(background, axis=0)
        base_score = float(_predict_target_logit(x_instance)[0])
        shap_vec = np.zeros(x_instance.shape[1], dtype=np.float32)
        for i in range(x_instance.shape[1]):
            perturbed = x_instance.copy()
            perturbed[0, i] = bg_mean[i]
            shap_vec[i] = base_score - float(_predict_target_logit(perturbed)[0])

    entries: List[Dict[str, Any]] = []
    for idx, name in enumerate(FEATURE_NAMES):
        entries.append(
            {
                "feature": name,
                "label": FEATURE_DISPLAY_NAMES.get(name, name),
                "shap_value": float(shap_vec[idx]),
                "raw_value": float(hand_raw[idx]),
                "z_score": float(hand_scaled[idx]),
            }
        )

    entries.sort(key=lambda d: abs(d["shap_value"]), reverse=True)
    return entries[:top_k]
