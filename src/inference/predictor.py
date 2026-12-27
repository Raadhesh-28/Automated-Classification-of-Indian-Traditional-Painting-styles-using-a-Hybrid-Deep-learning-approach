"""End-to-end inference engine implementing Algorithm 1 for FastAPI & CLI use.

Loads a single exported checkpoint (`models/exported/best_model.pt`) containing
weights, fold-trained scaler parameters, temperature calibration, and guardrails.
Returns calibrated predictions, archival review status, Adaptive Gate ratio,
multi-scale patch attention weights, Grad-CAM++ overlay, KernelSHAP attributions,
and strictly separated verified cultural metadata.
"""

from __future__ import annotations

import base64
import io
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

import numpy as np
import torch
from PIL import Image, ImageOps

from src.dataset.dataset_loader import build_view_transform
from src.dataset.patch_extractor import extract_multiscale_views, letterbox_image
from src.features.extract_features import extract_28_features_from_rgb
from src.models.gated_fusion import AdaptiveGatedFusionModel
from src.utils.config import invert_class_mapping
from src.xai.gradcam_pp import (
    GradCAMPlusPlus,
    overlay_cam_on_rgb,
    perturbation_faithfulness_test,
)
from src.xai.shap_explainer import compute_handcrafted_shap


CULTURAL_METADATA: Dict[str, Dict[str, Any]] = {
    "warli_painting": {
        "display_name": "Warli Painting",
        "region": "Maharashtra (Thane & Palghar districts)",
        "origin_period": "c. 2500–3000 BCE (Tribal tradition)",
        "pigments": "Rice paste white pigment on mud-ochre / cow-dung terracotta walls",
        "signature_motifs": "Geometric triangles (humans/animals), Tarpa circle dance, rhythmic stick figures",
    },
    "pichwai_painting": {
        "display_name": "Pichwai Painting",
        "region": "Nathdwara, Rajasthan",
        "origin_period": "17th Century CE (Pushtimarg tradition)",
        "pigments": "Rich stone & mineral jewel tones (deep indigo, emerald, crimson, gold leaf) on cloth",
        "signature_motifs": "Shrinathji (Lord Krishna), ornate lotus-pond borders, cows, peacocks, festive hangings",
    },
    "mandana_art_drawing": {
        "display_name": "Mandana Art",
        "region": "Rajasthan & Madhya Pradesh",
        "origin_period": "Ancient folk floor & wall ritual art",
        "pigments": "Chalk white (khadiya) over red ochre (geru) earth backgrounds",
        "signature_motifs": "High radial & diagonal geometric symmetry, hexagonal mandalas, auspicious grids",
    },
    "madhubani_painting": {
        "display_name": "Madhubani (Mithila) Painting",
        "region": "Mithila region, Bihar & Southern Nepal",
        "origin_period": "Ancient lineage (documented from 7th Century CE)",
        "pigments": "Natural botanical dyes (turmeric, indigo, lampblack, vermilion) with double-line outlines",
        "signature_motifs": "Dense floral/geometric borders, zero empty space, Kachni hatching & Bharni fills, fish/peacocks",
    },
    "kerala_mural": {
        "display_name": "Kerala Mural Painting",
        "region": "Kerala (Temple & Palace frescoes)",
        "origin_period": "9th–18th Century CE",
        "pigments": "Panchavarna five-color palette (ochre-red, ochre-yellow, green, white, black)",
        "signature_motifs": "Ornate crowns, expressive lotus eyes, shaded volumetric contours, Hindu mythological narratives",
    },
    "kangra_painting": {
        "display_name": "Kangra Miniature Painting",
        "region": "Kangra Valley, Himachal Pradesh (Pahari school)",
        "origin_period": "Mid-18th Century CE",
        "pigments": "Soft pastel mineral washes, delicate gold highlights on hand-burnished paper",
        "signature_motifs": "Lyrical fluid linework, verdant Himalayan landscapes, Radha-Krishna romantic themes",
    },
    "kalighat_painting": {
        "display_name": "Kalighat Painting",
        "region": "Kolkata (Kalighat Temple), West Bengal",
        "origin_period": "19th Century CE",
        "pigments": "Bold watercolor washes on mill-made paper with sweeping charcoal/ink contours",
        "signature_motifs": "Large unpainted neutral backgrounds, bold single-stroke shading, deities and social satire",
    },
    "gond_painting": {
        "display_name": "Gond Painting",
        "region": "Madhya Pradesh (Pardhan Gond community)",
        "origin_period": "Ancient tribal tradition (modernized 1980s)",
        "pigments": "Vibrant contrasting hues filled with intricate fine ink patterns",
        "signature_motifs": "Signature micro-stippling, dashes, fish-scales, and rhythmic lines filling nature & wildlife forms",
    },
}

VIEW_LABELS = [
    "Global Canvas",
    "Center Motif",
    "High-Edge Detail",
    "Border / Frame",
    "Complementary Region",
]


def _rgb_to_base64_png(rgb_img: np.ndarray) -> str:
    pil_img = Image.fromarray(rgb_img.astype(np.uint8))
    buf = io.BytesIO()
    pil_img.save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


class ArtStylePredictor:
    """Thread-safe inference wrapper for the Adaptive Gated Feature Fusion model."""

    def __init__(
        self,
        checkpoint_path: str | Path = "models/exported/best_model.pt",
        device: Optional[str] = None,
    ):
        self.checkpoint_path = Path(checkpoint_path)
        if not self.checkpoint_path.exists():
            raise FileNotFoundError(f"Model checkpoint not found: {self.checkpoint_path}")

        if device is not None:
            self.device = torch.device(device)
        elif torch.cuda.is_available():
            self.device = torch.device("cuda")
        elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            self.device = torch.device("mps")
        else:
            self.device = torch.device("cpu")

        ckpt = torch.load(self.checkpoint_path, map_location=self.device, weights_only=False)
        self.model_cfg: Dict[str, Any] = ckpt["model_config"]
        self.class_mapping: Dict[str, int] = ckpt["class_mapping"]
        self.id_to_class: Dict[int, str] = invert_class_mapping(self.class_mapping)
        self.scaler_mean = np.array(ckpt["scaler_mean"], dtype=np.float32)
        self.scaler_scale = np.array(ckpt["scaler_scale"], dtype=np.float32)
        self.scaler_scale = np.where(self.scaler_scale == 0.0, 1.0, self.scaler_scale)
        self.shap_background = (
            np.array(ckpt["shap_background"], dtype=np.float32)
            if "shap_background" in ckpt
            else None
        )
        self.temperature = float(ckpt.get("temperature", 1.0))
        self.guardrails = ckpt.get(
            "guardrails", {"min_confidence": 0.60, "min_margin": 0.15}
        )

        self.model = AdaptiveGatedFusionModel(
            backbone_name=self.model_cfg["backbone_name"],
            pretrained=False,
            num_classes=self.model_cfg["num_classes"],
            num_handcrafted=self.model_cfg["num_handcrafted"],
            proj_dim=self.model_cfg["proj_dim"],
            tier=self.model_cfg["tier"],
            use_attention_pooling=self.model_cfg["use_attention_pooling"],
            dropout=self.model_cfg["dropout"],
        ).to(self.device)
        self.model.load_state_dict(ckpt["model_state_dict"])
        self.model.eval()

        self.view_transform = build_view_transform(is_train=False)
        self.gradcam = GradCAMPlusPlus(self.model)

    def predict(
        self,
        image: Union[str, Path, Image.Image],
        include_xai: bool = True,
        shap_samples: int = 100,
    ) -> Dict[str, Any]:
        """Run full Algorithm 1 inference and return a JSON-serializable result dict."""
        if isinstance(image, (str, Path)):
            with Image.open(image) as img:
                pil_img = ImageOps.exif_transpose(img).convert("RGB")
        else:
            pil_img = ImageOps.exif_transpose(image).convert("RGB")

        rgb_np = np.asarray(pil_img, dtype=np.uint8)
        global_size = int(self.model_cfg.get("global_image_size", 384))
        canvas_size = int(self.model_cfg.get("patch_canvas_size", 448))
        window_size = int(self.model_cfg.get("patch_window_size", 112))
        stride = int(self.model_cfg.get("patch_stride", 56))
        patch_size = int(self.model_cfg.get("patch_encoder_size", 224))

        # 1. Multi-scale preprocessing (384x384 letterboxed global + four 224x224 crops)
        if self.model_cfg.get("use_multi_scale", True):
            global_pil, patches_pil, patch_coords = extract_multiscale_views(
                pil_img,
                global_size=global_size,
                canvas_size=canvas_size,
                window_size=window_size,
                stride=stride,
                patch_encoder_size=patch_size,
            )
            global_tensor = self.view_transform(global_pil).unsqueeze(0).to(self.device)
            patches_tensor = (
                torch.stack([self.view_transform(p) for p in patches_pil], dim=0)
                .unsqueeze(0)
                .to(self.device)
            )
        else:
            global_pil, _ = letterbox_image(pil_img, target_size=global_size)
            global_tensor = self.view_transform(global_pil).unsqueeze(0).to(self.device)
            patches_tensor = None
            patch_coords = []

        # 2. Handcrafted 28-D feature extraction + train-fold Z-score scaling
        hand_raw = extract_28_features_from_rgb(rgb_np)
        hand_scaled = ((hand_raw - self.scaler_mean) / self.scaler_scale).astype(np.float32)
        hand_tensor = torch.from_numpy(hand_scaled).unsqueeze(0).to(self.device)  # (1, 28)

        # 3. Forward pass + Temperature-calibrated probabilities
        with torch.no_grad():
            details = self.model(
                global_tensor, patches_tensor, hand_tensor, return_details=True
            )
            logits = details["logits"]
            calibrated_probs = torch.softmax(logits / max(self.temperature, 1e-6), dim=-1)[0]
            probs_np = calibrated_probs.cpu().numpy()

        sorted_idx = np.argsort(probs_np)[::-1]
        top1_idx = int(sorted_idx[0])
        top2_idx = int(sorted_idx[1]) if len(sorted_idx) > 1 else top1_idx

        top1_conf = float(probs_np[top1_idx])
        top2_conf = float(probs_np[top2_idx])
        margin = top1_conf - top2_conf

        min_conf = float(self.guardrails.get("min_confidence", 0.60))
        min_margin = float(self.guardrails.get("min_margin", 0.15))
        needs_review = (top1_conf < min_conf) or (margin < min_margin)

        pred_key = self.id_to_class[top1_idx]
        pred_meta = CULTURAL_METADATA.get(pred_key, {"display_name": pred_key})

        all_probs = [
            {
                "style_key": self.id_to_class[int(i)],
                "display_name": CULTURAL_METADATA.get(
                    self.id_to_class[int(i)], {"display_name": self.id_to_class[int(i)]}
                )["display_name"],
                "probability": float(probs_np[int(i)]),
            }
            for i in sorted_idx
        ]

        # Adaptive gate telemetry (deep vs handcrafted reliance)
        gate_mean = (
            float(details["gate_mean"][0].item())
            if details["gate_mean"] is not None
            else None
        )
        view_weights_list: List[Dict[str, Any]] = []
        if details["view_weights"] is not None:
            vw = details["view_weights"][0].cpu().numpy()
            for idx_v, weight_val in enumerate(vw):
                label = VIEW_LABELS[idx_v] if idx_v < len(VIEW_LABELS) else f"View {idx_v}"
                view_weights_list.append({"view": label, "weight": float(weight_val)})

        # 4. Explainability Suite (Grad-CAM++ on letterboxed global view & KernelSHAP)
        gradcam_b64: Optional[str] = None
        perturbation_metrics: Optional[Dict[str, float]] = None
        shap_attributions: List[Dict[str, Any]] = []
        if include_xai:
            cam_map = self.gradcam.generate(
                global_tensor=global_tensor,
                handcrafted_tensor=hand_tensor,
                target_class=top1_idx,
            )
            global_rgb_np = np.asarray(global_pil, dtype=np.uint8)
            overlay_rgb = overlay_cam_on_rgb(global_rgb_np, cam_map, alpha=0.45)
            gradcam_b64 = _rgb_to_base64_png(overlay_rgb)
            perturbation_metrics = perturbation_faithfulness_test(
                model=self.model,
                global_tensor=global_tensor,
                handcrafted_tensor=hand_tensor,
                target_class=top1_idx,
                cam_map=cam_map,
            )

            shap_attributions = compute_handcrafted_shap(
                model=self.model,
                f_deep=details["f_deep"],
                hand_scaled=hand_scaled,
                hand_raw=hand_raw,
                target_class=top1_idx,
                temperature=self.temperature,
                background_samples=self.shap_background,
                top_k=8,
                nsamples=shap_samples,
            )

        return {
            "automated_prediction": {
                "style_key": pred_key,
                "display_name": pred_meta["display_name"],
                "confidence": top1_conf,
                "second_best_style": self.id_to_class[top2_idx],
                "second_best_confidence": top2_conf,
                "confidence_margin": margin,
                "temperature": self.temperature,
                "probabilities": all_probs,
            },
            "archival_guardrail": {
                "requires_human_review": needs_review,
                "status": (
                    "Flagged: Human Archival Review Required"
                    if needs_review
                    else "Verified Automated Attribution"
                ),
                "thresholds": {
                    "min_confidence": min_conf,
                    "min_margin": min_margin,
                },
            },
            "fusion_telemetry": {
                "tier": self.model_cfg["tier"],
                "backbone": self.model_cfg["backbone_name"],
                "deep_stream_weight": gate_mean,
                "handcrafted_stream_weight": (
                    (1.0 - gate_mean) if gate_mean is not None else None
                ),
                "multi_scale_view_weights": view_weights_list,
                "patch_coordinates_448": patch_coords,
            },
            "explainability": {
                "gradcam_overlay_base64": gradcam_b64,
                "gradcam_perturbation": perturbation_metrics,
                "kernel_shap_top_features": shap_attributions,
            },
            "verified_cultural_metadata": pred_meta,
        }
