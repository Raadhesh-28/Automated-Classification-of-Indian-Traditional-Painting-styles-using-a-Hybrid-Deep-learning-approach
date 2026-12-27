"""Pure-PyTorch Grad-CAM++ implementation for spatial saliency visualization."""

from __future__ import annotations

from typing import Optional

import cv2
import numpy as np
import torch
import torch.nn.functional as F

from src.models.gated_fusion import AdaptiveGatedFusionModel


class GradCAMPlusPlus:
    """Computes Grad-CAM++ saliency maps over the global RGB artwork tensor."""

    def __init__(self, model: AdaptiveGatedFusionModel):
        self.model = model
        self.target_layer = model.get_target_cam_layer()
        self._activations: Optional[torch.Tensor] = None
        self._gradients: Optional[torch.Tensor] = None

    def _save_activation(self, _module, _inp, output):
        self._activations = output.detach()

    def _save_gradient(self, _module, _grad_in, grad_out):
        self._gradients = grad_out[0].detach()

    def generate(
        self,
        global_tensor: torch.Tensor,
        handcrafted_tensor: torch.Tensor,
        target_class: int,
    ) -> np.ndarray:
        """Return normalized Grad-CAM++ heatmap in [0, 1] of shape (H, W).

        Args:
            global_tensor: (1, 3, H, W) normalized RGB tensor.
            handcrafted_tensor: (1, 28) standardized handcrafted vector.
            target_class: integer class index to explain.
        """
        self._activations = None
        self._gradients = None

        fwd_handle = self.target_layer.register_forward_hook(self._save_activation)
        bwd_handle = self.target_layer.register_full_backward_hook(self._save_gradient)

        was_training = self.model.training
        # Temporarily ensure backbone target layer parameters allow gradient flow
        orig_req_grad = [p.requires_grad for p in self.model.parameters()]
        try:
            self.model.eval()
            for p in self.model.parameters():
                p.requires_grad_(True)

            inp = global_tensor.clone().detach().requires_grad_(True)
            self.model.zero_grad(set_to_none=True)
            logits = self.model(inp, None, handcrafted_tensor)
            score = logits[0, target_class]
            score.backward()

            acts = self._activations
            grads = self._gradients
            if acts is None or grads is None:
                raise RuntimeError("Grad-CAM++ hooks did not capture activations/gradients.")

            # Handle NHWC layout (e.g., Swin) by converting to NCHW
            if acts.ndim == 4 and acts.shape[1] != grads.shape[1]:
                pass
            if acts.ndim == 4 and acts.shape[-1] > acts.shape[1] and acts.shape[1] <= 16:
                acts = acts.permute(0, 3, 1, 2)
                grads = grads.permute(0, 3, 1, 2)

            # Grad-CAM++ weighting formula (Chattopadhay et al., 2018)
            grads_sq = grads.pow(2)
            grads_cube = grads.pow(3)
            sum_acts = acts.sum(dim=(2, 3), keepdim=True)
            denom = 2.0 * grads_sq + sum_acts * grads_cube
            denom = torch.where(denom != 0.0, denom, torch.ones_like(denom) * 1e-7)
            alpha = grads_sq / denom
            weights = (alpha * F.relu(grads)).sum(dim=(2, 3), keepdim=True)

            cam = F.relu((weights * acts).sum(dim=1, keepdim=True))
            cam = F.interpolate(
                cam,
                size=(global_tensor.shape[2], global_tensor.shape[3]),
                mode="bilinear",
                align_corners=False,
            )
            cam_np = cam.squeeze().cpu().numpy()
            cam_min, cam_max = float(cam_np.min()), float(cam_np.max())
            if cam_max - cam_min > 1e-8:
                cam_np = (cam_np - cam_min) / (cam_max - cam_min)
            else:
                cam_np = np.zeros_like(cam_np)
            return cam_np.astype(np.float32)
        finally:
            fwd_handle.remove()
            bwd_handle.remove()
            for p, req in zip(self.model.parameters(), orig_req_grad):
                p.requires_grad_(req)
            if was_training:
                self.model.train()


def overlay_cam_on_rgb(
    rgb_img: np.ndarray,
    cam_map: np.ndarray,
    alpha: float = 0.45,
) -> np.ndarray:
    """Blend a [0, 1] Grad-CAM++ heatmap onto an RGB uint8 image."""
    h, w = rgb_img.shape[:2]
    cam_resized = cv2.resize(cam_map, (w, h), interpolation=cv2.INTER_LINEAR)
    cam_uint8 = np.uint8(np.clip(cam_resized * 255.0, 0, 255))
    heatmap_bgr = cv2.applyColorMap(cam_uint8, cv2.COLORMAP_JET)
    heatmap_rgb = cv2.cvtColor(heatmap_bgr, cv2.COLOR_BGR2RGB)
    blended = (1.0 - alpha) * rgb_img.astype(np.float32) + alpha * heatmap_rgb.astype(np.float32)
    return np.clip(blended, 0, 255).astype(np.uint8)


def perturbation_faithfulness_test(
    model: AdaptiveGatedFusionModel,
    global_tensor: torch.Tensor,
    handcrafted_tensor: torch.Tensor,
    target_class: int,
    cam_map: np.ndarray,
    top_fraction: float = 0.20,
    seed: int = 42,
) -> dict:
    """Measure target-class probability drop when masking salient vs. random regions.

    Directly supports Section VI-F / Section 12.1 perturbation faithfulness evaluation.
    """
    model.eval()
    with torch.no_grad():
        base_logits = model(global_tensor, None, handcrafted_tensor)
        base_prob = float(torch.softmax(base_logits, dim=-1)[0, target_class].item())

        _, _, h, w = global_tensor.shape
        cam_resized = cv2.resize(cam_map, (w, h), interpolation=cv2.INTER_LINEAR)
        threshold = float(np.quantile(cam_resized, 1.0 - top_fraction))
        salient_mask = torch.from_numpy((cam_resized >= threshold).astype(np.float32)).to(
            global_tensor.device
        )

        # Mask top salient pixels (set to 0 in normalized ImageNet space = dataset mean)
        salient_masked = global_tensor * (1.0 - salient_mask.unsqueeze(0).unsqueeze(0))
        sal_logits = model(salient_masked, None, handcrafted_tensor)
        sal_prob = float(torch.softmax(sal_logits, dim=-1)[0, target_class].item())

        # Random mask of identical pixel count for control comparison
        rng = np.random.default_rng(seed)
        flat_rand = np.zeros(h * w, dtype=np.float32)
        n_masked = int(salient_mask.sum().item())
        if n_masked > 0:
            flat_rand[rng.choice(h * w, size=min(n_masked, h * w), replace=False)] = 1.0
        rand_mask = torch.from_numpy(flat_rand.reshape(h, w)).to(global_tensor.device)
        rand_masked = global_tensor * (1.0 - rand_mask.unsqueeze(0).unsqueeze(0))
        rand_logits = model(rand_masked, None, handcrafted_tensor)
        rand_prob = float(torch.softmax(rand_logits, dim=-1)[0, target_class].item())

    sal_drop_pct = ((base_prob - sal_prob) / max(base_prob, 1e-6)) * 100.0
    rand_drop_pct = ((base_prob - rand_prob) / max(base_prob, 1e-6)) * 100.0
    return {
        "base_probability": base_prob,
        "salient_masked_probability": sal_prob,
        "random_masked_probability": rand_prob,
        "salient_drop_pct": float(sal_drop_pct),
        "random_drop_pct": float(rand_drop_pct),
    }
