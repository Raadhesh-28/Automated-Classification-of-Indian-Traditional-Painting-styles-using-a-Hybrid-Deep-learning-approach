"""Adaptive Gated Feature Fusion model with Multi-Scale Attention Pooling.

Supports:
- Vision backbones via `timm` (ConvNeXt-Tiny IN22K, ResNet-50, Swin-T)
- Multi-scale aggregation (Attention Pooling or 50/50 Global+Patch mean)
- 4-Tier Fusion Ablation Study:
    Tier 1: Pure Backbone Baseline
    Tier 2: Naive Concatenation (D + 28 -> MLP)
    Tier 3: Equal-Dimensional LayerNorm Projection without Gating (128 + 128)
    Tier 4: Proposed Equal-Dimensional Projection + Adaptive Gated Fusion (128-D)
- Two-stage differential fine-tuning (freeze backbone -> unfreeze final stage)
- Live Gate & Patch-Attention introspection for the React UI & XAI suite
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple, Union

import torch
import torch.nn as nn

try:
    import timm  # type: ignore[import-not-found]

    _HAS_TIMM = True
except ImportError:
    _HAS_TIMM = False
    import torchvision.models as tv_models


def _create_torchvision_backbone(
    backbone_name: str, pretrained: bool
) -> Tuple[nn.Module, int]:
    """Fallback backbone builder when `timm` is not installed locally."""
    name_lower = backbone_name.lower()
    if "convnext" in name_lower:
        weights = tv_models.ConvNeXt_Tiny_Weights.DEFAULT if pretrained else None
        net = tv_models.convnext_tiny(weights=weights)
        dim = int(net.classifier[2].in_features)
        net.classifier = nn.Sequential(net.classifier[0], net.classifier[1])
        return net, dim
    if "resnet50" in name_lower:
        weights = tv_models.ResNet50_Weights.DEFAULT if pretrained else None
        net = tv_models.resnet50(weights=weights)
        dim = int(net.fc.in_features)
        net.fc = nn.Identity()
        return net, dim
    if "swin" in name_lower:
        weights = tv_models.Swin_T_Weights.DEFAULT if pretrained else None
        net = tv_models.swin_t(weights=weights)
        dim = int(net.head.in_features)
        net.head = nn.Identity()
        return net, dim
    raise ImportError(
        f"`timm` is required for backbone '{backbone_name}'. Install with `pip install timm`."
    )


class MultiScaleAttentionPool(nn.Module):
    """Lightweight attention pooling over [Global, Patch_1, ..., Patch_K] embeddings."""

    def __init__(self, embed_dim: int, hidden_dim: int = 128):
        super().__init__()
        self.attn = nn.Sequential(
            nn.Linear(embed_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, view_embeddings: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Pool (B, V, D) -> (B, D) and return attention weights (B, V)."""
        scores = self.attn(view_embeddings)  # (B, V, 1)
        weights = torch.softmax(scores, dim=1)  # (B, V, 1)
        pooled = torch.sum(weights * view_embeddings, dim=1)  # (B, D)
        return pooled, weights.squeeze(-1)


class AdaptiveGatedFusionModel(nn.Module):
    """Dual-stream architecture combining multi-scale deep semantics and 28-D heuristics."""

    def __init__(
        self,
        backbone_name: str = "convnext_tiny.fb_in22k_ft_in1k",
        pretrained: bool = True,
        num_classes: int = 8,
        num_handcrafted: int = 28,
        proj_dim: int = 128,
        tier: int = 4,
        use_attention_pooling: bool = True,
        dropout: float = 0.3,
    ):
        super().__init__()
        if tier not in (1, 2, 3, 4):
            raise ValueError(f"tier must be one of 1, 2, 3, 4; got {tier}")

        self.backbone_name = backbone_name
        self.num_classes = num_classes
        self.num_handcrafted = num_handcrafted
        self.proj_dim = proj_dim
        self.tier = tier
        self.use_attention_pooling = use_attention_pooling

        # Vision backbone (num_classes=0 returns pooled global feature embedding)
        if _HAS_TIMM:
            self.backbone = timm.create_model(
                backbone_name,
                pretrained=pretrained,
                num_classes=0,
            )
            self.deep_dim: int = int(self.backbone.num_features)
        else:
            self.backbone, self.deep_dim = _create_torchvision_backbone(
                backbone_name=backbone_name,
                pretrained=pretrained,
            )

        if use_attention_pooling:
            self.view_pool: Optional[nn.Module] = MultiScaleAttentionPool(
                embed_dim=self.deep_dim, hidden_dim=proj_dim
            )
        else:
            self.view_pool = None

        self.dropout = nn.Dropout(p=dropout)

        # Tier-specific fusion & classification heads
        if tier == 1:
            self.classifier = nn.Linear(self.deep_dim, num_classes)
        elif tier == 2:
            self.naive_mlp = nn.Sequential(
                nn.Linear(self.deep_dim + num_handcrafted, 256),
                nn.ReLU(inplace=True),
                nn.Dropout(p=dropout),
                nn.Linear(256, num_classes),
            )
        elif tier in (3, 4):
            self.deep_proj = nn.Sequential(
                nn.Linear(self.deep_dim, proj_dim),
                nn.LayerNorm(proj_dim),
            )
            self.hand_proj = nn.Sequential(
                nn.Linear(num_handcrafted, proj_dim),
                nn.LayerNorm(proj_dim),
            )
            if tier == 3:
                self.classifier = nn.Linear(proj_dim * 2, num_classes)
            else:
                self.gate_layer = nn.Linear(proj_dim * 2, proj_dim)
                self.classifier = nn.Linear(proj_dim, num_classes)

    def freeze_backbone(self) -> None:
        """Stage 1: Freeze all backbone weights."""
        for param in self.backbone.parameters():
            param.requires_grad = False

    def unfreeze_last_stage(self) -> None:
        """Stage 2: Unfreeze only the final semantic stage of the backbone."""
        self.freeze_backbone()
        name_lower = self.backbone_name.lower()

        unfrozen_any = False
        for name, param in self.backbone.named_parameters():
            if "convnext" in name_lower and (
                name.startswith("stages.3")
                or name.startswith("features.7")
                or name.startswith("head.norm")
                or name.startswith("classifier.0")
                or name.startswith("norm")
            ):
                param.requires_grad = True
                unfrozen_any = True
            elif "resnet" in name_lower and name.startswith("layer4"):
                param.requires_grad = True
                unfrozen_any = True
            elif "swin" in name_lower and (
                name.startswith("layers.3") or name.startswith("norm")
            ):
                param.requires_grad = True
                unfrozen_any = True

        # Fallback for any other timm backbone: unfreeze last 20% of parameters
        if not unfrozen_any:
            params = list(self.backbone.parameters())
            cutoff = max(1, int(0.8 * len(params)))
            for p in params[cutoff:]:
                p.requires_grad = True

    def get_param_groups(
        self, backbone_lr: float, head_lr: float, weight_decay: float = 1e-2
    ) -> List[Dict[str, Any]]:
        """Return differential learning-rate parameter groups for AdamW."""
        backbone_params = [p for p in self.backbone.parameters() if p.requires_grad]
        head_params = [
            p
            for name, p in self.named_parameters()
            if not name.startswith("backbone.") and p.requires_grad
        ]
        groups: List[Dict[str, Any]] = []
        if backbone_params:
            groups.append(
                {
                    "params": backbone_params,
                    "lr": backbone_lr,
                    "weight_decay": weight_decay,
                }
            )
        if head_params:
            groups.append(
                {
                    "params": head_params,
                    "lr": head_lr,
                    "weight_decay": weight_decay,
                }
            )
        return groups

    def get_target_cam_layer(self) -> nn.Module:
        """Return the final spatial convolutional layer for Grad-CAM++."""
        name_lower = self.backbone_name.lower()
        if "convnext" in name_lower and hasattr(self.backbone, "stages"):
            return self.backbone.stages[-1]
        if "convnext" in name_lower and hasattr(self.backbone, "features"):
            return self.backbone.features[-1]
        if "resnet" in name_lower and hasattr(self.backbone, "layer4"):
            return self.backbone.layer4[-1]
        if "swin" in name_lower and hasattr(self.backbone, "layers"):
            return self.backbone.layers[-1]
        # Generic fallback: last Conv2d in backbone
        last_conv = None
        for module in self.backbone.modules():
            if isinstance(module, nn.Conv2d):
                last_conv = module
        if last_conv is None:
            raise RuntimeError(f"Could not locate a target CAM layer for {self.backbone_name}")
        return last_conv

    def extract_deep_embedding(
        self,
        global_view: torch.Tensor,
        patches: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        """Encode global view (B, 3, 384, 384) and optional local patches (B, K, 3, 224, 224).

        Implements Frozen Eq. 1-3:
            F_global = phi(T_rgb)
            F_patch  = (1/K) sum_k phi(P_k)
            F_deep   = 0.5 * F_global + 0.5 * F_patch
        """
        f_global = self.backbone(global_view)  # (B, D)
        b = f_global.size(0)

        if patches is None or patches.numel() == 0 or patches.ndim != 5 or patches.size(1) == 0:
            return f_global, torch.ones((b, 1), device=global_view.device, dtype=f_global.dtype)

        _, k, c, h, w = patches.shape
        f_patches_all = self.backbone(patches.reshape(b * k, c, h, w)).reshape(b, k, self.deep_dim)

        if self.view_pool is not None:
            all_views = torch.cat([f_global.unsqueeze(1), f_patches_all], dim=1)  # (B, K+1, D)
            return self.view_pool(all_views)

        # Frozen Eq. 1-3 equal-weight averaging
        f_patch = f_patches_all.mean(dim=1)
        f_deep = 0.5 * f_global + 0.5 * f_patch
        fixed_weights = torch.full(
            (b, k + 1), 0.5 / float(k), device=global_view.device, dtype=f_global.dtype
        )
        fixed_weights[:, 0] = 0.5
        return f_deep, fixed_weights

    def forward_from_embeddings(
        self,
        f_deep: torch.Tensor,
        handcrafted: torch.Tensor,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        """Run fusion + classifier directly from pre-extracted embeddings (fast for KernelSHAP)."""
        gate: Optional[torch.Tensor] = None

        if self.tier == 1:
            logits = self.classifier(self.dropout(f_deep))
        elif self.tier == 2:
            combined = torch.cat([f_deep, handcrafted], dim=-1)
            logits = self.naive_mlp(combined)
        elif self.tier == 3:
            f_d = self.deep_proj(f_deep)
            f_h = self.hand_proj(handcrafted)
            combined = torch.cat([f_d, f_h], dim=-1)
            logits = self.classifier(self.dropout(combined))
        else:
            f_d = self.deep_proj(f_deep)
            f_h = self.hand_proj(handcrafted)
            gate = torch.sigmoid(self.gate_layer(torch.cat([f_d, f_h], dim=-1)))
            z = gate * f_d + (1.0 - gate) * f_h
            logits = self.classifier(self.dropout(z))

        return logits, gate

    def forward(
        self,
        global_view: torch.Tensor,
        patches: Optional[torch.Tensor],
        handcrafted: torch.Tensor,
        return_details: bool = False,
    ) -> Union[torch.Tensor, Dict[str, Any]]:
        f_deep, view_weights = self.extract_deep_embedding(global_view, patches)
        logits, gate = self.forward_from_embeddings(f_deep, handcrafted)

        if not return_details:
            return logits

        gate_mean = gate.mean(dim=-1) if gate is not None else None
        return {
            "logits": logits,
            "f_deep": f_deep,
            "gate": gate,
            "gate_mean": gate_mean,
            "view_weights": view_weights,
        }
