"""Stage 1: Attention Map Generation Network (AMGN) and ground-truth attention map calculation."""

from __future__ import annotations

import torch
import torch.nn as nn

from base_paper.attention import AttentionBlock


def compute_ground_truth_attention_map(
    hazy: torch.Tensor,
    clear: torch.Tensor,
    epsilon: float = 1e-6,
) -> torch.Tensor:
    """Compute ground-truth attention map M_gt using Equation 2 of the paper.

    D = 0.299 * (R_h - R_c) + 0.587 * (G_h - G_c) + 0.114 * (B_h - B_c)
    M_gt = (D - D_min) / (D_max - D_min + epsilon)

    Args:
        hazy: Hazy RGB tensor of shape [B, 3, H, W].
        clear: Clear RGB tensor of shape [B, 3, H, W].
        epsilon: Small constant to prevent division by zero.

    Returns:
        Normalized attention map of shape [B, 1, H, W] with values in [0, 1].
    """
    if hazy.shape != clear.shape:
        raise ValueError(f"Shape mismatch between hazy {hazy.shape} and clear {clear.shape}.")
    if hazy.ndim != 4 or hazy.shape[1] != 3:
        raise ValueError(f"Expected [B, 3, H, W] tensors, got {hazy.shape}.")

    diff = hazy - clear
    weights = torch.tensor([0.299, 0.587, 0.114], device=hazy.device, dtype=hazy.dtype).view(1, 3, 1, 1)
    luminance_diff = torch.sum(diff * weights, dim=1, keepdim=True)

    d_min = luminance_diff.amin(dim=(-2, -1), keepdim=True)
    d_max = luminance_diff.amax(dim=(-2, -1), keepdim=True)
    m_gt = (luminance_diff - d_min) / (d_max - d_min + epsilon)
    return torch.clamp(m_gt, 0.0, 1.0)


def apply_attention_guidance(
    feature_map: torch.Tensor,
    attention_map: torch.Tensor,
    alpha: torch.Tensor | float,
) -> torch.Tensor:
    """Modulate features using Equation 3: F_out = (1 - alpha) * F_in + alpha * (M * F_in)."""
    return (1.0 - alpha) * feature_map + alpha * (attention_map * feature_map)


def select_guidance_map(
    predicted_map: torch.Tensor,
    gt_attention_map: torch.Tensor | None,
    is_training: bool,
    guidance_mode: str = "predicted",
    blend_weight: float = 0.5,
) -> torch.Tensor:
    """Select or combine attention maps for feature modulation.

    The paper (Fig. 1 and Section 3.2) shows M_g and training-only M_gt entering a
    Fusion block to form M, but does not disclose an explicit fusion equation.
    By default ('predicted'), M = M_g in both training and inference, while M_gt
    supervises M_g via L_mask. Inference always uses M_g regardless of mode.
    """
    if not is_training or gt_attention_map is None or guidance_mode == "predicted":
        return predicted_map
    if guidance_mode == "gt_during_training":
        return gt_attention_map
    if guidance_mode == "blended":
        return (1.0 - blend_weight) * predicted_map + blend_weight * gt_attention_map
    raise ValueError(
        f"Unsupported guidance_mode '{guidance_mode}'. "
        "Expected 'predicted', 'gt_during_training', or 'blended'."
    )


class AMGN(nn.Module):
    """Attention Map Generation Network (Stage 1 of AMGN-RUNet).

    Generates:
    - Predicted spatial attention map M_g of shape [B, 1, H, W] in [0, 1].
    - Modulated feature map F_out of shape [B, C, H, W] for Stage 2 (RUNet).
    """

    def __init__(
        self,
        in_channels: int = 3,
        feature_channels: int = 32,
        stem_blocks: int = 3,
        reduction_ratio: int = 8,
        ca_activation: str = "relu",
        mspa_activation: str = "prelu",
        guidance_mode: str = "predicted",
        guidance_blend_weight: float = 0.5,
    ) -> None:
        super().__init__()
        self.guidance_mode = guidance_mode
        self.guidance_blend_weight = guidance_blend_weight

        self.attention_block = AttentionBlock(
            in_channels=in_channels,
            feature_channels=feature_channels,
            reduction_ratio=reduction_ratio,
            ca_activation=ca_activation,
            mspa_activation=mspa_activation,
        )

        stem_layers: list[nn.Module] = []
        current_in = in_channels
        for _ in range(stem_blocks):
            stem_layers.extend(
                [
                    nn.Conv2d(current_in, feature_channels, kernel_size=3, padding=1, bias=False),
                    nn.BatchNorm2d(feature_channels),
                    nn.PReLU(),
                ]
            )
            current_in = feature_channels
        self.feature_stem = nn.Sequential(*stem_layers)

        # Unconstrained parameter mapped to [0, 1] via sigmoid (initialized near 0.5).
        self.alpha_raw = nn.Parameter(torch.zeros(1))

    @property
    def alpha(self) -> torch.Tensor:
        """Learnable scalar guidance weight constrained to [0, 1]."""
        return torch.sigmoid(self.alpha_raw)

    def forward(
        self,
        hazy_image: torch.Tensor,
        gt_attention_map: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Run AMGN forward pass.

        Returns:
            attention_map: Predicted attention map M_g [B, 1, H, W] in [0, 1].
            guided_features: Attention-modulated features F_out [B, C, H, W].
            alpha: Scalar guidance weight in [0, 1].
        """
        predicted_map = self.attention_block(hazy_image)
        raw_features = self.feature_stem(hazy_image)
        guidance_map = select_guidance_map(
            predicted_map=predicted_map,
            gt_attention_map=gt_attention_map,
            is_training=self.training,
            guidance_mode=self.guidance_mode,
            blend_weight=self.guidance_blend_weight,
        )
        alpha = self.alpha
        guided_features = apply_attention_guidance(raw_features, guidance_map, alpha)
        return predicted_map, guided_features, alpha
