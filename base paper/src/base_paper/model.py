"""Complete AMGN-RUNet model combining Stage 1 (AMGN) and Stage 2 (RUNet)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch
import torch.nn as nn

from base_paper.amgn import AMGN
from base_paper.runet import RUNet
from base_paper.utils import crop_to_size, pad_to_multiple


@dataclass
class AMGNRUNetOutput:
    """Typed output container for AMGNRUNet."""

    dehazed: torch.Tensor
    attention_map: torch.Tensor
    guided_features: torch.Tensor
    alpha: torch.Tensor


class AMGNRUNet(nn.Module):
    """Complete two-stage AMGN-RUNet dehazing architecture."""

    def __init__(
        self,
        in_channels: int = 3,
        out_channels: int = 3,
        amgn_channels: int = 32,
        amgn_stem_blocks: int = 3,
        ca_reduction_ratio: int = 8,
        ca_activation: str = "relu",
        mspa_activation: str = "prelu",
        guidance_mode: str = "predicted",
        guidance_blend_weight: float = 0.5,
        runet_channels: list[int] | tuple[int, ...] = (32, 64, 128, 256),
        msconv_se_reduction: int = 8,
        skfusion_reduction: int = 8,
        use_global_residual: bool = True,
    ) -> None:
        super().__init__()
        self.use_global_residual = use_global_residual
        self.runet_channels = list(runet_channels)
        self.downsample_factor = 2 ** (len(self.runet_channels) - 1)

        self.amgn = AMGN(
            in_channels=in_channels,
            feature_channels=amgn_channels,
            stem_blocks=amgn_stem_blocks,
            reduction_ratio=ca_reduction_ratio,
            ca_activation=ca_activation,
            mspa_activation=mspa_activation,
            guidance_mode=guidance_mode,
            guidance_blend_weight=guidance_blend_weight,
        )
        self.runet = RUNet(
            in_channels=amgn_channels,
            out_channels=out_channels,
            channels=self.runet_channels,
            se_reduction=msconv_se_reduction,
            skfusion_reduction=skfusion_reduction,
        )

    @classmethod
    def from_config(cls, model_cfg: dict[str, Any]) -> "AMGNRUNet":
        """Instantiate AMGNRUNet from a model configuration dictionary."""
        return cls(
            in_channels=model_cfg.get("in_channels", 3),
            out_channels=model_cfg.get("out_channels", 3),
            amgn_channels=model_cfg.get("amgn_channels", 32),
            amgn_stem_blocks=model_cfg.get("amgn_stem_blocks", 3),
            ca_reduction_ratio=model_cfg.get("ca_reduction_ratio", 8),
            ca_activation=model_cfg.get("ca_activation", "relu"),
            mspa_activation=model_cfg.get("mspa_activation", "prelu"),
            guidance_mode=model_cfg.get("guidance_mode", "predicted"),
            guidance_blend_weight=model_cfg.get("guidance_blend_weight", 0.5),
            runet_channels=model_cfg.get("runet_channels", [32, 64, 128, 256]),
            msconv_se_reduction=model_cfg.get("msconv_se_reduction", 8),
            skfusion_reduction=model_cfg.get("skfusion_reduction", 8),
            use_global_residual=model_cfg.get("use_global_residual", True),
        )

    def forward(
        self,
        hazy_image: torch.Tensor,
        gt_attention_map: torch.Tensor | None = None,
    ) -> AMGNRUNetOutput:
        """Forward pass requiring only the hazy image at inference time."""
        padded_hazy, (orig_h, orig_w) = pad_to_multiple(hazy_image, self.downsample_factor)
        padded_gt_map: torch.Tensor | None = None
        if gt_attention_map is not None:
            padded_gt_map, _ = pad_to_multiple(gt_attention_map, self.downsample_factor)

        attention_map, guided_features, alpha = self.amgn(padded_hazy, padded_gt_map)
        recon = self.runet(guided_features)
        if self.use_global_residual:
            dehazed = recon + padded_hazy
        else:
            dehazed = recon

        dehazed = crop_to_size(dehazed, orig_h, orig_w)
        attention_map = crop_to_size(attention_map, orig_h, orig_w)
        guided_features = crop_to_size(guided_features, orig_h, orig_w)

        return AMGNRUNetOutput(
            dehazed=dehazed,
            attention_map=attention_map,
            guided_features=guided_features,
            alpha=alpha,
        )
