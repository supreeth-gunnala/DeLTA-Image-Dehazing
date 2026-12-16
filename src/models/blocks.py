"""Modular building blocks for MCGA-Net (Multi-Cue Guided Global-Context U-Net)."""

from __future__ import annotations

import math
from typing import Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


def make_group_norm(num_channels: int, max_groups: int = 8) -> nn.GroupNorm:
    """Create a GroupNorm layer with the largest valid group count <= max_groups."""
    if num_channels <= 0:
        raise ValueError(f"num_channels must be positive, got {num_channels}.")
    groups = min(max_groups, num_channels)
    while groups > 1 and num_channels % groups != 0:
        groups -= 1
    return nn.GroupNorm(num_groups=groups, num_channels=num_channels)


class ECABlock(nn.Module):
    """Efficient Channel Attention (ECA) using adaptive 1D convolution."""

    def __init__(self, channels: int, gamma: int = 2, b: int = 1) -> None:
        super().__init__()
        if channels <= 0:
            raise ValueError(f"channels must be positive, got {channels}.")
        t = int(abs((math.log2(channels) + b) / gamma))
        kernel_size = t if t % 2 == 1 else t + 1
        kernel_size = max(3, kernel_size)

        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.conv = nn.Conv1d(
            in_channels=1,
            out_channels=1,
            kernel_size=kernel_size,
            padding=(kernel_size - 1) // 2,
            bias=False,
        )
        self.sigmoid = nn.Sigmoid()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.avg_pool(x)  # [B, C, 1, 1]
        y = y.squeeze(-1).transpose(-1, -2)  # [B, 1, C]
        y = self.conv(y)  # [B, 1, C]
        y = self.sigmoid(y).transpose(-1, -2).unsqueeze(-1)  # [B, C, 1, 1]
        return x * y


class HazeCueExtractor(nn.Module):
    """Extracts 4 physics-inspired haze cues from an RGB image in [0, 1].

    Extracted maps (concatenated into [B, 4, H, W]):
        1. Luminance: 0.299 R + 0.587 G + 0.114 B
        2. Saturation: max(R, G, B) - min(R, G, B)
        3. Local contrast: local luminance variance via average pooling
        4. Dark channel: local minimum of min(R, G, B) via min pooling
    """

    def __init__(self, contrast_window: int = 7, dark_window: int = 7) -> None:
        super().__init__()
        if contrast_window <= 0 or contrast_window % 2 == 0:
            raise ValueError(f"contrast_window must be a positive odd int, got {contrast_window}.")
        if dark_window <= 0 or dark_window % 2 == 0:
            raise ValueError(f"dark_window must be a positive odd int, got {dark_window}.")
        self.contrast_window = contrast_window
        self.dark_window = dark_window

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        r = x[:, 0:1, :, :]
        g = x[:, 1:2, :, :]
        b = x[:, 2:3, :, :]

        # 1. Luminance
        luminance = 0.299 * r + 0.587 * g + 0.114 * b

        # 2. Saturation proxy (chroma range)
        rgb_max = x.max(dim=1, keepdim=True).values
        rgb_min = x.min(dim=1, keepdim=True).values
        saturation = rgb_max - rgb_min

        # 3. Local contrast (local luminance variance = E[L^2] - E[L]^2)
        pad_c = self.contrast_window // 2
        local_mean = F.avg_pool2d(
            luminance, kernel_size=self.contrast_window, stride=1, padding=pad_c
        )
        local_sq_mean = F.avg_pool2d(
            luminance * luminance, kernel_size=self.contrast_window, stride=1, padding=pad_c
        )
        local_contrast = torch.clamp(local_sq_mean - local_mean * local_mean, min=0.0)

        # 4. Dark channel (min pooling implemented via negated max pooling)
        pad_d = self.dark_window // 2
        dark_channel = -F.max_pool2d(
            -rgb_min, kernel_size=self.dark_window, stride=1, padding=pad_d
        )

        return torch.cat([luminance, saturation, local_contrast, dark_channel], dim=1)


class CueEncoder(nn.Module):
    """Lightweight learnable cue encoder: 4 -> 16 -> 16 channels."""

    def __init__(self, in_channels: int = 4, hidden_channels: int = 16) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_channels, hidden_channels, kernel_size=3, padding=1, bias=False),
            make_group_norm(hidden_channels),
            nn.GELU(),
            nn.Conv2d(hidden_channels, hidden_channels, kernel_size=3, padding=1, bias=False),
            make_group_norm(hidden_channels),
            nn.GELU(),
        )

    def forward(self, cues: torch.Tensor) -> torch.Tensor:
        return self.net(cues)


class CueGuidedModulation(nn.Module):
    """Adapts encoder features at any resolution using encoded haze cues.

    The modulation gate uses `2.0 * sigmoid(conv(cues))` with small weight
    initialization (`std=1e-3`) and zero bias so that the initial scaling
    factor is approximately 1.0 while allowing immediate gradient flow to
    the cue encoder.
    """

    def __init__(self, cue_channels: int, feat_channels: int) -> None:
        super().__init__()
        self.gate_conv = nn.Conv2d(cue_channels, feat_channels, kernel_size=1, bias=True)
        nn.init.normal_(self.gate_conv.weight, mean=0.0, std=1e-3)
        nn.init.zeros_(self.gate_conv.bias)

    def forward(self, feat: torch.Tensor, encoded_cues: torch.Tensor) -> torch.Tensor:
        if encoded_cues.shape[-2:] != feat.shape[-2:]:
            resized_cues = F.interpolate(
                encoded_cues,
                size=feat.shape[-2:],
                mode="bilinear",
                align_corners=False,
            )
        else:
            resized_cues = encoded_cues

        scale = 2.0 * torch.sigmoid(self.gate_conv(resized_cues))
        return feat * scale


class MultiScaleResidualBlock(nn.Module):
    """Multi-scale residual block with parallel standard & dilated depthwise convs + ECA."""

    def __init__(self, channels: int) -> None:
        super().__init__()
        self.dw_conv_3x3 = nn.Conv2d(
            channels, channels, kernel_size=3, padding=1, groups=channels, bias=False
        )
        self.dw_conv_dilated = nn.Conv2d(
            channels,
            channels,
            kernel_size=3,
            padding=2,
            dilation=2,
            groups=channels,
            bias=False,
        )
        self.pw_fuse = nn.Conv2d(channels * 2, channels, kernel_size=1, bias=False)
        self.norm = make_group_norm(channels)
        self.act = nn.GELU()
        self.eca = ECABlock(channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        branch_local = self.dw_conv_3x3(x)
        branch_dilated = self.dw_conv_dilated(x)
        fused = torch.cat([branch_local, branch_dilated], dim=1)
        out = self.pw_fuse(fused)
        out = self.act(self.norm(out))
        out = self.eca(out)
        return x + out


class StandardResidualBlock(nn.Module):
    """Single-scale 3x3 residual block used when multi-scale blocks are disabled in ablations."""

    def __init__(self, channels: int) -> None:
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=False),
            make_group_norm(channels),
            nn.GELU(),
            nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=False),
            make_group_norm(channels),
        )
        self.act = nn.GELU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(x + self.block(x))


class GlobalContextBlock(nn.Module):
    """Global context bottleneck combining global average pooling and dilated local conv."""

    def __init__(self, channels: int, reduction: int = 4) -> None:
        super().__init__()
        hidden = max(8, channels // reduction)

        # Global average-pooled context branch
        self.global_branch = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(channels, hidden, kernel_size=1, bias=True),
            nn.GELU(),
            nn.Conv2d(hidden, channels, kernel_size=1, bias=True),
        )

        # Local dilated depthwise branch
        self.local_branch = nn.Sequential(
            nn.Conv2d(
                channels,
                channels,
                kernel_size=3,
                padding=2,
                dilation=2,
                groups=channels,
                bias=False,
            ),
            make_group_norm(channels),
            nn.GELU(),
        )

        # Lightweight pointwise feature fusion
        self.fuse = nn.Sequential(
            nn.Conv2d(channels * 2, channels, kernel_size=1, bias=False),
            make_group_norm(channels),
            nn.GELU(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        global_ctx = self.global_branch(x).expand_as(x)
        local_ctx = self.local_branch(x)
        fused = self.fuse(torch.cat([local_ctx, global_ctx], dim=1))
        return x + fused



class SingleScaleResidualBlock(nn.Module):
    """Lightweight single-scale depthwise-separable residual block."""

    def __init__(self, channels: int) -> None:
        super().__init__()
        self.dw_conv = nn.Conv2d(
            channels, channels, kernel_size=3,
            padding=1, groups=channels, bias=False
        )
        self.pw_conv = nn.Conv2d(
            channels, channels, kernel_size=1, bias=False
        )
        self.norm = make_group_norm(channels)
        self.act = nn.GELU()
        self.eca = ECABlock(channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.dw_conv(x)
        out = self.pw_conv(out)
        out = self.act(self.norm(out))
        out = self.eca(out)
        return x + out


class GatedDecoderBlock(nn.Module):
    """Decoder stage with exact-size bilinear upsampling and optional sigmoid skip gate."""

    def __init__(
        self,
        in_channels: int,
        skip_channels: int,
        out_channels: int,
        use_gate: bool = True,
        use_multiscale: bool = True,
    ) -> None:
        super().__init__()
        self.use_gate = use_gate
        self.dec_proj = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=1, bias=False),
            make_group_norm(out_channels),
        )
        self.skip_proj = nn.Sequential(
            nn.Conv2d(skip_channels, out_channels, kernel_size=1, bias=False),
            make_group_norm(out_channels),
        )
        self.skip_gate = (
            nn.Sequential(
                nn.Conv2d(out_channels * 2, out_channels, kernel_size=1, bias=True),
                nn.Sigmoid(),
            )
            if use_gate
            else None
        )
        self.refine = (
            MultiScaleResidualBlock(out_channels)
            if use_multiscale
            else SingleScaleResidualBlock(out_channels)
        )

    def forward(self, x: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        upsampled = F.interpolate(
            x,
            size=skip.shape[-2:],
            mode="bilinear",
            align_corners=False,
        )
        dec_feat = self.dec_proj(upsampled)
        skip_feat = self.skip_proj(skip)

        if self.skip_gate is not None:
            gate = self.skip_gate(torch.cat([dec_feat, skip_feat], dim=1))
            combined = dec_feat + gate * skip_feat
        else:
            combined = dec_feat + skip_feat
        return self.refine(combined)
