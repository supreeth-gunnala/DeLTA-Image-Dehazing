"""Channel-Attention U-Net (CA-U-Net) baseline using Squeeze-and-Excitation (SE)."""

from __future__ import annotations

from typing import Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.models.blocks import make_group_norm


class SEBlock(nn.Module):
    """Squeeze-and-Excitation (SE) channel attention block."""

    def __init__(self, channels: int, reduction: int = 16) -> None:
        super().__init__()
        if reduction <= 0:
            raise ValueError(f"reduction must be positive, got {reduction}.")
        hidden = max(1, channels // reduction)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Sequential(
            nn.Conv2d(channels, hidden, kernel_size=1, bias=True),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden, channels, kernel_size=1, bias=True),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        scale = self.fc(self.pool(x))
        return x * scale


class CADoubleConv(nn.Module):
    """Double 3x3 convolution block followed by Squeeze-and-Excitation channel attention."""

    def __init__(self, in_channels: int, out_channels: int, reduction: int = 16) -> None:
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
            make_group_norm(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, bias=False),
            make_group_norm(out_channels),
            nn.ReLU(inplace=True),
        )
        self.se = SEBlock(out_channels, reduction=reduction)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.se(self.conv(x))


class CA_UNet(nn.Module):
    """5-level Channel-Attention U-Net (CA-U-Net).

    Uses the same 5-level encoder-decoder topology as `UNet`, with an `SEBlock`
    applied at the end of every encoder stage, the bottleneck, and every decoder stage.
    """

    def __init__(
        self,
        in_channels: int = 3,
        channels: Tuple[int, int, int, int, int] = (24, 40, 64, 96, 128),
        reduction: int = 16,
    ) -> None:
        super().__init__()
        if in_channels != 3:
            raise ValueError(f"CA_UNet expects 3 RGB input channels, got {in_channels}.")
        if len(channels) != 5 or any(c <= 0 for c in channels):
            raise ValueError(f"channels must be a 5-tuple of positive ints, got {channels}.")

        c1, c2, c3, c4, c5 = channels
        self.channels = channels
        self.reduction = reduction

        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)

        # Encoder + SE
        self.enc1 = CADoubleConv(in_channels, c1, reduction=reduction)
        self.enc2 = CADoubleConv(c1, c2, reduction=reduction)
        self.enc3 = CADoubleConv(c2, c3, reduction=reduction)
        self.enc4 = CADoubleConv(c3, c4, reduction=reduction)
        self.bottleneck = CADoubleConv(c4, c5, reduction=reduction)

        # Decoder + SE
        self.dec4 = CADoubleConv(c5 + c4, c4, reduction=reduction)
        self.dec3 = CADoubleConv(c4 + c3, c3, reduction=reduction)
        self.dec2 = CADoubleConv(c3 + c2, c2, reduction=reduction)
        self.dec1 = CADoubleConv(c2 + c1, c1, reduction=reduction)

        self.out_conv = nn.Conv2d(c1, 3, kernel_size=1, bias=True)

    def _validate_input(self, x: torch.Tensor) -> None:
        if not isinstance(x, torch.Tensor):
            raise TypeError(f"Expected torch.Tensor, got {type(x).__name__}.")
        if x.ndim != 4 or x.shape[1] != 3 or x.shape[2] <= 0 or x.shape[3] <= 0:
            raise ValueError(f"Expected [B, 3, H, W] with H,W > 0, got {tuple(x.shape)}.")
        if not x.is_floating_point():
            raise TypeError(f"Expected floating-point tensor, got {x.dtype}.")

    def _upsample_and_concat(self, x: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        up = F.interpolate(x, size=skip.shape[-2:], mode="bilinear", align_corners=False)
        return torch.cat([up, skip], dim=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        self._validate_input(x)

        e1 = self.enc1(x)
        e2 = self.enc2(self.pool(e1))
        e3 = self.enc3(self.pool(e2))
        e4 = self.enc4(self.pool(e3))
        b = self.bottleneck(self.pool(e4))

        d4 = self.dec4(self._upsample_and_concat(b, e4))
        d3 = self.dec3(self._upsample_and_concat(d4, e3))
        d2 = self.dec2(self._upsample_and_concat(d3, e2))
        d1 = self.dec1(self._upsample_and_concat(d2, e1))

        return torch.sigmoid(self.out_conv(d1))
