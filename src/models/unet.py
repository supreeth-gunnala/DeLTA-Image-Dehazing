"""Standard 5-level U-Net baseline for single-image dehazing."""

from __future__ import annotations

from typing import Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.models.blocks import make_group_norm


class DoubleConv(nn.Module):
    """Two consecutive 3x3 convolutions with GroupNorm and ReLU."""

    def __init__(self, in_channels: int, out_channels: int) -> None:
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
            make_group_norm(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, bias=False),
            make_group_norm(out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class UNet(nn.Module):
    """Conventional 5-level encoder-decoder U-Net without attention or haze cues.

    Args:
        in_channels: Input channels (must be 3 for RGB).
        channels: Five-level channel widths `(E1, E2, E3, E4, Bottleneck)`.
    """

    def __init__(
        self,
        in_channels: int = 3,
        channels: Tuple[int, int, int, int, int] = (24, 40, 64, 96, 128),
    ) -> None:
        super().__init__()
        if in_channels != 3:
            raise ValueError(f"UNet expects 3 RGB input channels, got {in_channels}.")
        if len(channels) != 5 or any(c <= 0 for c in channels):
            raise ValueError(f"channels must be a 5-tuple of positive ints, got {channels}.")

        c1, c2, c3, c4, c5 = channels
        self.channels = channels

        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)

        # Encoder
        self.enc1 = DoubleConv(in_channels, c1)
        self.enc2 = DoubleConv(c1, c2)
        self.enc3 = DoubleConv(c2, c3)
        self.enc4 = DoubleConv(c3, c4)
        self.bottleneck = DoubleConv(c4, c5)

        # Decoder
        self.dec4 = DoubleConv(c5 + c4, c4)
        self.dec3 = DoubleConv(c4 + c3, c3)
        self.dec2 = DoubleConv(c3 + c2, c2)
        self.dec1 = DoubleConv(c2 + c1, c1)

        # Direct RGB output head in [0, 1]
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
