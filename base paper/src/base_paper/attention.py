"""Attention modules for Stage 1 (AMGN): Channel Attention (CA), Multi-Scale Pixel Attention (MSPA), and AttentionBlock."""

from __future__ import annotations

import torch
import torch.nn as nn


def _make_activation(name: str) -> nn.Module:
    """Create an activation module by name ('relu' or 'prelu')."""
    lower = name.lower()
    if lower == "relu":
        return nn.ReLU(inplace=True)
    if lower == "prelu":
        return nn.PReLU()
    raise ValueError(f"Unsupported activation '{name}'. Expected 'relu' or 'prelu'.")


class ChannelAttention(nn.Module):
    """Channel Attention (CA) module as shown in Figure 2 and Section 3.2.

    Architecture:
    - Two 3x3 convolution layers (with BatchNorm and activation)
    - Global Average Pooling
    - Two 1x1 convolution layers with ReLU between reduction and expansion
    - Sigmoid activation to produce channel weights
    - Element-wise multiplication with the feature map
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int | None = None,
        reduction_ratio: int = 8,
        activation: str = "relu",
    ) -> None:
        super().__init__()
        channels = out_channels if out_channels is not None else in_channels
        mid_channels = max(1, channels // reduction_ratio)

        self.conv_block = nn.Sequential(
            nn.Conv2d(in_channels, channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(channels),
            nn.PReLU(),
            nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(channels),
        )
        self.gap = nn.AdaptiveAvgPool2d(1)
        self.channel_mlp = nn.Sequential(
            nn.Conv2d(channels, mid_channels, kernel_size=1, bias=True),
            _make_activation(activation),
            nn.Conv2d(mid_channels, channels, kernel_size=1, bias=True),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        features = self.conv_block(x)
        weights = self.channel_mlp(self.gap(features))
        return features * weights


class MultiScalePixelAttention(nn.Module):
    """Multi-Scale Pixel Attention (MSPA) module as shown in Figure 2 and Section 3.2.

    Uses three parallel standard convolution branches (3x3, 5x5, 7x7),
    concatenates their outputs, fuses via pointwise 1x1 convolution, and
    applies Sigmoid to produce a spatial attention mask in [0, 1].
    """

    def __init__(
        self,
        channels: int,
        out_channels: int = 1,
        activation: str = "prelu",
    ) -> None:
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(channels),
            nn.PReLU(),
            nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(channels),
        )
        self.branch_3x3 = nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=True)
        self.branch_5x5 = nn.Conv2d(channels, channels, kernel_size=5, padding=2, bias=True)
        self.branch_7x7 = nn.Conv2d(channels, channels, kernel_size=7, padding=3, bias=True)

        self.fusion = nn.Sequential(
            nn.Conv2d(channels * 3, channels, kernel_size=1, bias=True),
            _make_activation(activation),
            nn.Conv2d(channels, out_channels, kernel_size=1, bias=True),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feat = self.stem(x)
        b3 = self.branch_3x3(feat)
        b5 = self.branch_5x5(feat)
        b7 = self.branch_7x7(feat)
        concat = torch.cat([b3, b5, b7], dim=1)
        return self.fusion(concat)


class AttentionBlock(nn.Module):
    """Combined Attention Block: Channel Attention followed by Multi-Scale Pixel Attention (Fig. 2)."""

    def __init__(
        self,
        in_channels: int = 3,
        feature_channels: int = 32,
        reduction_ratio: int = 8,
        ca_activation: str = "relu",
        mspa_activation: str = "prelu",
    ) -> None:
        super().__init__()
        self.ca = ChannelAttention(
            in_channels=in_channels,
            out_channels=feature_channels,
            reduction_ratio=reduction_ratio,
            activation=ca_activation,
        )
        self.mspa = MultiScalePixelAttention(
            channels=feature_channels,
            out_channels=1,
            activation=mspa_activation,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        ca_out = self.ca(x)
        attention_map = self.mspa(ca_out)
        return attention_map
