"""Multi-Scale Convolution (MSConv) and Squeeze-and-Excitation (SE) blocks for RUNet."""

from __future__ import annotations

import torch
import torch.nn as nn


class DepthwiseSeparableConv(nn.Module):
    """Depthwise convolution followed by pointwise 1x1 convolution."""

    def __init__(self, channels: int, kernel_size: int) -> None:
        super().__init__()
        padding = kernel_size // 2
        self.depthwise = nn.Conv2d(
            channels,
            channels,
            kernel_size=kernel_size,
            padding=padding,
            groups=channels,
            bias=False,
        )
        self.pointwise = nn.Conv2d(channels, channels, kernel_size=1, bias=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.pointwise(self.depthwise(x))


class SEBlock(nn.Module):
    """Squeeze-and-Excitation (SE) block following Equation 4:
    X' = X * sigmoid(W2(ReLU(W1(AvgPool2d(X)))))
    """

    def __init__(self, channels: int, reduction: int = 8) -> None:
        super().__init__()
        mid_channels = max(1, channels // reduction)
        self.gap = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Sequential(
            nn.Conv2d(channels, mid_channels, kernel_size=1, bias=True),
            nn.ReLU(inplace=True),
            nn.Conv2d(mid_channels, channels, kernel_size=1, bias=True),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        weights = self.fc(self.gap(x))
        return x * weights


class MSConvBlock(nn.Module):
    """Multi-Scale Gated Convolution Block (Section 3.3 and Figure 1 inset).

    Components:
    - BatchNorm normalization on input
    - Three parallel depthwise-separable branches (3x3, 5x5, 7x7)
    - Concatenation + pointwise 1x1 fusion
    - Separate gated branch (pointwise 1x1 + Sigmoid)
    - Element-wise Hadamard product of main and gated branches
    - Pointwise 1x1 projection + SE block
    - Residual addition with input
    """

    def __init__(self, channels: int, se_reduction: int = 8) -> None:
        super().__init__()
        self.norm = nn.BatchNorm2d(channels)
        self.branch_3x3 = DepthwiseSeparableConv(channels, kernel_size=3)
        self.branch_5x5 = DepthwiseSeparableConv(channels, kernel_size=5)
        self.branch_7x7 = DepthwiseSeparableConv(channels, kernel_size=7)

        self.branch_fuse = nn.Conv2d(channels * 3, channels, kernel_size=1, bias=True)
        self.gate_branch = nn.Sequential(
            nn.Conv2d(channels, channels, kernel_size=1, bias=True),
            nn.Sigmoid(),
        )
        self.out_proj = nn.Conv2d(channels, channels, kernel_size=1, bias=True)
        self.se = SEBlock(channels, reduction=se_reduction)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        normed = self.norm(x)
        b3 = self.branch_3x3(normed)
        b5 = self.branch_5x5(normed)
        b7 = self.branch_7x7(normed)

        main_feat = self.branch_fuse(torch.cat([b3, b5, b7], dim=1))
        gate = self.gate_branch(normed)
        gated = self.out_proj(main_feat * gate)
        reweighted = self.se(gated)
        return x + reweighted
