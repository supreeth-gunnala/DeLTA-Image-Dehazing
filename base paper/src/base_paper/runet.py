"""Stage 2: Reconstruction U-Net (RUNet) with SKFusion and MSConv blocks."""

from __future__ import annotations

import torch
import torch.nn as nn

from base_paper.msconv import MSConvBlock


class SKFusion(nn.Module):
    """Selective Kernel Fusion (SKFusion) module implementing Equations 5-7.

    Given encoder skip feature x1 and decoder feature x2:
    1. x1_hat = PWConv(x1)
    2. [alpha1, alpha2] = Softmax(F_mlp(GAP(x1_hat + x2)))
    3. x_fused = alpha1 * x1_hat + alpha2 * x2
    """

    def __init__(
        self,
        skip_channels: int,
        dec_channels: int,
        reduction: int = 8,
    ) -> None:
        super().__init__()
        self.proj_skip = (
            nn.Conv2d(skip_channels, dec_channels, kernel_size=1, bias=True)
            if skip_channels != dec_channels
            else nn.Identity()
        )
        mid_channels = max(1, dec_channels // reduction)
        self.gap = nn.AdaptiveAvgPool2d(1)
        self.mlp = nn.Sequential(
            nn.Conv2d(dec_channels, mid_channels, kernel_size=1, bias=True),
            nn.ReLU(inplace=True),
            nn.Conv2d(mid_channels, dec_channels * 2, kernel_size=1, bias=True),
        )
        self.softmax = nn.Softmax(dim=1)
        self.dec_channels = dec_channels

    def forward(self, x1: torch.Tensor, x2: torch.Tensor) -> torch.Tensor:
        x1_hat = self.proj_skip(x1)
        squeezed = self.gap(x1_hat + x2)
        weights = self.mlp(squeezed).view(x2.shape[0], 2, self.dec_channels, 1, 1)
        weights = self.softmax(weights)
        alpha1 = weights[:, 0]
        alpha2 = weights[:, 1]
        return alpha1 * x1_hat + alpha2 * x2


class RUNet(nn.Module):
    """Symmetric Reconstruction U-Net (Stage 2 of AMGN-RUNet)."""

    def __init__(
        self,
        in_channels: int = 32,
        out_channels: int = 3,
        channels: list[int] | tuple[int, ...] = (32, 64, 128, 256),
        se_reduction: int = 8,
        skfusion_reduction: int = 8,
    ) -> None:
        super().__init__()
        if len(channels) < 2:
            raise ValueError(f"RUNet requires at least 2 levels, got {channels}.")

        self.channels = list(channels)
        self.num_levels = len(self.channels)

        self.input_proj = (
            nn.Conv2d(in_channels, self.channels[0], kernel_size=1, bias=True)
            if in_channels != self.channels[0]
            else nn.Identity()
        )

        # Encoder stages and downsamplers
        self.encoder_blocks = nn.ModuleList()
        self.downsamplers = nn.ModuleList()
        for idx in range(self.num_levels - 1):
            c_curr = self.channels[idx]
            c_next = self.channels[idx + 1]
            self.encoder_blocks.append(MSConvBlock(c_curr, se_reduction=se_reduction))
            self.downsamplers.append(
                nn.Conv2d(c_curr, c_next, kernel_size=2, stride=2, bias=True)
            )

        # Bottleneck
        self.bottleneck = MSConvBlock(self.channels[-1], se_reduction=se_reduction)

        # Decoder upsamplers, SKFusion skip connections, and MSConv blocks
        self.upsamplers = nn.ModuleList()
        self.fusions = nn.ModuleList()
        self.decoder_blocks = nn.ModuleList()
        for idx in range(self.num_levels - 2, -1, -1):
            c_high = self.channels[idx + 1]
            c_low = self.channels[idx]
            self.upsamplers.append(
                nn.Sequential(
                    nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False),
                    nn.Conv2d(c_high, c_low, kernel_size=1, bias=True),
                )
            )
            self.fusions.append(
                SKFusion(skip_channels=c_low, dec_channels=c_low, reduction=skfusion_reduction)
            )
            self.decoder_blocks.append(MSConvBlock(c_low, se_reduction=se_reduction))

        self.output_conv = nn.Conv2d(self.channels[0], out_channels, kernel_size=3, padding=1, bias=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feat = self.input_proj(x)
        skips: list[torch.Tensor] = []

        for enc_block, down in zip(self.encoder_blocks, self.downsamplers):
            feat = enc_block(feat)
            skips.append(feat)
            feat = down(feat)

        feat = self.bottleneck(feat)

        for up, fusion, dec_block, skip in zip(
            self.upsamplers,
            self.fusions,
            self.decoder_blocks,
            reversed(skips),
        ):
            feat = up(feat)

            # Align decoder spatial dimensions with encoder skip features.
            if feat.shape[-2:] != skip.shape[-2:]:
                feat = torch.nn.functional.interpolate(
                    feat,
                    size=skip.shape[-2:],
                    mode="bilinear",
                    align_corners=False,
                )

            feat = fusion(skip, feat)
            feat = dec_block(feat)

        return self.output_conv(feat)
