"""MCGA-Net (Multi-Cue Guided Global-Context U-Net) for single-image dehazing."""

from __future__ import annotations

from typing import Tuple

import torch
import torch.nn as nn

from src.models.blocks import (
    CueEncoder,
    CueGuidedModulation,
    GatedDecoderBlock,
    GlobalContextBlock,
    HazeCueExtractor,
    MultiScaleResidualBlock,
    StandardResidualBlock,
    SingleScaleResidualBlock,
    make_group_norm,
)


def _make_downsample(in_channels: int, out_channels: int) -> nn.Sequential:
    """Stride-2 convolution downsampling block."""
    return nn.Sequential(
        nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=2, padding=1, bias=False),
        make_group_norm(out_channels),
        nn.GELU(),
    )


class MCGA_Net(nn.Module):
    """Multi-Cue Guided Global-Context U-Net (MCGA-Net).

    Args:
        in_channels: Number of input image channels (must be 3 for RGB).
        channels: Five-stage channel widths `(E1, E2, E3, E4, Bottleneck)`.
            Defaults to `(24, 40, 64, 96, 128)`.
        cue_channels: Output channels of the lightweight `CueEncoder`.
    """

    def __init__(
        self,
        in_channels: int = 3,
        channels: Tuple[int, int, int, int, int] = (24, 40, 64, 96, 128),
        cue_channels: int = 16,
        use_haze_cues: bool = True,
        use_multiscale_blocks: bool = True,
        use_global_context: bool = True,
        use_gated_skips: bool = True,
        use_residual_output: bool = True,
    ) -> None:
        super().__init__()
        if in_channels != 3:
            raise ValueError(f"MCGA_Net expects 3 RGB input channels, got {in_channels}.")
        if len(channels) != 5 or any(c <= 0 for c in channels):
            raise ValueError(f"channels must be a 5-tuple of positive ints, got {channels}.")

        c1, c2, c3, c4, c5 = channels
        self.channels = channels
        self.use_haze_cues = use_haze_cues
        self.use_multiscale_blocks = use_multiscale_blocks
        self.use_global_context = use_global_context
        self.use_gated_skips = use_gated_skips
        self.use_residual_output = use_residual_output

        res_block_cls = MultiScaleResidualBlock if use_multiscale_blocks else SingleScaleResidualBlock

        # 1. Multi-cue haze guidance
        self.cue_extractor = HazeCueExtractor() if use_haze_cues else None
        self.cue_encoder = CueEncoder(in_channels=4, hidden_channels=cue_channels) if use_haze_cues else None

        # 2. Lightweight encoder
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, c1, kernel_size=3, padding=1, bias=False),
            make_group_norm(c1),
            nn.GELU(),
        )

        self.enc1 = res_block_cls(c1)
        self.mod1 = CueGuidedModulation(cue_channels, c1) if use_haze_cues else None

        self.down1 = _make_downsample(c1, c2)
        self.enc2 = res_block_cls(c2)
        self.mod2 = CueGuidedModulation(cue_channels, c2) if use_haze_cues else None

        self.down2 = _make_downsample(c2, c3)
        self.enc3 = res_block_cls(c3)
        self.mod3 = CueGuidedModulation(cue_channels, c3) if use_haze_cues else None

        self.down3 = _make_downsample(c3, c4)
        self.enc4 = res_block_cls(c4)
        self.mod4 = CueGuidedModulation(cue_channels, c4) if use_haze_cues else None

        self.down4 = _make_downsample(c4, c5)
        self.bottleneck_res = res_block_cls(c5)
        self.mod5 = CueGuidedModulation(cue_channels, c5) if use_haze_cues else None

        # 3. Global context bottleneck
        self.global_context = GlobalContextBlock(c5) if use_global_context else nn.Identity()

        # 4. Gated decoder
        self.dec4 = GatedDecoderBlock(c5, c4, c4, use_gate=use_gated_skips, use_multiscale=use_multiscale_blocks)
        self.dec3 = GatedDecoderBlock(c4, c3, c3, use_gate=use_gated_skips, use_multiscale=use_multiscale_blocks)
        self.dec2 = GatedDecoderBlock(c3, c2, c2, use_gate=use_gated_skips, use_multiscale=use_multiscale_blocks)
        self.dec1 = GatedDecoderBlock(c2, c1, c1, use_gate=use_gated_skips, use_multiscale=use_multiscale_blocks)

        # 5. Residual or direct reconstruction head
        self.output_conv = nn.Conv2d(c1, 3, kernel_size=3, padding=1, bias=True)
        if use_residual_output:
            nn.init.zeros_(self.output_conv.weight)
            nn.init.zeros_(self.output_conv.bias)

    def _validate_input(self, x: torch.Tensor) -> None:
        if not isinstance(x, torch.Tensor):
            raise TypeError(f"Expected input to be a torch.Tensor, got {type(x).__name__}.")
        if x.ndim != 4:
            raise ValueError(
                f"Expected 4D input tensor [B, 3, H, W], got shape {tuple(x.shape)}."
            )
        if x.shape[1] != 3:
            raise ValueError(
                f"Expected 3 RGB channels in dim=1, got {x.shape[1]} (shape {tuple(x.shape)})."
            )
        if x.shape[2] <= 0 or x.shape[3] <= 0:
            raise ValueError(
                f"Expected positive spatial dimensions, got shape {tuple(x.shape)}."
            )
        if not x.is_floating_point():
            raise TypeError(f"Expected floating-point input tensor, got dtype {x.dtype}.")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        self._validate_input(x)

        # Multi-cue extraction & encoding
        encoded_cues = (
            self.cue_encoder(self.cue_extractor(x))
            if self.use_haze_cues and self.cue_extractor is not None and self.cue_encoder is not None
            else None
        )

        # Encoder path with optional cue-guided modulation
        e1 = self.enc1(self.stem(x))
        if self.mod1 is not None and encoded_cues is not None:
            e1 = self.mod1(e1, encoded_cues)

        e2 = self.enc2(self.down1(e1))
        if self.mod2 is not None and encoded_cues is not None:
            e2 = self.mod2(e2, encoded_cues)

        e3 = self.enc3(self.down2(e2))
        if self.mod3 is not None and encoded_cues is not None:
            e3 = self.mod3(e3, encoded_cues)

        e4 = self.enc4(self.down3(e3))
        if self.mod4 is not None and encoded_cues is not None:
            e4 = self.mod4(e4, encoded_cues)

        # Bottleneck + global context
        b = self.bottleneck_res(self.down4(e4))
        if self.mod5 is not None and encoded_cues is not None:
            b = self.mod5(b, encoded_cues)
        b = self.global_context(b)

        # Gated decoder path (exact skip-size upsampling)
        d4 = self.dec4(b, e4)
        d3 = self.dec3(d4, e3)
        d2 = self.dec2(d3, e2)
        d1 = self.dec1(d2, e1)

        # Residual or direct RGB reconstruction in [0, 1]
        out = self.output_conv(d1)
        if self.use_residual_output:
            return torch.clamp(x + out, 0.0, 1.0)
        return torch.sigmoid(out)
