"""Common model factory for U-Net, CA-U-Net, and MCGA-Net (including ablations)."""

from __future__ import annotations

from typing import Any, Dict, Optional, Tuple

import torch.nn as nn

from src.models.ca_unet import CA_UNet
from src.models.mcga_net import MCGA_Net
from src.models.unet import UNet

SUPPORTED_MODELS = ("unet", "ca_unet", "mcga_net")


def _parse_channels(raw_channels: Any) -> Tuple[int, int, int, int, int]:
    if not isinstance(raw_channels, (list, tuple)) or len(raw_channels) != 5:
        raise ValueError(
            f"'channels' must be a list/tuple of 5 positive integers, got {raw_channels!r}."
        )
    channels = tuple(int(c) for c in raw_channels)
    if any(c <= 0 for c in channels):
        raise ValueError(f"All channel widths must be positive, got {channels}.")
    return channels  # type: ignore[return-value]


def build_model(
    model_name: str,
    model_config: Optional[Dict[str, Any]] = None,
) -> nn.Module:
    """Construct a dehazing model from `model_name` and `model_config`.

    Supported `model_name` values:
        - `unet`: Standard 5-level U-Net baseline.
        - `ca_unet`: 5-level Channel-Attention U-Net (SE) baseline.
        - `mcga_net`: Multi-Cue Guided Global-Context U-Net (supports ablation flags).
    """
    if not isinstance(model_name, str) or not model_name.strip():
        raise ValueError(f"model_name must be a non-empty string, got {model_name!r}.")

    key = model_name.strip().lower()
    if key not in SUPPORTED_MODELS:
        raise ValueError(
            f"Unsupported model_name '{model_name}'. Supported models: {SUPPORTED_MODELS}."
        )

    cfg = dict(model_config) if model_config is not None else {}
    in_channels = int(cfg.get("in_channels", 3))
    channels = _parse_channels(cfg.get("channels", (24, 40, 64, 96, 128)))

    if key == "unet":
        return UNet(in_channels=in_channels, channels=channels)

    if key == "ca_unet":
        reduction = int(cfg.get("reduction", 16))
        return CA_UNet(in_channels=in_channels, channels=channels, reduction=reduction)

    # mcga_net
    return MCGA_Net(
        in_channels=in_channels,
        channels=channels,
        cue_channels=int(cfg.get("cue_channels", 16)),
        use_haze_cues=bool(cfg.get("use_haze_cues", True)),
        use_multiscale_blocks=bool(cfg.get("use_multiscale_blocks", True)),
        use_global_context=bool(cfg.get("use_global_context", True)),
        use_gated_skips=bool(cfg.get("use_gated_skips", True)),
        use_residual_output=bool(cfg.get("use_residual_output", True)),
    )


def get_model_parameter_counts(model: nn.Module) -> Dict[str, int]:
    """Return total and trainable parameter counts for a constructed model."""
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return {"total_params": total, "trainable_params": trainable}
