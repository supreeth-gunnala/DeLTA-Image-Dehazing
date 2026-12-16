"""MCGA-Net ablation suite definitions."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List

ABLATION_VARIANTS: List[Dict[str, object]] = [
    {
        "id": "Full MCGA-Net",
        "config_file": "configs/experiments/mcga_net.json",
        "use_haze_cues": True,
        "use_multiscale_blocks": True,
        "use_global_context": True,
        "use_gated_skips": True,
        "use_residual_output": True,
    },
    {
        "id": "Ablation A1 (No Haze Cues)",
        "config_file": "configs/experiments/ablation_no_cues.json",
        "use_haze_cues": False,
        "use_multiscale_blocks": True,
        "use_global_context": True,
        "use_gated_skips": True,
        "use_residual_output": True,
    },
    {
        "id": "Ablation A2 (No Multi-Scale)",
        "config_file": "configs/experiments/ablation_no_multiscale.json",
        "use_haze_cues": True,
        "use_multiscale_blocks": False,
        "use_global_context": True,
        "use_gated_skips": True,
        "use_residual_output": True,
    },
    {
        "id": "Ablation A3 (No Global Context)",
        "config_file": "configs/experiments/ablation_no_global_context.json",
        "use_haze_cues": True,
        "use_multiscale_blocks": True,
        "use_global_context": False,
        "use_gated_skips": True,
        "use_residual_output": True,
    },
    {
        "id": "Ablation A4 (No Gated Skips)",
        "config_file": "configs/experiments/ablation_no_gated_skips.json",
        "use_haze_cues": True,
        "use_multiscale_blocks": True,
        "use_global_context": True,
        "use_gated_skips": False,
        "use_residual_output": True,
    },
    {
        "id": "Ablation A5 (No Residual Output)",
        "config_file": "configs/experiments/ablation_no_residual_output.json",
        "use_haze_cues": True,
        "use_multiscale_blocks": True,
        "use_global_context": True,
        "use_gated_skips": True,
        "use_residual_output": False,
    },
]


def get_ablation_config_paths() -> List[Path]:
    """Return paths to all ablation configs (including Full MCGA-Net)."""
    return [Path(str(item["config_file"])) for item in ABLATION_VARIANTS]
