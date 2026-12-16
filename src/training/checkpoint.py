"""Checkpoint saving, loading, and architecture compatibility validation."""

from __future__ import annotations

from pathlib import Path
import platform
import sys
from typing import Any, Dict, Optional

import torch
import torch.nn as nn


def _collect_software_versions() -> Dict[str, str]:
    return {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "torch": torch.__version__,
    }


def save_checkpoint(
    filepath: str | Path,
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler: Optional[object],
    epoch: int,
    best_val_psnr: float,
    config: Dict[str, Any],
    seed: int,
    scaler: Optional[object] = None,
    best_val_ssim: float = float("-inf"),
    history: Optional[list] = None,
    metadata: Optional[Dict[str, Any]] = None,
) -> Path:
    """Save full training state and reproducibility metadata to `filepath`."""
    path = Path(filepath)
    path.parent.mkdir(parents=True, exist_ok=True)

    model_cfg = config.get("model", {})
    ablation_cfg = {
        k: model_cfg[k]
        for k in (
            "use_haze_cues",
            "use_multiscale_blocks",
            "use_global_context",
            "use_gated_skips",
            "use_residual_output",
        )
        if k in model_cfg
    }

    payload: Dict[str, Any] = {
        "epoch": int(epoch),
        "best_val_psnr": float(best_val_psnr),
        "best_val_ssim": float(best_val_ssim),
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "scheduler_state_dict": scheduler.state_dict() if scheduler is not None else None,
        "scaler_state_dict": scaler.state_dict() if scaler is not None else None,
        "architecture_name": model_cfg.get("name", type(model).__name__),
        "architecture_config": model_cfg,
        "ablation_config": ablation_cfg,
        "loss_config": config.get("loss", {}),
        "optimizer_config": config.get("optimizer", {}),
        "scheduler_config": config.get("scheduler", {}),
        "dataset_split_id": config.get("data", {}).get("split_manifest", "reside6k_seed42"),
        "config": config,
        "seed": int(seed),
        "history": history or [],
        "software_versions": _collect_software_versions(),
        "metadata": metadata or {},
    }
    torch.save(payload, path)
    return path


def validate_checkpoint_compatibility(
    checkpoint: Dict[str, Any],
    expected_model_config: Optional[Dict[str, Any]] = None,
) -> None:
    """Validate that checkpoint architecture metadata matches `expected_model_config`."""
    if not expected_model_config:
        return
    ckpt_arch = checkpoint.get("architecture_config")
    if not ckpt_arch:
        return

    ckpt_name = str(ckpt_arch.get("name", "")).lower()
    exp_name = str(expected_model_config.get("name", "")).lower()
    if ckpt_name and exp_name and ckpt_name != exp_name:
        raise ValueError(
            f"Incompatible checkpoint architecture: checkpoint has '{ckpt_name}', "
            f"expected '{exp_name}'."
        )

    if list(ckpt_arch.get("channels", [])) != list(expected_model_config.get("channels", [])):
        if ckpt_arch.get("channels") and expected_model_config.get("channels"):
            raise ValueError(
                f"Incompatible checkpoint channels: checkpoint has {ckpt_arch.get('channels')}, "
                f"expected {expected_model_config.get('channels')}."
            )

    for flag in (
        "use_haze_cues",
        "use_multiscale_blocks",
        "use_global_context",
        "use_gated_skips",
        "use_residual_output",
    ):
        if flag in ckpt_arch and flag in expected_model_config:
            if bool(ckpt_arch[flag]) != bool(expected_model_config[flag]):
                raise ValueError(
                    f"Incompatible ablation flag '{flag}': checkpoint has {ckpt_arch[flag]}, "
                    f"expected {expected_model_config[flag]}."
                )


def load_checkpoint(
    filepath: str | Path,
    model: nn.Module,
    optimizer: Optional[torch.optim.Optimizer] = None,
    scheduler: Optional[object] = None,
    scaler: Optional[object] = None,
    map_location: str | torch.device = "cpu",
    expected_model_config: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Safely load a checkpoint, validate architecture compatibility, and restore state."""
    path = Path(filepath)
    if not path.is_file():
        raise FileNotFoundError(f"Checkpoint file not found: {path}")

    checkpoint = torch.load(path, map_location=map_location, weights_only=False)
    if "model_state_dict" not in checkpoint:
        raise KeyError(f"Checkpoint '{path}' is missing 'model_state_dict'.")

    validate_checkpoint_compatibility(checkpoint, expected_model_config=expected_model_config)

    try:
        model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    except RuntimeError as exc:
        raise ValueError(
            f"Checkpoint '{path}' weights are incompatible with target model "
            f"{type(model).__name__}: {exc}"
        ) from exc

    if optimizer is not None and checkpoint.get("optimizer_state_dict") is not None:
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])

    if scheduler is not None and checkpoint.get("scheduler_state_dict") is not None:
        scheduler.load_state_dict(checkpoint["scheduler_state_dict"])

    if scaler is not None and checkpoint.get("scaler_state_dict") is not None:
        scaler.load_state_dict(checkpoint["scaler_state_dict"])

    return checkpoint
