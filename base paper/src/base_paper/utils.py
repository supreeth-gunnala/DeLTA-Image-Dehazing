"""Utility functions for configuration, reproducibility, device selection, and spatial padding."""

from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F


def ensure_dir(path: str | Path) -> Path:
    """Create a directory (and parents) if it does not exist and return its Path."""
    p = Path(path)
    p.mkdir(parents=True, exist_ok=True)
    return p


def load_config(config_path: str | Path) -> dict[str, Any]:
    """Load a JSON configuration file."""
    path = Path(config_path)
    if not path.is_file():
        raise FileNotFoundError(f"Configuration file not found: {path}")
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def save_config(config: dict[str, Any], output_path: str | Path) -> None:
    """Save a configuration dictionary to JSON."""
    path = Path(output_path)
    ensure_dir(path.parent)
    with path.open("w", encoding="utf-8") as f:
        json.dump(config, f, indent=2)


def set_seed(seed: int) -> None:
    """Set random seeds across Python, NumPy, and PyTorch for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)


def get_rng_state() -> dict[str, Any]:
    """Capture current RNG states for checkpointing."""
    state: dict[str, Any] = {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch": torch.get_rng_state(),
    }
    if torch.cuda.is_available():
        state["cuda"] = torch.cuda.get_rng_state_all()
    return state


def set_rng_state(state: dict[str, Any]) -> None:
    """Restore RNG states from a checkpoint."""
    if "python" in state:
        random.setstate(state["python"])
    if "numpy" in state:
        np.random.set_state(state["numpy"])
    if "torch" in state:
        torch.set_rng_state(state["torch"].cpu())
    if "cuda" in state and torch.cuda.is_available():
        cuda_states = [s.cpu() for s in state["cuda"]]
        torch.cuda.set_rng_state_all(cuda_states)


def resolve_device(device_spec: str = "auto") -> torch.device:
    """Resolve 'auto', 'cuda', or 'cpu' into a torch.device."""
    if device_spec == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device_spec == "cuda" and not torch.cuda.is_available():
        return torch.device("cpu")
    return torch.device(device_spec)


def pad_to_multiple(
    tensor: torch.Tensor,
    multiple: int,
    mode: str = "reflect",
) -> tuple[torch.Tensor, tuple[int, int]]:
    """Pad a 4D tensor [B, C, H, W] so H and W are divisible by `multiple`.

    Returns the padded tensor and the original (H, W) spatial size.
    """
    _, _, h, w = tensor.shape
    if multiple <= 1:
        return tensor, (h, w)

    pad_h = (multiple - h % multiple) % multiple
    pad_w = (multiple - w % multiple) % multiple
    if pad_h == 0 and pad_w == 0:
        return tensor, (h, w)

    # Reflect padding requires pad < dimension; fall back to replicate for tiny inputs.
    effective_mode = mode if (h > pad_h and w > pad_w) else "replicate"
    padded = F.pad(tensor, (0, pad_w, 0, pad_h), mode=effective_mode)
    return padded, (h, w)


def crop_to_size(tensor: torch.Tensor, height: int, width: int) -> torch.Tensor:
    """Crop a 4D tensor [B, C, H, W] back to (height, width)."""
    return tensor[:, :, :height, :width]
