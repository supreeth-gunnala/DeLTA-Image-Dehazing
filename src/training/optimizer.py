"""Optimizer builder for MCGA-Net training."""

from __future__ import annotations

from typing import Any, Dict

import torch
import torch.nn as nn


def build_optimizer(model: nn.Module, opt_cfg: Dict[str, Any]) -> torch.optim.Optimizer:
    """Build optimizer from configuration (defaults to AdamW, lr=1e-4, weight_decay=1e-5)."""
    name = str(opt_cfg.get("name", "AdamW")).lower()
    lr = float(opt_cfg.get("lr", 1e-4))
    weight_decay = float(opt_cfg.get("weight_decay", 1e-5))
    betas = tuple(float(b) for b in opt_cfg.get("betas", (0.9, 0.999)))

    params = [p for p in model.parameters() if p.requires_grad]
    if not params:
        raise ValueError("Model has no trainable parameters.")

    if name == "adamw":
        return torch.optim.AdamW(params, lr=lr, weight_decay=weight_decay, betas=betas)
    if name == "adam":
        return torch.optim.Adam(params, lr=lr, weight_decay=weight_decay, betas=betas)
    raise ValueError(f"Unsupported optimizer '{name}'. Supported: 'AdamW', 'Adam'.")
