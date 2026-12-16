"""Qualitative visualization: error maps, heatmaps, edge maps, and multi-model grids."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Optional

import numpy as np
import torch
import torch.nn.functional as F

from src.evaluation.visualization import _tensor_to_uint8_hwc


def _sobel_edge_map(tensor: torch.Tensor) -> np.ndarray:
    """Compute normalized [H, W] Sobel edge magnitude for display."""
    t = tensor.detach().cpu().float().unsqueeze(0)
    gray = 0.299 * t[:, 0:1] + 0.587 * t[:, 1:2] + 0.114 * t[:, 2:3]
    kx = torch.tensor([[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]]).view(1, 1, 3, 3)
    ky = kx.transpose(-1, -2).contiguous()
    gx = F.conv2d(gray, kx, padding=1)
    gy = F.conv2d(gray, ky, padding=1)
    mag = torch.sqrt(gx * gx + gy * gy + 1e-12)[0, 0].numpy()
    max_val = float(mag.max())
    return (mag / max_val) if max_val > 0.0 else mag


def save_detailed_sample_analysis(
    hazy: torch.Tensor,
    restored: torch.Tensor,
    clear: torch.Tensor,
    save_path: str | Path,
    pair_id: Optional[str] = None,
) -> Path:
    """Save 6-panel figure: Hazy, Restored, GT, Abs Error, Heatmap, Edge Comparison."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out_path = Path(save_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    hazy_np = _tensor_to_uint8_hwc(hazy)
    restored_np = _tensor_to_uint8_hwc(restored)
    clear_np = _tensor_to_uint8_hwc(clear)

    abs_err = torch.abs(restored.detach().cpu() - clear.detach().cpu()).clamp(0.0, 1.0)
    err_rgb = (abs_err.permute(1, 2, 0).numpy() * 255.0).round().astype(np.uint8)
    err_heat = abs_err.mean(dim=0).numpy()
    edge_restored = _sobel_edge_map(restored)

    fig, axes = plt.subplots(2, 3, figsize=(13.5, 8.5), dpi=150)
    panels = [
        (axes[0, 0], hazy_np, "Hazy Input", None),
        (axes[0, 1], restored_np, "Model Restored", None),
        (axes[0, 2], clear_np, "Ground Truth", None),
        (axes[1, 0], err_rgb, "Absolute Error Map", None),
        (axes[1, 1], err_heat, "Difference Heatmap", "inferno"),
        (axes[1, 2], edge_restored, "Restored Edge Map", "gray"),
    ]
    for ax, img, title, cmap in panels:
        if cmap is None:
            ax.imshow(img, vmin=0, vmax=255)
        else:
            ax.imshow(img, cmap=cmap)
        ax.set_title(title, fontsize=10)
        ax.axis("off")

    if pair_id:
        fig.suptitle(f"Qualitative Analysis — {pair_id}", fontsize=12)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return out_path


def save_multi_model_comparison_grid(
    hazy: torch.Tensor,
    clear: torch.Tensor,
    model_outputs: Dict[str, torch.Tensor],
    save_path: str | Path,
    pair_id: Optional[str] = None,
) -> Path:
    """Save a side-by-side comparison grid across multiple models on the same sample."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out_path = Path(save_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    items = [("Hazy Input", _tensor_to_uint8_hwc(hazy))]
    for name, out_t in model_outputs.items():
        items.append((name, _tensor_to_uint8_hwc(out_t)))
    items.append(("Ground Truth", _tensor_to_uint8_hwc(clear)))

    cols = len(items)
    fig, axes = plt.subplots(1, cols, figsize=(3.2 * cols, 3.6), dpi=150)
    if cols == 1:
        axes = [axes]

    for ax, (title, img) in zip(axes, items):
        ax.imshow(img, vmin=0, vmax=255)
        ax.set_title(title, fontsize=9)
        ax.axis("off")

    if pair_id:
        fig.suptitle(f"Model Comparison — {pair_id}", fontsize=11)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return out_path
