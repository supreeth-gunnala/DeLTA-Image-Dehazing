"""Three-column visual comparison utilities (Hazy | MCGA-Net Restored | Ground Truth)."""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import numpy as np
import torch


def _tensor_to_uint8_hwc(tensor: torch.Tensor) -> np.ndarray:
    """Convert a [3, H, W] float tensor in [0, 1] to uint8 [H, W, 3] numpy array."""
    t = tensor.detach().cpu().clamp(0.0, 1.0)
    arr = (t.permute(1, 2, 0).numpy() * 255.0).round().astype(np.uint8)
    return arr


def save_comparison_image(
    hazy: torch.Tensor,
    restored: torch.Tensor,
    clear: torch.Tensor,
    save_path: str | Path,
    pair_id: Optional[str] = None,
    psnr_val: Optional[float] = None,
    ssim_val: Optional[float] = None,
) -> Path:
    """Save a 3-column comparison image: Original Hazy | MCGA-Net Restored | Ground Truth."""
    out_path = Path(save_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    hazy_np = _tensor_to_uint8_hwc(hazy)
    restored_np = _tensor_to_uint8_hwc(restored)
    clear_np = _tensor_to_uint8_hwc(clear)

    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        h, w, _ = hazy_np.shape
        dpi = 100
        fig_w = max(9.0, (w * 3) / dpi)
        fig_h = max(3.5, h / dpi + 0.8)

        fig, axes = plt.subplots(1, 3, figsize=(fig_w, fig_h), dpi=dpi)
        titles = ["Original Hazy", "MCGA-Net Restored", "Ground-Truth Clear"]
        images = [hazy_np, restored_np, clear_np]

        for ax, img, title in zip(axes, images, titles):
            ax.imshow(img, vmin=0, vmax=255)
            ax.set_title(title, fontsize=11)
            ax.axis("off")

        if pair_id is not None or psnr_val is not None:
            meta_parts = []
            if pair_id is not None:
                meta_parts.append(f"Image: {pair_id}")
            if psnr_val is not None:
                meta_parts.append(f"PSNR: {psnr_val:.2f} dB")
            if ssim_val is not None:
                meta_parts.append(f"SSIM: {ssim_val:.4f}")
            fig.suptitle(" | ".join(meta_parts), fontsize=12)

        fig.tight_layout()
        fig.savefig(out_path, dpi=dpi, bbox_inches="tight")
        plt.close(fig)
    except ImportError:
        from PIL import Image

        concat = np.concatenate([hazy_np, restored_np, clear_np], axis=1)
        Image.fromarray(concat).save(out_path)

    return out_path
