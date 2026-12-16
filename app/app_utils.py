"""Testable helper utilities for the DeLTA Image Dehazing Streamlit app."""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Any, Dict, List

from PIL import Image
import torch
from torchvision.transforms import functional as TF

from src.inference import DehazingPredictor
from src.metrics import compute_all_metrics


def discover_checkpoints(search_roots: tuple[str, ...] = ("outputs/checkpoints", "outputs/experiments/runs")) -> List[Path]:
    """Find available `.pth` checkpoints without downloading or fabricating anything."""
    found: List[Path] = []
    for root in search_roots:
        p = Path(root)
        if p.is_dir():
            found.extend(sorted(p.rglob("*.pth")))
    return found


def load_csv_rows(csv_path: str | Path) -> List[Dict[str, str]]:
    path = Path(csv_path)
    if not path.is_file():
        return []
    with path.open("r", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def run_single_image_dehaze(
    pil_image: Image.Image,
    checkpoint_path: str | Path,
    device_pref: str = "cpu",
) -> Dict[str, Any]:
    """Run ground-truth-free inference on a PIL image using `DehazingPredictor`."""
    predictor = DehazingPredictor(checkpoint_path=checkpoint_path, device_pref=device_pref)
    rgb = pil_image.convert("RGB")
    tensor = TF.to_tensor(rgb).unsqueeze(0)
    restored, elapsed_ms = predictor.predict_tensor(tensor)
    arr = (restored[0].cpu().permute(1, 2, 0).numpy() * 255.0).round().clip(0, 255).astype("uint8")
    return {
        "restored_image": Image.fromarray(arr),
        "inference_ms": elapsed_ms,
        "model_name": predictor.model_name,
    }


def compute_pair_metrics_from_pil(
    pred_img: Image.Image,
    gt_img: Image.Image,
) -> Dict[str, float]:
    """Compute PSNR, SSIM, MAE, MSE, MS-SSIM between two same-sized RGB PIL images."""
    p_rgb = pred_img.convert("RGB")
    g_rgb = gt_img.convert("RGB")
    if p_rgb.size != g_rgb.size:
        raise ValueError(
            f"Image sizes must match for metric calculation: {p_rgb.size} vs {g_rgb.size}."
        )
    p_t = TF.to_tensor(p_rgb).unsqueeze(0)
    g_t = TF.to_tensor(g_rgb).unsqueeze(0)
    return compute_all_metrics(p_t, g_t, data_range=1.0)
