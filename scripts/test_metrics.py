"""Verification tests for image quality metrics (MSE, MAE, PSNR, SSIM)."""

from __future__ import annotations

import math
from pathlib import Path
import sys

import torch

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.metrics import (
    compute_all_metrics,
    compute_mae,
    compute_mse,
    compute_psnr,
    compute_ssim,
)


def main() -> None:
    torch.manual_seed(42)

    # 1. Identical images
    img = torch.rand(2, 3, 64, 64)
    id_metrics = compute_all_metrics(img, img.clone(), data_range=1.0)
    assert id_metrics["mse"] == 0.0, f"Expected MSE=0.0, got {id_metrics['mse']}"
    assert id_metrics["mae"] == 0.0, f"Expected MAE=0.0, got {id_metrics['mae']}"
    assert math.isinf(id_metrics["psnr"]), f"Expected PSNR=inf, got {id_metrics['psnr']}"
    assert math.isclose(id_metrics["ssim"], 1.0, abs_tol=1e-5), f"Expected SSIM=1.0, got {id_metrics['ssim']}"
    print(
        f"[PASS] Identical images: MSE={id_metrics['mse']:.6f}, MAE={id_metrics['mae']:.6f}, "
        f"PSNR={id_metrics['psnr']}, SSIM={id_metrics['ssim']:.6f}"
    )

    # 2. Different images (batch input)
    pred = torch.rand(4, 3, 64, 64)
    target = torch.rand(4, 3, 64, 64)
    mse = compute_mse(pred, target)
    mae = compute_mae(pred, target)
    psnr = compute_psnr(pred, target)
    ssim = compute_ssim(pred, target)
    for name, val in [("MSE", mse), ("MAE", mae), ("PSNR", psnr), ("SSIM", ssim)]:
        assert math.isfinite(val), f"{name} is not finite: {val}"
    assert mse > 0.0 and mae > 0.0 and 0.0 < psnr < 50.0 and -1.0 <= ssim <= 1.0
    print(
        f"[PASS] Batch different images (B=4): MSE={mse:.6f}, MAE={mae:.6f}, "
        f"PSNR={psnr:.4f} dB, SSIM={ssim:.6f}"
    )

    # 3. Invalid shapes
    bad_cases = [
        (torch.rand(3, 64, 64), torch.rand(3, 64, 64), "3D tensor"),
        (torch.rand(1, 3, 64, 64), torch.rand(1, 3, 32, 32), "mismatched spatial shapes"),
        (torch.rand(1, 1, 64, 64), torch.rand(1, 1, 64, 64), "non-RGB 1-channel tensor"),
    ]
    for a, b, desc in bad_cases:
        raised = False
        try:
            compute_psnr(a, b)
        except ValueError:
            raised = True
        assert raised, f"Expected ValueError for {desc}"
    print("[PASS] Invalid shape validation raised ValueError as expected.")


if __name__ == "__main__":
    main()
