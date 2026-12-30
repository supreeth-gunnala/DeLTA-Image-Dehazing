"""Image quality metrics (PSNR, SSIM, MAE, MSE) on RGB [0, 1] tensors."""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F


def _gaussian_window(window_size: int, sigma: float, channels: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    coords = torch.arange(window_size, device=device, dtype=dtype) - (window_size - 1) / 2.0
    g = torch.exp(-(coords ** 2) / (2.0 * sigma ** 2))
    g = g / g.sum()
    window_2d = g[:, None] * g[None, :]
    window = window_2d.expand(channels, 1, window_size, window_size).contiguous()
    return window


def compute_mse(pred: torch.Tensor, target: torch.Tensor) -> float:
    """Compute Mean Squared Error on [0, 1] RGB tensors."""
    pred_c = pred.detach().clamp(0.0, 1.0)
    target_c = target.detach().clamp(0.0, 1.0)
    return float(F.mse_loss(pred_c, target_c).item())


def compute_mae(pred: torch.Tensor, target: torch.Tensor) -> float:
    """Compute Mean Absolute Error on [0, 1] RGB tensors."""
    pred_c = pred.detach().clamp(0.0, 1.0)
    target_c = target.detach().clamp(0.0, 1.0)
    return float(F.l1_loss(pred_c, target_c).item())


def compute_psnr(pred: torch.Tensor, target: torch.Tensor, data_range: float = 1.0) -> float:
    """Compute PSNR (in dB) averaged across the batch on [0, 1] RGB tensors."""
    pred_c = pred.detach().clamp(0.0, data_range)
    target_c = target.detach().clamp(0.0, data_range)
    mse_per_sample = torch.mean((pred_c - target_c) ** 2, dim=(1, 2, 3))
    psnr_values = []
    for mse_val in mse_per_sample:
        val = float(mse_val.item())
        if val <= 1e-12:
            psnr_values.append(100.0)
        else:
            psnr_values.append(10.0 * math.log10((data_range ** 2) / val))
    return sum(psnr_values) / len(psnr_values)


def compute_ssim(
    pred: torch.Tensor,
    target: torch.Tensor,
    window_size: int = 11,
    sigma: float = 1.5,
    data_range: float = 1.0,
) -> float:
    """Compute structural similarity (SSIM) on [0, 1] RGB tensors with data_range=1.0."""
    pred_c = pred.detach().clamp(0.0, data_range).float()
    target_c = target.detach().clamp(0.0, data_range).float()

    _, channels, h, w = pred_c.shape
    eff_win = min(window_size, h, w)
    if eff_win % 2 == 0:
        eff_win = max(1, eff_win - 1)

    window = _gaussian_window(eff_win, sigma, channels, pred_c.device, pred_c.dtype)
    padding = eff_win // 2

    mu1 = F.conv2d(pred_c, window, padding=padding, groups=channels)
    mu2 = F.conv2d(target_c, window, padding=padding, groups=channels)

    mu1_sq = mu1 * mu1
    mu2_sq = mu2 * mu2
    mu1_mu2 = mu1 * mu2

    sigma1_sq = F.conv2d(pred_c * pred_c, window, padding=padding, groups=channels) - mu1_sq
    sigma2_sq = F.conv2d(target_c * target_c, window, padding=padding, groups=channels) - mu2_sq
    sigma12 = F.conv2d(pred_c * target_c, window, padding=padding, groups=channels) - mu1_mu2

    c1 = (0.01 * data_range) ** 2
    c2 = (0.03 * data_range) ** 2

    numerator = (2.0 * mu1_mu2 + c1) * (2.0 * sigma12 + c2)
    denominator = (mu1_sq + mu2_sq + c1) * (sigma1_sq + sigma2_sq + c2)
    ssim_map = numerator / denominator
    return float(ssim_map.mean().item())


def evaluate_metrics(
    pred: torch.Tensor,
    target: torch.Tensor,
    window_size: int = 11,
    sigma: float = 1.5,
) -> dict[str, float]:
    """Compute PSNR, SSIM, MAE, and MSE for a batch of [0, 1] RGB images."""
    return {
        "psnr": compute_psnr(pred, target, data_range=1.0),
        "ssim": compute_ssim(pred, target, window_size=window_size, sigma=sigma, data_range=1.0),
        "mae": compute_mae(pred, target),
        "mse": compute_mse(pred, target),
    }
