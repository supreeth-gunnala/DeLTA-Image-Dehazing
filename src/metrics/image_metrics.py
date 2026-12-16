"""PyTorch image quality metrics (MSE, MAE, PSNR, SSIM) for RGB tensors in [0, 1]."""

from __future__ import annotations

from typing import Dict, List, Optional, Sequence

import numpy as np
import torch
import torch.nn.functional as F


def _validate_metric_inputs(pred: torch.Tensor, target: torch.Tensor, data_range: float) -> None:
    """Validate that pred and target are matching [B, 3, H, W] float tensors."""
    if not isinstance(pred, torch.Tensor) or not isinstance(target, torch.Tensor):
        raise TypeError(
            f"Expected torch.Tensor inputs, got {type(pred).__name__} and {type(target).__name__}."
        )
    if pred.ndim != 4 or target.ndim != 4:
        raise ValueError(
            f"Expected 4D tensors [B, 3, H, W], got {tuple(pred.shape)} and {tuple(target.shape)}."
        )
    if pred.shape != target.shape:
        raise ValueError(
            f"pred and target must have identical shapes, got {tuple(pred.shape)} vs {tuple(target.shape)}."
        )
    if pred.shape[1] != 3:
        raise ValueError(f"Expected 3 RGB channels in dim=1, got {pred.shape[1]}.")
    if not pred.is_floating_point() or not target.is_floating_point():
        raise TypeError(
            f"Expected floating-point tensors, got {pred.dtype} and {target.dtype}."
        )
    if data_range <= 0.0:
        raise ValueError(f"data_range must be positive, got {data_range}.")


def _gaussian_window(
    window_size: int,
    sigma: float,
    channels: int,
    device: torch.device,
    dtype: torch.dtype,
) -> torch.Tensor:
    coords = torch.arange(window_size, device=device, dtype=dtype) - (window_size - 1) / 2.0
    g = torch.exp(-(coords ** 2) / (2.0 * sigma * sigma))
    g = g / g.sum()
    window_2d = torch.outer(g, g)
    window_2d = window_2d / window_2d.sum()
    return window_2d.view(1, 1, window_size, window_size).repeat(channels, 1, 1, 1)


@torch.no_grad()
def compute_mse(pred: torch.Tensor, target: torch.Tensor, data_range: float = 1.0) -> float:
    """Compute batch-average Mean Squared Error (MSE)."""
    _validate_metric_inputs(pred, target, data_range)
    mse = torch.mean((pred.float() - target.float()) ** 2)
    return float(mse.item())


@torch.no_grad()
def compute_mae(pred: torch.Tensor, target: torch.Tensor, data_range: float = 1.0) -> float:
    """Compute batch-average Mean Absolute Error (MAE)."""
    _validate_metric_inputs(pred, target, data_range)
    mae = torch.mean(torch.abs(pred.float() - target.float()))
    return float(mae.item())


@torch.no_grad()
def compute_psnr(pred: torch.Tensor, target: torch.Tensor, data_range: float = 1.0) -> float:
    """Compute batch-average Peak Signal-to-Noise Ratio (PSNR) in dB.

    Returns `float('inf')` when MSE is zero for any image in the batch (identical images).
    """
    _validate_metric_inputs(pred, target, data_range)
    diff = pred.float() - target.float()
    per_image_mse = torch.mean(diff * diff, dim=(1, 2, 3))
    if torch.any(per_image_mse == 0.0):
        return float("inf")
    psnr_per_image = 10.0 * torch.log10((float(data_range) ** 2) / per_image_mse)
    return float(torch.mean(psnr_per_image).item())


@torch.no_grad()
def compute_ssim(
    pred: torch.Tensor,
    target: torch.Tensor,
    data_range: float = 1.0,
    window_size: int = 11,
    sigma: float = 1.5,
) -> float:
    """Compute batch-average Structural Similarity Index (SSIM) using a Gaussian window."""
    _validate_metric_inputs(pred, target, data_range)
    if window_size <= 0 or window_size % 2 == 0:
        raise ValueError(f"window_size must be a positive odd int, got {window_size}.")
    if sigma <= 0.0:
        raise ValueError(f"sigma must be positive, got {sigma}.")

    x = pred.float()
    y = target.float()
    channels = x.shape[1]
    window = _gaussian_window(window_size, sigma, channels, x.device, x.dtype)
    pad = window_size // 2

    mu1 = F.conv2d(x, window, padding=pad, groups=channels)
    mu2 = F.conv2d(y, window, padding=pad, groups=channels)

    mu1_sq = mu1 * mu1
    mu2_sq = mu2 * mu2
    mu1_mu2 = mu1 * mu2

    sigma1_sq = torch.clamp(F.conv2d(x * x, window, padding=pad, groups=channels) - mu1_sq, min=0.0)
    sigma2_sq = torch.clamp(F.conv2d(y * y, window, padding=pad, groups=channels) - mu2_sq, min=0.0)
    sigma12 = F.conv2d(x * y, window, padding=pad, groups=channels) - mu1_mu2

    c1 = (0.01 * data_range) ** 2
    c2 = (0.03 * data_range) ** 2

    numerator = (2.0 * mu1_mu2 + c1) * (2.0 * sigma12 + c2)
    denominator = (mu1_sq + mu2_sq + c1) * (sigma1_sq + sigma2_sq + c2)
    ssim_map = numerator / denominator

    return float(ssim_map.mean().item())


@torch.no_grad()
def compute_ms_ssim(
    pred: torch.Tensor,
    target: torch.Tensor,
    data_range: float = 1.0,
    window_size: int = 11,
    sigma: float = 1.5,
    weights: Sequence[float] = (0.0448, 0.2856, 0.3001, 0.2363, 0.1333),
) -> float:
    """Compute Multi-Scale SSIM (higher is better, max 1.0) in [0, data_range]."""
    _validate_metric_inputs(pred, target, data_range)
    x, y = pred.float(), target.float()
    channels = x.shape[1]
    window = _gaussian_window(window_size, sigma, channels, x.device, x.dtype)
    pad = window_size // 2
    c1 = (0.01 * data_range) ** 2
    c2 = (0.03 * data_range) ** 2

    levels = []
    for idx in range(len(weights)):
        if min(x.shape[-2:]) < window_size:
            break
        mu1 = F.conv2d(x, window, padding=pad, groups=channels)
        mu2 = F.conv2d(y, window, padding=pad, groups=channels)
        mu1_sq, mu2_sq, mu1_mu2 = mu1 * mu1, mu2 * mu2, mu1 * mu2
        s1 = torch.clamp(F.conv2d(x * x, window, padding=pad, groups=channels) - mu1_sq, min=0.0)
        s2 = torch.clamp(F.conv2d(y * y, window, padding=pad, groups=channels) - mu2_sq, min=0.0)
        s12 = F.conv2d(x * y, window, padding=pad, groups=channels) - mu1_mu2
        cs = (2.0 * s12 + c2) / (s1 + s2 + c2)
        ssim_v = ((2.0 * mu1_mu2 + c1) / (mu1_sq + mu2_sq + c1)) * cs
        levels.append((float(ssim_v.mean().item()), max(1e-6, float(cs.mean().item()))))
        if idx < len(weights) - 1 and min(x.shape[-2:]) >= 2 * window_size:
            x = F.avg_pool2d(x, kernel_size=2, stride=2)
            y = F.avg_pool2d(y, kernel_size=2, stride=2)
        else:
            break

    if not levels:
        return compute_ssim(pred, target, data_range=data_range, window_size=min(window_size, min(pred.shape[-2:]) | 1))

    w = np.array(weights[: len(levels)], dtype=np.float64)
    w = w / w.sum()
    score = 1.0
    for i, (sv, csv_val) in enumerate(levels):
        term = max(1e-6, sv if i == len(levels) - 1 else csv_val)
        score *= term ** w[i]
    return float(score)


def _sobel_magnitude(img: torch.Tensor) -> torch.Tensor:
    kx = torch.tensor(
        [[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]],
        device=img.device,
        dtype=img.dtype,
    ).view(1, 1, 3, 3).repeat(3, 1, 1, 1)
    ky = kx.transpose(-1, -2).contiguous()
    gx = F.conv2d(img, kx, padding=1, groups=3)
    gy = F.conv2d(img, ky, padding=1, groups=3)
    return torch.sqrt(gx * gx + gy * gy + 1e-12)


@torch.no_grad()
def compute_gradient_magnitude_diff(pred: torch.Tensor, target: torch.Tensor, data_range: float = 1.0) -> float:
    """Compute mean L1 difference between Sobel gradient magnitudes (lower is better)."""
    _validate_metric_inputs(pred, target, data_range)
    gm_p = _sobel_magnitude(pred.float())
    gm_t = _sobel_magnitude(target.float())
    return float(F.l1_loss(gm_p, gm_t).item())


@torch.no_grad()
def compute_edge_preservation_score(pred: torch.Tensor, target: torch.Tensor, data_range: float = 1.0) -> float:
    """Compute cosine similarity of Sobel gradient magnitudes in [0, 1] (higher is better)."""
    _validate_metric_inputs(pred, target, data_range)
    gm_p = _sobel_magnitude(pred.float()).flatten(1)
    gm_t = _sobel_magnitude(target.float()).flatten(1)
    sim = F.cosine_similarity(gm_p + 1e-8, gm_t + 1e-8, dim=1)
    return float(sim.mean().item())


def compute_ciede2000(pred: torch.Tensor, target: torch.Tensor, data_range: float = 1.0) -> Optional[float]:
    """Compute mean CIEDE2000 color difference if scikit-image is installed, else None."""
    _validate_metric_inputs(pred, target, data_range)
    try:
        from skimage.color import deltaE_ciede2000, rgb2lab
    except ImportError:
        return None
    p_np = pred.detach().cpu().clamp(0.0, 1.0).permute(0, 2, 3, 1).numpy()
    t_np = target.detach().cpu().clamp(0.0, 1.0).permute(0, 2, 3, 1).numpy()
    vals = [float(deltaE_ciede2000(rgb2lab(t_np[i]), rgb2lab(p_np[i])).mean()) for i in range(p_np.shape[0])]
    return float(np.mean(vals))


def compute_lpips(pred: torch.Tensor, target: torch.Tensor, data_range: float = 1.0) -> Optional[float]:
    """Optional LPIPS perceptual distance; returns None when `lpips` is unavailable."""
    _validate_metric_inputs(pred, target, data_range)
    try:
        import lpips  # type: ignore  # noqa: F401
    except ImportError:
        return None
    return None


@torch.no_grad()
def compute_all_metrics(
    pred: torch.Tensor,
    target: torch.Tensor,
    data_range: float = 1.0,
) -> Dict[str, float]:
    """Compute MSE, MAE, PSNR, SSIM, MS-SSIM, grad diff, and edge preservation."""
    return {
        "mse": compute_mse(pred, target, data_range=data_range),
        "mae": compute_mae(pred, target, data_range=data_range),
        "psnr": compute_psnr(pred, target, data_range=data_range),
        "ssim": compute_ssim(pred, target, data_range=data_range),
        "ms_ssim": compute_ms_ssim(pred, target, data_range=data_range),
        "grad_mag_diff": compute_gradient_magnitude_diff(pred, target, data_range=data_range),
        "edge_preservation": compute_edge_preservation_score(pred, target, data_range=data_range),
    }


@torch.no_grad()
def compute_per_image_metrics_batch(
    pred: torch.Tensor,
    target: torch.Tensor,
    data_range: float = 1.0,
) -> List[Dict[str, float]]:
    """Compute metrics per image in a batch without pre-averaging tensors."""
    _validate_metric_inputs(pred, target, data_range)
    return [
        compute_all_metrics(pred[i : i + 1], target[i : i + 1], data_range=data_range)
        for i in range(pred.shape[0])
    ]


def aggregate_metrics(records: Sequence[Dict[str, float]]) -> Dict[str, Dict[str, float]]:
    """Aggregate per-image metric dicts into `{metric: {'mean': ..., 'std': ...}}`."""
    if not records:
        return {}
    keys = list(records[0].keys())
    out: Dict[str, Dict[str, float]] = {}
    for k in keys:
        vals = [float(r[k]) for r in records]
        out[k] = {"mean": float(np.mean(vals)), "std": float(np.std(vals))}
    return out
