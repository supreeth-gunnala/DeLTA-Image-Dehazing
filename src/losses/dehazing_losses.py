"""Differentiable loss functions for DeLTA Image Dehazing.

Implements:
- CharbonnierLoss
- SSIMLoss
- EdgePreservationLoss
- CombinedDehazingLoss
"""

from __future__ import annotations

from typing import Dict, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F


def _validate_image_pair(pred: torch.Tensor, target: torch.Tensor) -> None:
    """Validate that pred and target are matching 4D [B, 3, H, W] float tensors."""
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
        raise ValueError(
            f"Expected 3 RGB channels in dim=1, got {pred.shape[1]}."
        )
    if not pred.is_floating_point() or not target.is_floating_point():
        raise TypeError(
            f"Expected floating-point tensors, got {pred.dtype} and {target.dtype}."
        )


class CharbonnierLoss(nn.Module):
    """Smooth L1-like Charbonnier reconstruction loss: mean(sqrt((pred - target)^2 + eps^2))."""

    def __init__(self, eps: float = 1e-3) -> None:
        super().__init__()
        if eps <= 0.0:
            raise ValueError(f"eps must be positive, got {eps}.")
        self.eps_sq = float(eps) ** 2

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        _validate_image_pair(pred, target)
        diff = pred - target
        return torch.sqrt(diff * diff + self.eps_sq).mean()


def _create_gaussian_window(window_size: int, sigma: float, channels: int) -> torch.Tensor:
    """Create a 2D Gaussian convolution kernel of shape [channels, 1, window_size, window_size]."""
    coords = torch.arange(window_size, dtype=torch.float32) - (window_size - 1) / 2.0
    g = torch.exp(-(coords ** 2) / (2.0 * sigma * sigma))
    g = g / g.sum()
    window_2d = torch.outer(g, g)
    window_2d = window_2d / window_2d.sum()
    return window_2d.view(1, 1, window_size, window_size).repeat(channels, 1, 1, 1)


class SSIMLoss(nn.Module):
    """Differentiable Structural Similarity (1 - mean SSIM) loss for RGB images in [0, 1]."""

    def __init__(
        self,
        window_size: int = 11,
        sigma: float = 1.5,
        data_range: float = 1.0,
        channels: int = 3,
    ) -> None:
        super().__init__()
        if window_size <= 0 or window_size % 2 == 0:
            raise ValueError(f"window_size must be a positive odd int, got {window_size}.")
        if sigma <= 0.0:
            raise ValueError(f"sigma must be positive, got {sigma}.")
        if channels != 3:
            raise ValueError(f"SSIMLoss expects 3 RGB channels, got {channels}.")

        self.window_size = window_size
        self.channels = channels
        self.c1 = (0.01 * data_range) ** 2
        self.c2 = (0.03 * data_range) ** 2
        self.register_buffer("window", _create_gaussian_window(window_size, sigma, channels))

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        _validate_image_pair(pred, target)

        window = self.window.to(device=pred.device, dtype=pred.dtype)
        pad = self.window_size // 2

        mu1 = F.conv2d(pred, window, padding=pad, groups=self.channels)
        mu2 = F.conv2d(target, window, padding=pad, groups=self.channels)

        mu1_sq = mu1 * mu1
        mu2_sq = mu2 * mu2
        mu1_mu2 = mu1 * mu2

        sigma1_sq = F.conv2d(pred * pred, window, padding=pad, groups=self.channels) - mu1_sq
        sigma2_sq = F.conv2d(target * target, window, padding=pad, groups=self.channels) - mu2_sq
        sigma12 = F.conv2d(pred * target, window, padding=pad, groups=self.channels) - mu1_mu2

        # Clamp variances slightly for numerical stability
        sigma1_sq = torch.clamp(sigma1_sq, min=0.0)
        sigma2_sq = torch.clamp(sigma2_sq, min=0.0)

        numerator = (2.0 * mu1_mu2 + self.c1) * (2.0 * sigma12 + self.c2)
        denominator = (mu1_sq + mu2_sq + self.c1) * (sigma1_sq + sigma2_sq + self.c2)
        ssim_map = numerator / denominator

        return 1.0 - ssim_map.mean()


class EdgePreservationLoss(nn.Module):
    """RGB Sobel gradient L1 loss for preserving sharp edges."""

    def __init__(self, channels: int = 3) -> None:
        super().__init__()
        if channels != 3:
            raise ValueError(f"EdgePreservationLoss expects 3 RGB channels, got {channels}.")
        self.channels = channels

        sobel_x = torch.tensor(
            [[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]],
            dtype=torch.float32,
        )
        sobel_y = sobel_x.t().contiguous()

        self.register_buffer(
            "kernel_x", sobel_x.view(1, 1, 3, 3).repeat(channels, 1, 1, 1)
        )
        self.register_buffer(
            "kernel_y", sobel_y.view(1, 1, 3, 3).repeat(channels, 1, 1, 1)
        )

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        _validate_image_pair(pred, target)

        kx = self.kernel_x.to(device=pred.device, dtype=pred.dtype)
        ky = self.kernel_y.to(device=pred.device, dtype=pred.dtype)

        pred_gx = F.conv2d(pred, kx, padding=1, groups=self.channels)
        pred_gy = F.conv2d(pred, ky, padding=1, groups=self.channels)
        target_gx = F.conv2d(target, kx, padding=1, groups=self.channels)
        target_gy = F.conv2d(target, ky, padding=1, groups=self.channels)

        return 0.5 * (F.l1_loss(pred_gx, target_gx) + F.l1_loss(pred_gy, target_gy))


class CombinedDehazingLoss(nn.Module):
    """Weighted combination of Charbonnier, SSIM, and Edge Preservation losses."""

    def __init__(
        self,
        charbonnier_weight: float = 1.0,
        ssim_weight: float = 0.2,
        edge_weight: float = 0.05,
        charbonnier_eps: float = 1e-3,
    ) -> None:
        super().__init__()
        self.charbonnier_weight = float(charbonnier_weight)
        self.ssim_weight = float(ssim_weight)
        self.edge_weight = float(edge_weight)

        self.charbonnier = CharbonnierLoss(eps=charbonnier_eps)
        self.ssim = SSIMLoss()
        self.edge = EdgePreservationLoss()

    def forward(
        self,
        pred: torch.Tensor,
        target: torch.Tensor,
        return_components: bool = False,
    ) -> Union[torch.Tensor, Tuple[torch.Tensor, Dict[str, torch.Tensor]]]:
        _validate_image_pair(pred, target)

        l_charb = self.charbonnier(pred, target)
        l_ssim = self.ssim(pred, target)
        l_edge = self.edge(pred, target)

        total = (
            self.charbonnier_weight * l_charb
            + self.ssim_weight * l_ssim
            + self.edge_weight * l_edge
        )

        if return_components:
            components = {
                "charbonnier": l_charb.detach(),
                "ssim": l_ssim.detach(),
                "edge": l_edge.detach(),
                "total": total.detach(),
            }
            return total, components
        return total
