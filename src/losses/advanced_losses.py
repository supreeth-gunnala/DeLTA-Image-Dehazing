"""Extended loss suite and configurable loss experiments (A-E) for DeLTA Image Dehazing."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Optional, Sequence, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.losses.dehazing_losses import (
    CharbonnierLoss,
    EdgePreservationLoss,
    SSIMLoss,
    _create_gaussian_window,
    _validate_image_pair,
)


class L1ReconstructionLoss(nn.Module):
    """Mean L1 pixel reconstruction loss."""

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        _validate_image_pair(pred, target)
        return F.l1_loss(pred, target)


class L2ReconstructionLoss(nn.Module):
    """Mean L2 (MSE) pixel reconstruction loss."""

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        _validate_image_pair(pred, target)
        return F.mse_loss(pred, target)


class MSSSIMLoss(nn.Module):
    """Differentiable Multi-Scale SSIM (1 - MS-SSIM) loss for RGB images in [0, 1]."""

    DEFAULT_WEIGHTS = (0.0448, 0.2856, 0.3001, 0.2363, 0.1333)

    def __init__(
        self,
        window_size: int = 11,
        sigma: float = 1.5,
        data_range: float = 1.0,
        weights: Sequence[float] = DEFAULT_WEIGHTS,
    ) -> None:
        super().__init__()
        self.window_size = window_size
        self.c1 = (0.01 * data_range) ** 2
        self.c2 = (0.03 * data_range) ** 2
        self.weights = list(weights)
        self.register_buffer("window", _create_gaussian_window(window_size, sigma, 3))

    def _ssim_and_cs(
        self, x: torch.Tensor, y: torch.Tensor, window: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        pad = self.window_size // 2
        mu1 = F.conv2d(x, window, padding=pad, groups=3)
        mu2 = F.conv2d(y, window, padding=pad, groups=3)
        mu1_sq, mu2_sq, mu1_mu2 = mu1 * mu1, mu2 * mu2, mu1 * mu2

        sigma1_sq = torch.clamp(F.conv2d(x * x, window, padding=pad, groups=3) - mu1_sq, min=0.0)
        sigma2_sq = torch.clamp(F.conv2d(y * y, window, padding=pad, groups=3) - mu2_sq, min=0.0)
        sigma12 = F.conv2d(x * y, window, padding=pad, groups=3) - mu1_mu2

        cs_map = (2.0 * sigma12 + self.c2) / (sigma1_sq + sigma2_sq + self.c2)
        ssim_map = ((2.0 * mu1_mu2 + self.c1) / (mu1_sq + mu2_sq + self.c1)) * cs_map
        return ssim_map.mean(), torch.clamp(cs_map.mean(), min=1e-6)

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        _validate_image_pair(pred, target)
        window = self.window.to(device=pred.device, dtype=pred.dtype)

        x, y = pred, target
        levels = []
        for idx, _ in enumerate(self.weights):
            if min(x.shape[-2:]) < self.window_size:
                break
            ssim_val, cs_val = self._ssim_and_cs(x, y, window)
            levels.append((ssim_val, cs_val))
            if idx < len(self.weights) - 1 and min(x.shape[-2:]) >= 2 * self.window_size:
                x = F.avg_pool2d(x, kernel_size=2, stride=2)
                y = F.avg_pool2d(y, kernel_size=2, stride=2)
            else:
                break

        if not levels:
            ssim_val, _ = self._ssim_and_cs(pred, target, window)
            return 1.0 - ssim_val

        used_weights = torch.tensor(self.weights[: len(levels)], device=pred.device, dtype=pred.dtype)
        used_weights = used_weights / used_weights.sum()

        # Weighted product across scales (using clamped positive terms for stable gradients)
        ms_ssim = torch.ones((), device=pred.device, dtype=pred.dtype)
        for i, (ssim_v, cs_v) in enumerate(levels):
            term = torch.clamp(ssim_v if i == len(levels) - 1 else cs_v, min=1e-6)
            ms_ssim = ms_ssim * (term ** used_weights[i])
        return 1.0 - ms_ssim


class GradientConsistencyLoss(nn.Module):
    """L1 consistency of horizontal and vertical finite-difference image gradients."""

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        _validate_image_pair(pred, target)
        pred_dx = pred[:, :, :, 1:] - pred[:, :, :, :-1]
        target_dx = target[:, :, :, 1:] - target[:, :, :, :-1]
        pred_dy = pred[:, :, 1:, :] - pred[:, :, :-1, :]
        target_dy = target[:, :, 1:, :] - target[:, :, :-1, :]
        return 0.5 * (F.l1_loss(pred_dx, target_dx) + F.l1_loss(pred_dy, target_dy))


class ColorConsistencyLoss(nn.Module):
    """RGB color-angle cosine loss + global channel-mean L1 consistency."""

    def __init__(self, angle_weight: float = 1.0, mean_weight: float = 0.5, eps: float = 1e-6) -> None:
        super().__init__()
        self.angle_weight = float(angle_weight)
        self.mean_weight = float(mean_weight)
        self.eps = float(eps)

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        _validate_image_pair(pred, target)
        cos_sim = F.cosine_similarity(pred + self.eps, target + self.eps, dim=1)
        angle_loss = (1.0 - cos_sim).mean()
        mean_loss = F.l1_loss(pred.mean(dim=(2, 3)), target.mean(dim=(2, 3)))
        return self.angle_weight * angle_loss + self.mean_weight * mean_loss


class FrequencyDomainLoss(nn.Module):
    """2D FFT amplitude & complex spectrum L1 loss."""

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        _validate_image_pair(pred, target)
        pred_fft = torch.fft.rfft2(pred.float(), norm="ortho")
        target_fft = torch.fft.rfft2(target.float(), norm="ortho")
        amp_loss = F.l1_loss(torch.abs(pred_fft), torch.abs(target_fft))
        spec_loss = F.l1_loss(torch.view_as_real(pred_fft), torch.view_as_real(target_fft))
        return 0.5 * (amp_loss + spec_loss)


def is_perceptual_loss_available(weights_path: Optional[str | Path] = None) -> bool:
    """Return True only if a local pretrained feature-extractor checkpoint is explicitly provided."""
    if weights_path is None:
        return False
    return Path(weights_path).is_file()


class PerceptualLoss(nn.Module):
    """Optional VGG-based perceptual loss requiring locally stored pretrained weights.

    Never downloads weights automatically and never uses randomly initialized weights.
    """

    def __init__(self, weights_path: Optional[str | Path] = None) -> None:
        super().__init__()
        if not is_perceptual_loss_available(weights_path):
            raise RuntimeError(
                "PerceptualLoss is unavailable: no local pretrained weights file was provided "
                "(automatic downloads are disabled)."
            )
        import torchvision.models as tv_models

        vgg = tv_models.vgg16(weights=None)
        state = torch.load(Path(weights_path), map_location="cpu", weights_only=True)
        vgg.load_state_dict(state)
        self.features = vgg.features[:16].eval()
        for p in self.features.parameters():
            p.requires_grad = False

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        _validate_image_pair(pred, target)
        return F.l1_loss(self.features(pred), self.features(target))


LOSS_EXPERIMENTS: Dict[str, Dict[str, float]] = {
    "A_charbonnier": {"charbonnier": 1.0},
    "B_charbonnier_ssim": {"charbonnier": 1.0, "ssim": 0.2},
    "C_charbonnier_ssim_edge": {"charbonnier": 1.0, "ssim": 0.2, "edge": 0.05},
    "D_charbonnier_ssim_edge_color": {"charbonnier": 1.0, "ssim": 0.2, "edge": 0.05, "color": 0.1},
    "E_charbonnier_ssim_edge_freq": {"charbonnier": 1.0, "ssim": 0.2, "edge": 0.05, "frequency": 0.05},
}


class ConfigurableDehazingLoss(nn.Module):
    """Configurable multi-term loss supporting experimental presets A-E or custom weights."""

    def __init__(self, weights: Optional[Dict[str, float]] = None, charbonnier_eps: float = 1e-3) -> None:
        super().__init__()
        self.weights = dict(weights) if weights is not None else dict(LOSS_EXPERIMENTS["C_charbonnier_ssim_edge"])
        self.terms = nn.ModuleDict(
            {
                "charbonnier": CharbonnierLoss(eps=charbonnier_eps),
                "l1": L1ReconstructionLoss(),
                "l2": L2ReconstructionLoss(),
                "ssim": SSIMLoss(),
                "ms_ssim": MSSSIMLoss(),
                "edge": EdgePreservationLoss(),
                "gradient": GradientConsistencyLoss(),
                "color": ColorConsistencyLoss(),
                "frequency": FrequencyDomainLoss(),
            }
        )
        unknown = [k for k in self.weights if k not in self.terms]
        if unknown:
            raise ValueError(f"Unknown loss terms {unknown}. Supported: {sorted(self.terms.keys())}")

    @classmethod
    def from_preset(cls, preset_name: str, charbonnier_eps: float = 1e-3) -> "ConfigurableDehazingLoss":
        if preset_name not in LOSS_EXPERIMENTS:
            raise ValueError(
                f"Unknown preset '{preset_name}'. Supported: {list(LOSS_EXPERIMENTS.keys())}"
            )
        return cls(weights=LOSS_EXPERIMENTS[preset_name], charbonnier_eps=charbonnier_eps)

    def forward(
        self,
        pred: torch.Tensor,
        target: torch.Tensor,
        return_components: bool = False,
    ) -> Union[torch.Tensor, Tuple[torch.Tensor, Dict[str, torch.Tensor]]]:
        _validate_image_pair(pred, target)
        total = torch.zeros((), device=pred.device, dtype=pred.dtype)
        comps: Dict[str, torch.Tensor] = {}

        for name, weight in self.weights.items():
            if weight == 0.0:
                continue
            val = self.terms[name](pred, target)
            total = total + float(weight) * val
            comps[name] = val.detach()

        if return_components:
            comps["total"] = total.detach()
            return total, comps
        return total
