"""Controlled input corruptions for dehazing robustness evaluation."""

from __future__ import annotations

import io
from typing import Callable, Dict

import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F


def add_gaussian_noise(x: torch.Tensor, std: float = 0.03, seed: int = 42) -> torch.Tensor:
    gen = torch.Generator(device=x.device).manual_seed(seed)
    noise = torch.randn(x.shape, generator=gen, device=x.device, dtype=x.dtype) * std
    return torch.clamp(x + noise, 0.0, 1.0)


def apply_gaussian_blur(x: torch.Tensor, kernel_size: int = 5, sigma: float = 1.0) -> torch.Tensor:
    coords = torch.arange(kernel_size, device=x.device, dtype=x.dtype) - (kernel_size - 1) / 2.0
    g = torch.exp(-(coords ** 2) / (2.0 * sigma * sigma))
    g = g / g.sum()
    k2d = torch.outer(g, g).view(1, 1, kernel_size, kernel_size).repeat(3, 1, 1, 1)
    return torch.clamp(F.conv2d(x, k2d, padding=kernel_size // 2, groups=3), 0.0, 1.0)


def adjust_brightness(x: torch.Tensor, factor: float = 0.8) -> torch.Tensor:
    return torch.clamp(x * factor, 0.0, 1.0)


def adjust_contrast(x: torch.Tensor, factor: float = 0.75) -> torch.Tensor:
    mean = x.mean(dim=(2, 3), keepdim=True)
    return torch.clamp((x - mean) * factor + mean, 0.0, 1.0)


def shift_color_temperature(x: torch.Tensor, r_gain: float = 1.1, b_gain: float = 0.9) -> torch.Tensor:
    gains = torch.tensor([r_gain, 1.0, b_gain], device=x.device, dtype=x.dtype).view(1, 3, 1, 1)
    return torch.clamp(x * gains, 0.0, 1.0)


def downsample_upsample(x: torch.Tensor, scale: float = 0.5) -> torch.Tensor:
    h, w = x.shape[-2:]
    low_h, low_w = max(8, int(round(h * scale))), max(8, int(round(w * scale)))
    low = F.interpolate(x, size=(low_h, low_w), mode="bilinear", align_corners=False)
    return torch.clamp(F.interpolate(low, size=(h, w), mode="bilinear", align_corners=False), 0.0, 1.0)


def jpeg_compress(x: torch.Tensor, quality: int = 50) -> torch.Tensor:
    out_list = []
    for i in range(x.shape[0]):
        arr = (x[i].detach().cpu().clamp(0.0, 1.0).permute(1, 2, 0).numpy() * 255.0).round().astype(np.uint8)
        buf = io.BytesIO()
        Image.fromarray(arr).save(buf, format="JPEG", quality=quality)
        buf.seek(0)
        rec = np.asarray(Image.open(buf).convert("RGB"), dtype=np.float32) / 255.0
        out_list.append(torch.from_numpy(rec).permute(2, 0, 1))
    return torch.stack(out_list, dim=0).to(device=x.device, dtype=x.dtype)


CORRUPTION_SUITE: Dict[str, Callable[[torch.Tensor], torch.Tensor]] = {
    "clean": lambda x: x,
    "gaussian_noise": lambda x: add_gaussian_noise(x, std=0.03),
    "gaussian_blur": lambda x: apply_gaussian_blur(x, kernel_size=5, sigma=1.0),
    "reduced_brightness": lambda x: adjust_brightness(x, factor=0.75),
    "increased_brightness": lambda x: adjust_brightness(x, factor=1.25),
    "reduced_contrast": lambda x: adjust_contrast(x, factor=0.70),
    "increased_contrast": lambda x: adjust_contrast(x, factor=1.30),
    "color_temperature": lambda x: shift_color_temperature(x, r_gain=1.12, b_gain=0.88),
    "resolution_down_up": lambda x: downsample_upsample(x, scale=0.5),
    "jpeg_compression": lambda x: jpeg_compress(x, quality=50),
}
