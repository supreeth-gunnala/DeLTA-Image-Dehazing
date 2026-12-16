"""Synchronized paired augmentations for hazy/clear training image pairs."""

from __future__ import annotations

import json
from pathlib import Path
import random
from typing import Any, Dict, Optional, Tuple

import numpy as np
from PIL import Image, ImageEnhance, ImageFilter
import torch
from torchvision.transforms import functional as TF


class PairedAugmentationPipeline:
    """Configurable, deterministic paired-image augmentation pipeline.

    Geometric and mild photometric transforms are applied identically to both
    hazy and clear images. Optional sensor degradations (Gaussian noise, blur)
    are applied only to the hazy input so the ground truth remains clean.
    """

    def __init__(
        self,
        crop_size: Optional[int | Tuple[int, int]] = 256,
        horizontal_flip_prob: float = 0.5,
        vertical_flip_prob: float = 0.0,
        rot90_prob: float = 0.0,
        resized_crop_prob: float = 0.0,
        resized_crop_scale: Tuple[float, float] = (0.8, 1.0),
        brightness_prob: float = 0.0,
        brightness_range: Tuple[float, float] = (0.95, 1.05),
        contrast_prob: float = 0.0,
        contrast_range: Tuple[float, float] = (0.95, 1.05),
        saturation_prob: float = 0.0,
        saturation_range: Tuple[float, float] = (0.95, 1.05),
        color_jitter_prob: float = 0.0,
        color_jitter_range: Tuple[float, float] = (0.97, 1.03),
        gaussian_noise_prob: float = 0.0,
        gaussian_noise_std: float = 0.01,
        gaussian_blur_prob: float = 0.0,
        gaussian_blur_radius: Tuple[float, float] = (0.3, 0.8),
        seed: Optional[int] = None,
    ) -> None:
        if isinstance(crop_size, int):
            self.crop_size: Optional[Tuple[int, int]] = (crop_size, crop_size)
        elif crop_size is not None:
            self.crop_size = (int(crop_size[0]), int(crop_size[1]))
        else:
            self.crop_size = None

        self.horizontal_flip_prob = float(horizontal_flip_prob)
        self.vertical_flip_prob = float(vertical_flip_prob)
        self.rot90_prob = float(rot90_prob)
        self.resized_crop_prob = float(resized_crop_prob)
        self.resized_crop_scale = (float(resized_crop_scale[0]), float(resized_crop_scale[1]))

        self.brightness_prob = float(brightness_prob)
        self.brightness_range = (float(brightness_range[0]), float(brightness_range[1]))
        self.contrast_prob = float(contrast_prob)
        self.contrast_range = (float(contrast_range[0]), float(contrast_range[1]))
        self.saturation_prob = float(saturation_prob)
        self.saturation_range = (float(saturation_range[0]), float(saturation_range[1]))
        self.color_jitter_prob = float(color_jitter_prob)
        self.color_jitter_range = (float(color_jitter_range[0]), float(color_jitter_range[1]))

        self.gaussian_noise_prob = float(gaussian_noise_prob)
        self.gaussian_noise_std = float(gaussian_noise_std)
        self.gaussian_blur_prob = float(gaussian_blur_prob)
        self.gaussian_blur_radius = (float(gaussian_blur_radius[0]), float(gaussian_blur_radius[1]))

        self.rng = random.Random(seed) if seed is not None else random.Random()
        self._np_rng = np.random.default_rng(seed)

    def __call__(
        self,
        hazy_img: Image.Image,
        clear_img: Image.Image,
    ) -> Tuple[Image.Image, Image.Image]:
        if hazy_img.size != clear_img.size:
            raise ValueError(
                f"Hazy image size {hazy_img.size} != clear image size {clear_img.size}."
            )

        # 1. Random resized crop or standard random crop
        if self.crop_size is not None:
            crop_h, crop_w = self.crop_size
            img_w, img_h = hazy_img.size

            if self.resized_crop_prob > 0.0 and self.rng.random() < self.resized_crop_prob:
                scale = self.rng.uniform(*self.resized_crop_scale)
                sub_h = max(1, int(round(img_h * scale)))
                sub_w = max(1, int(round(img_w * scale)))
                top = self.rng.randint(0, max(0, img_h - sub_h))
                left = self.rng.randint(0, max(0, img_w - sub_w))
                hazy_img = TF.resized_crop(hazy_img, top, left, sub_h, sub_w, [crop_h, crop_w])
                clear_img = TF.resized_crop(clear_img, top, left, sub_h, sub_w, [crop_h, crop_w])
            else:
                if img_w < crop_w or img_h < crop_h:
                    pad_w = max(0, crop_w - img_w)
                    pad_h = max(0, crop_h - img_h)
                    hazy_img = TF.pad(hazy_img, (0, 0, pad_w, pad_h), padding_mode="reflect")
                    clear_img = TF.pad(clear_img, (0, 0, pad_w, pad_h), padding_mode="reflect")
                    img_w, img_h = hazy_img.size
                top = self.rng.randint(0, img_h - crop_h)
                left = self.rng.randint(0, img_w - crop_w)
                hazy_img = TF.crop(hazy_img, top, left, crop_h, crop_w)
                clear_img = TF.crop(clear_img, top, left, crop_h, crop_w)

        # 2. Horizontal flip
        if self.horizontal_flip_prob > 0.0 and self.rng.random() < self.horizontal_flip_prob:
            hazy_img = TF.hflip(hazy_img)
            clear_img = TF.hflip(clear_img)

        # 3. Vertical flip
        if self.vertical_flip_prob > 0.0 and self.rng.random() < self.vertical_flip_prob:
            hazy_img = TF.vflip(hazy_img)
            clear_img = TF.vflip(clear_img)

        # 4. Random 90-degree rotation (square-preserving when crop is square)
        if self.rot90_prob > 0.0 and self.rng.random() < self.rot90_prob:
            angle = self.rng.choice([90, 180, 270])
            hazy_img = TF.rotate(hazy_img, angle, expand=(hazy_img.size[0] != hazy_img.size[1]))
            clear_img = TF.rotate(clear_img, angle, expand=(clear_img.size[0] != clear_img.size[1]))

        # 5-7. Mild photometric variations (identical factor to preserve physical consistency)
        if self.brightness_prob > 0.0 and self.rng.random() < self.brightness_prob:
            factor = self.rng.uniform(*self.brightness_range)
            hazy_img = ImageEnhance.Brightness(hazy_img).enhance(factor)
            clear_img = ImageEnhance.Brightness(clear_img).enhance(factor)

        if self.contrast_prob > 0.0 and self.rng.random() < self.contrast_prob:
            factor = self.rng.uniform(*self.contrast_range)
            hazy_img = ImageEnhance.Contrast(hazy_img).enhance(factor)
            clear_img = ImageEnhance.Contrast(clear_img).enhance(factor)

        if self.saturation_prob > 0.0 and self.rng.random() < self.saturation_prob:
            factor = self.rng.uniform(*self.saturation_range)
            hazy_img = ImageEnhance.Color(hazy_img).enhance(factor)
            clear_img = ImageEnhance.Color(clear_img).enhance(factor)

        # 8. Mild RGB channel-preserving color jitter (identical per-channel scale)
        if self.color_jitter_prob > 0.0 and self.rng.random() < self.color_jitter_prob:
            gains = np.array(
                [self.rng.uniform(*self.color_jitter_range) for _ in range(3)],
                dtype=np.float32,
            ).reshape(1, 1, 3)
            hazy_arr = np.clip(np.asarray(hazy_img, dtype=np.float32) * gains, 0, 255).astype(np.uint8)
            clear_arr = np.clip(np.asarray(clear_img, dtype=np.float32) * gains, 0, 255).astype(np.uint8)
            hazy_img = Image.fromarray(hazy_arr)
            clear_img = Image.fromarray(clear_arr)

        # 9. Optional Gaussian blur (hazy input only)
        if self.gaussian_blur_prob > 0.0 and self.rng.random() < self.gaussian_blur_prob:
            radius = self.rng.uniform(*self.gaussian_blur_radius)
            hazy_img = hazy_img.filter(ImageFilter.GaussianBlur(radius=radius))

        # 10. Optional Gaussian noise (hazy input only)
        if self.gaussian_noise_prob > 0.0 and self.rng.random() < self.gaussian_noise_prob:
            arr = np.asarray(hazy_img, dtype=np.float32) / 255.0
            noise = self._np_rng.normal(0.0, self.gaussian_noise_std, size=arr.shape).astype(np.float32)
            noisy = np.clip(arr + noise, 0.0, 1.0)
            hazy_img = Image.fromarray((noisy * 255.0).round().astype(np.uint8))

        return hazy_img, clear_img


def build_augmentation_from_config(config_path: str | Path) -> PairedAugmentationPipeline:
    """Construct `PairedAugmentationPipeline` from a JSON config file."""
    path = Path(config_path)
    if not path.is_file():
        raise FileNotFoundError(f"Augmentation config not found: {path}")
    with path.open("r", encoding="utf-8") as f:
        cfg: Dict[str, Any] = json.load(f)

    return PairedAugmentationPipeline(
        crop_size=cfg.get("crop_size", 256),
        horizontal_flip_prob=cfg.get("horizontal_flip_prob", 0.5),
        vertical_flip_prob=cfg.get("vertical_flip_prob", 0.0),
        rot90_prob=cfg.get("rot90_prob", 0.0),
        resized_crop_prob=cfg.get("resized_crop_prob", 0.0),
        resized_crop_scale=tuple(cfg.get("resized_crop_scale", (0.8, 1.0))),
        brightness_prob=cfg.get("brightness_prob", 0.0),
        brightness_range=tuple(cfg.get("brightness_range", (0.95, 1.05))),
        contrast_prob=cfg.get("contrast_prob", 0.0),
        contrast_range=tuple(cfg.get("contrast_range", (0.95, 1.05))),
        saturation_prob=cfg.get("saturation_prob", 0.0),
        saturation_range=tuple(cfg.get("saturation_range", (0.95, 1.05))),
        color_jitter_prob=cfg.get("color_jitter_prob", 0.0),
        color_jitter_range=tuple(cfg.get("color_jitter_range", (0.97, 1.03))),
        gaussian_noise_prob=cfg.get("gaussian_noise_prob", 0.0),
        gaussian_noise_std=cfg.get("gaussian_noise_std", 0.01),
        gaussian_blur_prob=cfg.get("gaussian_blur_prob", 0.0),
        gaussian_blur_radius=tuple(cfg.get("gaussian_blur_radius", (0.3, 0.8))),
        seed=cfg.get("seed", 42),
    )
