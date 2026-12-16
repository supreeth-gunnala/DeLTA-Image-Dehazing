"""Inference engine for single-image, batch, directory, and tiled dehazing."""

from __future__ import annotations

from pathlib import Path
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F
from torchvision.transforms import functional as TF

from src.models import build_model
from src.training.checkpoint import load_checkpoint
from src.training.trainer import resolve_device

SUPPORTED_IMAGE_EXTS = {".jpg", ".jpeg", ".png"}


def _cosine_window_2d(h: int, w: int, device: torch.device) -> torch.Tensor:
    """Create a smooth 2D cosine/Hann weight window for seamless tile blending."""
    wy = torch.hann_window(h + 2, periodic=False, device=device)[1:-1]
    wx = torch.hann_window(w + 2, periodic=False, device=device)[1:-1]
    win = torch.outer(wy, wx)
    return torch.clamp(win, min=1e-3).view(1, 1, h, w)


class DehazingPredictor:
    """Ground-truth-free inference engine for trained MCGA-Net / baseline checkpoints."""

    def __init__(
        self,
        checkpoint_path: str | Path,
        model_name: Optional[str] = None,
        model_config: Optional[Dict[str, Any]] = None,
        device_pref: str = "auto",
    ) -> None:
        self.checkpoint_path = Path(checkpoint_path)
        if not self.checkpoint_path.is_file():
            raise FileNotFoundError(f"Checkpoint file not found: {self.checkpoint_path}")

        self.device = resolve_device(device_pref)
        ckpt = torch.load(self.checkpoint_path, map_location=self.device, weights_only=False)

        resolved_cfg = model_config or ckpt.get("architecture_config") or ckpt.get("config", {}).get("model") or {}
        resolved_name = model_name or ckpt.get("architecture_name") or resolved_cfg.get("name", "mcga_net")

        self.model_name = str(resolved_name)
        self.model = build_model(self.model_name, resolved_cfg).to(self.device)
        load_checkpoint(
            self.checkpoint_path,
            self.model,
            map_location=self.device,
            expected_model_config=resolved_cfg if resolved_cfg else None,
        )
        self.model.eval()

    @torch.no_grad()
    def predict_tensor(
        self,
        hazy: torch.Tensor,
        tile_size: Optional[int] = None,
        tile_overlap: int = 32,
        inference_resize: Optional[Tuple[int, int]] = None,
    ) -> Tuple[torch.Tensor, float]:
        """Run inference on a [B, 3, H, W] tensor in [0, 1], returning `(restored, elapsed_ms)`."""
        if hazy.ndim != 4 or hazy.shape[1] != 3:
            raise ValueError(f"Expected [B, 3, H, W] input tensor, got {tuple(hazy.shape)}.")

        orig_h, orig_w = hazy.shape[-2:]
        x = hazy.to(self.device)

        if inference_resize is not None:
            x = F.interpolate(x, size=inference_resize, mode="bilinear", align_corners=False)

        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        t0 = time.perf_counter()

        if tile_size is not None:
            out = self._predict_tiled(x, tile_size=tile_size, overlap=tile_overlap)
        else:
            out = self.model(x)

        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        if inference_resize is not None and out.shape[-2:] != (orig_h, orig_w):
            out = F.interpolate(out, size=(orig_h, orig_w), mode="bilinear", align_corners=False)

        return torch.clamp(out, 0.0, 1.0), elapsed_ms

    @torch.no_grad()
    def _predict_tiled(self, x: torch.Tensor, tile_size: int, overlap: int) -> torch.Tensor:
        """Overlapping tiled inference with cosine-weighted blending and reflection padding."""
        if tile_size <= 0:
            raise ValueError(f"tile_size must be positive, got {tile_size}.")
        if overlap < 0 or overlap >= tile_size:
            raise ValueError(f"overlap must satisfy 0 <= overlap < tile_size, got {overlap}.")

        b, c, h, w = x.shape
        pad_h = max(0, tile_size - h)
        pad_w = max(0, tile_size - w)
        if pad_h > 0 or pad_w > 0:
            pad_mode = "reflect" if (pad_h < h and pad_w < w) else "replicate"
            x_padded = F.pad(x, (0, pad_w, 0, pad_h), mode=pad_mode)
        else:
            x_padded = x

        _, _, ph, pw = x_padded.shape
        stride = max(1, tile_size - overlap)
        ys = list(range(0, max(1, ph - tile_size + 1), stride))
        if ys[-1] + tile_size < ph:
            ys.append(ph - tile_size)
        xs = list(range(0, max(1, pw - tile_size + 1), stride))
        if xs[-1] + tile_size < pw:
            xs.append(pw - tile_size)

        accum = torch.zeros_like(x_padded)
        weights = torch.zeros((b, 1, ph, pw), device=x.device, dtype=x.dtype)
        win = _cosine_window_2d(tile_size, tile_size, x.device).to(dtype=x.dtype)

        for y0 in ys:
            for x0 in xs:
                tile = x_padded[:, :, y0 : y0 + tile_size, x0 : x0 + tile_size]
                pred_tile = self.model(tile)
                accum[:, :, y0 : y0 + tile_size, x0 : x0 + tile_size] += pred_tile * win
                weights[:, :, y0 : y0 + tile_size, x0 : x0 + tile_size] += win

        blended = accum / torch.clamp(weights, min=1e-6)
        return blended[:, :, :h, :w]

    def predict_image_file(
        self,
        input_path: str | Path,
        output_path: Optional[str | Path] = None,
        tile_size: Optional[int] = None,
        tile_overlap: int = 32,
        inference_resize: Optional[Tuple[int, int]] = None,
    ) -> Dict[str, Any]:
        """Dehaze a single image file, preserving original resolution in the saved output."""
        in_path = Path(input_path)
        if not in_path.is_file():
            raise FileNotFoundError(f"Input image not found: {in_path}")

        with Image.open(in_path) as img:
            rgb = img.convert("RGB")
            orig_size = rgb.size
            tensor = TF.to_tensor(rgb).unsqueeze(0)

        restored, elapsed_ms = self.predict_tensor(
            tensor,
            tile_size=tile_size,
            tile_overlap=tile_overlap,
            inference_resize=inference_resize,
        )

        arr = (restored[0].cpu().permute(1, 2, 0).numpy() * 255.0).round().clip(0, 255).astype(np.uint8)
        out_img = Image.fromarray(arr)

        if output_path is not None:
            out_p = Path(output_path)
            out_p.parent.mkdir(parents=True, exist_ok=True)
            out_img.save(out_p)

        return {
            "input_path": str(in_path),
            "output_path": str(output_path) if output_path is not None else None,
            "orig_size": orig_size,
            "inference_ms": elapsed_ms,
            "model_name": self.model_name,
            "image": out_img,
        }

    def predict_directory(
        self,
        input_dir: str | Path,
        output_dir: str | Path,
        tile_size: Optional[int] = None,
        tile_overlap: int = 32,
    ) -> List[Dict[str, Any]]:
        """Dehaze all supported RGB images in `input_dir` and save to `output_dir`."""
        in_dir = Path(input_dir)
        if not in_dir.is_dir():
            raise NotADirectoryError(f"Input directory not found: {in_dir}")
        out_dir = Path(output_dir)
        out_dir.mkdir(parents=True, exist_ok=True)

        files = sorted(
            p for p in in_dir.iterdir() if p.is_file() and p.suffix.lower() in SUPPORTED_IMAGE_EXTS
        )
        if not files:
            raise FileNotFoundError(f"No supported images found in {in_dir}")

        results = []
        for f in files:
            res = self.predict_image_file(
                input_path=f,
                output_path=out_dir / f.name,
                tile_size=tile_size,
                tile_overlap=tile_overlap,
            )
            results.append({k: v for k, v in res.items() if k != "image"})
        return results
