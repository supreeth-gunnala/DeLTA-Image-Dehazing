"""Run inference on a single hazy image or a directory of hazy images without requiring clear ground truth."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from base_paper.checkpoint import load_checkpoint
from base_paper.dataset import IMAGE_EXTENSIONS
from base_paper.model import AMGNRUNet
from base_paper.utils import ensure_dir, load_config, resolve_device


def _load_image_tensor(path: Path) -> torch.Tensor:
    img = Image.open(path).convert("RGB")
    arr = np.asarray(img, dtype=np.float32) / 255.0
    return torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0).contiguous()


def _save_dehazed_and_map(
    dehazed: torch.Tensor,
    attention_map: torch.Tensor,
    out_dir: Path,
    stem: str,
    save_attention: bool,
) -> None:
    arr = dehazed[0].detach().cpu().clamp(0.0, 1.0).permute(1, 2, 0).numpy()
    uint8 = (arr * 255.0).round().astype(np.uint8)
    Image.fromarray(uint8).save(out_dir / f"{stem}_dehazed.png")

    if save_attention:
        att = attention_map[0, 0].detach().cpu().clamp(0.0, 1.0).numpy()
        plt.imsave(out_dir / f"{stem}_attention.png", att, cmap="jet", vmin=0.0, vmax=1.0)


def main() -> None:
    parser = argparse.ArgumentParser(description="Dehaze single image or folder using AMGN-RUNet.")
    parser.add_argument(
        "--config",
        type=Path,
        default=PROJECT_ROOT / "configs" / "amgn_runet_reside6k.json",
        help="Path to JSON configuration file.",
    )
    parser.add_argument("--checkpoint", type=Path, required=True, help="Path to trained checkpoint (.pt).")
    parser.add_argument("--input", type=Path, required=True, help="Input hazy image file or directory.")
    parser.add_argument("--output-dir", type=Path, default=PROJECT_ROOT / "results" / "images", help="Output directory.")
    parser.add_argument("--save-attention", action="store_true", help="Also save predicted attention map heatmaps.")
    parser.add_argument("--device", type=str, default=None, help="Device override ('auto', 'cuda', 'cpu').")
    args = parser.parse_args()

    config = load_config(args.config)
    device = resolve_device(args.device or config.get("device", "auto"))

    model = AMGNRUNet.from_config(config["model"]).to(device)
    load_checkpoint(args.checkpoint, model=model, map_location=device)
    model.eval()

    if not args.input.exists():
        raise FileNotFoundError(f"Input path does not exist: {args.input}")

    if args.input.is_file():
        image_paths = [args.input]
    else:
        image_paths = sorted(
            p for p in args.input.iterdir()
            if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
        )
        if not image_paths:
            raise ValueError(f"No supported images found in {args.input}")

    out_dir = ensure_dir(args.output_dir)
    with torch.no_grad():
        for img_path in image_paths:
            tensor = _load_image_tensor(img_path).to(device)
            output = model(tensor)
            _save_dehazed_and_map(
                output.dehazed,
                output.attention_map,
                out_dir,
                img_path.stem,
                save_attention=args.save_attention,
            )

    print(f"Processed {len(image_paths)} image(s) -> {out_dir}")


if __name__ == "__main__":
    main()
