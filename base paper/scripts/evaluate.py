"""Evaluate a trained AMGN-RUNet checkpoint on paired hazy/clear test images."""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from base_paper.checkpoint import load_checkpoint
from base_paper.dataset import PairedDehazeDataset, discover_pairs_from_dirs, load_pairs_from_manifest
from base_paper.metrics import evaluate_metrics
from base_paper.model import AMGNRUNet
from base_paper.utils import ensure_dir, load_config, resolve_device


def _tensor_to_uint8(tensor: torch.Tensor) -> np.ndarray:
    arr = tensor.detach().cpu().clamp(0.0, 1.0).permute(1, 2, 0).numpy()
    return (arr * 255.0).round().astype(np.uint8)


def _save_contact_sheet(
    hazy: torch.Tensor,
    dehazed: torch.Tensor,
    clear: torch.Tensor,
    attention_map: torch.Tensor,
    output_path: Path,
    title: str,
) -> None:
    fig, axes = plt.subplots(1, 4, figsize=(16, 4))
    axes[0].imshow(_tensor_to_uint8(hazy))
    axes[0].set_title("Hazy Input")
    axes[1].imshow(_tensor_to_uint8(dehazed))
    axes[1].set_title("AMGN-RUNet Output")
    axes[2].imshow(_tensor_to_uint8(clear))
    axes[2].set_title("Clear GT")
    att = attention_map.detach().cpu().squeeze(0).clamp(0.0, 1.0).numpy()
    im = axes[3].imshow(att, cmap="jet", vmin=0.0, vmax=1.0)
    axes[3].set_title("Predicted Attention Map")
    fig.colorbar(im, ax=axes[3], fraction=0.046, pad=0.04)

    for ax in axes:
        ax.axis("off")
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate AMGN-RUNet checkpoint on paired test images.")
    parser.add_argument(
        "--config",
        type=Path,
        default=PROJECT_ROOT / "configs" / "amgn_runet_reside6k.json",
        help="Path to JSON configuration file.",
    )
    parser.add_argument("--checkpoint", type=Path, required=True, help="Path to model checkpoint (.pt).")
    parser.add_argument("--hazy-dir", type=str, default=None, help="Override test hazy directory.")
    parser.add_argument("--clear-dir", type=str, default=None, help="Override test clear directory.")
    parser.add_argument("--manifest", type=str, default=None, help="Optional CSV manifest path.")
    parser.add_argument("--output-dir", type=str, default=None, help="Directory to write metrics and visuals.")
    parser.add_argument("--device", type=str, default=None, help="Device override ('auto', 'cuda', 'cpu').")
    args = parser.parse_args()

    config = load_config(args.config)
    device = resolve_device(args.device or config.get("device", "auto"))
    data_cfg = config["data"]
    eval_cfg = config.get("evaluation", {})

    manifest = args.manifest or data_cfg.get("test_manifest_csv")
    if manifest:
        pairs = load_pairs_from_manifest(manifest)
    else:
        hazy_dir = args.hazy_dir or data_cfg["test_hazy_dir"]
        clear_dir = args.clear_dir or data_cfg["test_clear_dir"]
        pairs = discover_pairs_from_dirs(hazy_dir, clear_dir).pairs

    if not pairs:
        raise ValueError("Zero test image pairs discovered for evaluation.")

    # Use native image dimensions during evaluation; AMGNRUNet pads/crops automatically.
    dataset = PairedDehazeDataset(pairs=pairs, image_size=None)
    loader = DataLoader(dataset, batch_size=1, shuffle=False, num_workers=0)

    model = AMGNRUNet.from_config(config["model"]).to(device)
    load_checkpoint(args.checkpoint, model=model, map_location=device)
    model.eval()

    param_count = sum(p.numel() for p in model.parameters())

    out_root = ensure_dir(args.output_dir or eval_cfg.get("output_dir", "results"))
    metrics_dir = ensure_dir(out_root / "metrics")
    images_dir = ensure_dir(out_root / "images")
    vis_dir = ensure_dir(out_root / "visualizations")

    save_images = bool(eval_cfg.get("save_images", True))
    save_sheets = bool(eval_cfg.get("save_contact_sheets", True))
    max_vis = int(eval_cfg.get("max_visualizations", 20))
    win_size = int(eval_cfg.get("ssim_window_size", 11))
    sigma = float(eval_cfg.get("ssim_sigma", 1.5))

    rows: list[dict[str, object]] = []
    with torch.no_grad():
        for idx, batch in enumerate(tqdm(loader, desc="Evaluating")):
            hazy = batch["hazy"].to(device)
            clear = batch["clear"].to(device)
            pair_id = batch["pair_id"][0]

            if device.type == "cuda":
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            output = model(hazy)
            if device.type == "cuda":
                torch.cuda.synchronize()
            elapsed_ms = (time.perf_counter() - t0) * 1000.0

            dehazed = output.dehazed.clamp(0.0, 1.0)
            m = evaluate_metrics(dehazed, clear, window_size=win_size, sigma=sigma)
            rows.append(
                {
                    "pair_id": pair_id,
                    "psnr": m["psnr"],
                    "ssim": m["ssim"],
                    "mae": m["mae"],
                    "mse": m["mse"],
                    "inference_ms": elapsed_ms,
                }
            )

            if save_images:
                Image.fromarray(_tensor_to_uint8(dehazed[0])).save(images_dir / f"{pair_id}_dehazed.png")
            if save_sheets and idx < max_vis:
                _save_contact_sheet(
                    hazy[0],
                    dehazed[0],
                    clear[0],
                    output.attention_map[0],
                    vis_dir / f"{pair_id}_comparison.png",
                    title=f"{pair_id} | PSNR: {m['psnr']:.2f} dB | SSIM: {m['ssim']:.4f}",
                )

    csv_path = metrics_dir / "per_image_metrics.csv"
    with csv_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["pair_id", "psnr", "ssim", "mae", "mse", "inference_ms"])
        writer.writeheader()
        writer.writerows(rows)

    summary = {
        "num_images": len(rows),
        "metric_color_space": "RGB",
        "data_range": 1.0,
        "ssim_window_size": win_size,
        "ssim_sigma": sigma,
        "mean_psnr": float(np.mean([r["psnr"] for r in rows])),
        "mean_ssim": float(np.mean([r["ssim"] for r in rows])),
        "mean_mae": float(np.mean([r["mae"] for r in rows])),
        "mean_mse": float(np.mean([r["mse"] for r in rows])),
        "mean_inference_ms": float(np.mean([r["inference_ms"] for r in rows])),
        "parameters": param_count,
        "protocol": config.get("protocol", "shared_split"),
        "checkpoint": str(args.checkpoint),
    }
    summary_path = metrics_dir / "summary.json"
    with summary_path.open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
