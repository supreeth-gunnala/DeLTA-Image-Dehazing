"""CLI script to generate qualitative error maps, heatmaps, and multi-model grids."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys
from typing import List

import torch

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.datasets import PairedDehazingDataset, collect_haze1k_pairs, collect_reside6k_pairs
from src.evaluation.qualitative import save_detailed_sample_analysis
from src.experiments import load_experiment_config
from src.models import build_model
from src.training import load_checkpoint, resolve_device


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate qualitative dehazing visualizations.")
    parser.add_argument("--config", type=Path, default=Path("configs/experiments/mcga_net.json"))
    parser.add_argument("--checkpoint", type=Path, required=True, help="Trained checkpoint (.pth).")
    parser.add_argument("--dataset", choices=["reside", "haze1k_thin", "haze1k_moderate", "haze1k_thick"], default="reside")
    parser.add_argument("--num-images", type=int, default=5)
    parser.add_argument("--filenames", nargs="*", default=None, help="Optional specific filenames to render.")
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/predictions/qualitative"))
    args = parser.parse_args()

    cfg = load_experiment_config(args.config)
    device = resolve_device(cfg.get("device", "auto"))
    model = build_model(cfg["model"]["name"], cfg["model"]).to(device)
    load_checkpoint(args.checkpoint, model, map_location=device, expected_model_config=cfg["model"])
    model.eval()

    if args.dataset == "reside":
        col = collect_reside6k_pairs(cfg["data"]["reside_root"], split="test")
    else:
        subset_map = {
            "haze1k_thin": "Haze1k_thin",
            "haze1k_moderate": "Haze1k_moderate",
            "haze1k_thick": "Haze1k_thick",
        }
        col = collect_haze1k_pairs(cfg["data"]["haze1k_root"], subset=subset_map[args.dataset], split="test")

    pairs = col.pairs
    if args.filenames:
        wanted = set(args.filenames)
        pairs = [p for p in pairs if p.pair_id in wanted or p.hazy_path.name in wanted]
    else:
        pairs = pairs[: args.num_images]

    if not pairs:
        raise ValueError("No matching test pairs found for qualitative visualization.")

    ds = PairedDehazingDataset(pairs, paired_transform=None)
    saved: List[Path] = []
    with torch.no_grad():
        for i in range(len(ds)):
            hazy, clear, meta = ds[i]
            restored = model(hazy.unsqueeze(0).to(device))[0].cpu()
            out_path = args.output_dir / f"{i:03d}_{Path(meta['pair_id']).stem}_analysis.png"
            saved.append(save_detailed_sample_analysis(hazy, restored, clear, out_path, pair_id=meta["pair_id"]))

    print(f"Generated {len(saved)} qualitative figures in {args.output_dir}")


if __name__ == "__main__":
    main()
