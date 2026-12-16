"""CLI script to evaluate model robustness under controlled input corruptions."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys
import tempfile

import torch
from torch.utils.data import DataLoader, TensorDataset

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.datasets import PairedDehazingDataset, collect_reside6k_pairs
from src.experiments import load_experiment_config
from src.models import build_model
from src.robustness import evaluate_robustness
from src.training import load_checkpoint, resolve_device


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate robustness under input corruptions.")
    parser.add_argument("--config", type=Path, default=Path("configs/experiments/mcga_net.json"))
    parser.add_argument("--checkpoint", type=Path, default=None, help="Trained checkpoint (.pth).")
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/robustness"))
    parser.add_argument("--smoke-test", action="store_true", help="Run on tiny synthetic CPU tensors.")
    args = parser.parse_args()

    cfg = load_experiment_config(args.config)
    device = resolve_device("cpu" if args.smoke_test else cfg.get("device", "auto"))
    model = build_model(cfg["model"]["name"], cfg["model"]).to(device)

    is_trained = False
    if args.checkpoint is not None:
        load_checkpoint(args.checkpoint, model, map_location=device, expected_model_config=cfg["model"])
        is_trained = True

    if args.smoke_test:
        torch.manual_seed(42)
        hazy = torch.rand(2, 3, 64, 64)
        clear = torch.rand(2, 3, 64, 64)
        loader = DataLoader(TensorDataset(hazy, clear), batch_size=2, shuffle=False)
        with tempfile.TemporaryDirectory() as tmpdir:
            rows = evaluate_robustness(
                model, loader, device, output_dir=tmpdir, is_trained_checkpoint=is_trained
            )
            print(f"[SMOKE-PASS] Evaluated {len(rows)} corruption conditions in temp dir.")
        return

    if not is_trained:
        parser.error("Provide --checkpoint <path> for dataset robustness evaluation, or --smoke-test.")

    col = collect_reside6k_pairs(cfg["data"]["reside_root"], split="test")
    ds = PairedDehazingDataset(col.pairs, paired_transform=None)
    loader = DataLoader(ds, batch_size=1, shuffle=False, num_workers=0)
    rows = evaluate_robustness(
        model, loader, device, output_dir=args.output_dir, is_trained_checkpoint=True
    )
    print(f"Robustness evaluation saved to {args.output_dir} ({len(rows)} conditions).")


if __name__ == "__main__":
    main()
