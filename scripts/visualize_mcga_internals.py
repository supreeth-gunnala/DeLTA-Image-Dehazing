"""CLI script to visualize MCGA-Net internal cues, gates, and activation summaries."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys
import tempfile

from PIL import Image
import torch
from torchvision.transforms import functional as TF

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.experiments import load_experiment_config
from src.interpretability import extract_mcga_internals, save_mcga_internals_figure
from src.models import MCGA_Net, build_model
from src.training import load_checkpoint


def main() -> None:
    parser = argparse.ArgumentParser(description="Visualize MCGA-Net internal maps.")
    parser.add_argument("--config", type=Path, default=Path("configs/experiments/mcga_net.json"))
    parser.add_argument("--checkpoint", type=Path, default=None, help="Optional checkpoint (.pth).")
    parser.add_argument("--input", type=Path, default=None, help="Optional hazy RGB image.")
    parser.add_argument("--output", type=Path, default=Path("outputs/predictions/mcga_internals.png"))
    parser.add_argument("--smoke-test", action="store_true", help="Run on a synthetic [1,3,64,64] tensor in temp dir.")
    args = parser.parse_args()

    cfg = load_experiment_config(args.config)
    model = build_model(cfg["model"]["name"], cfg["model"])
    if not isinstance(model, MCGA_Net):
        raise ValueError("visualize_mcga_internals.py only supports MCGA_Net models.")

    if args.checkpoint is not None:
        load_checkpoint(args.checkpoint, model, map_location="cpu", expected_model_config=cfg["model"])

    if args.smoke_test:
        x = torch.rand(1, 3, 64, 64)
        internals = extract_mcga_internals(model, x)
        with tempfile.TemporaryDirectory() as tmpdir:
            out_p = save_mcga_internals_figure(x, internals, Path(tmpdir) / "internals.png")
            assert out_p.is_file()
            print(
                f"[SMOKE-PASS] Extracted {len(internals['maps'])} internal maps; "
                f"unavailable={internals['unavailable']}"
            )
        return

    if args.input is None or not args.input.is_file():
        parser.error("Provide a valid --input image path or --smoke-test.")

    with Image.open(args.input) as img:
        x = TF.to_tensor(img.convert("RGB")).unsqueeze(0)

    internals = extract_mcga_internals(model, x)
    out_p = save_mcga_internals_figure(x, internals, args.output)
    print(f"Saved MCGA-Net internals figure to {out_p}")
    if internals["unavailable"]:
        print("Unavailable components:", internals["unavailable"])


if __name__ == "__main__":
    main()
