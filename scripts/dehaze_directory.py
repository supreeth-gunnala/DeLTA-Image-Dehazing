"""Directory batch dehazing CLI."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.inference import DehazingPredictor


def main() -> None:
    parser = argparse.ArgumentParser(description="Dehaze all images in a directory.")
    parser.add_argument("--input-dir", type=Path, required=True, help="Directory with hazy images.")
    parser.add_argument("--checkpoint", type=Path, required=True, help="Path to trained checkpoint (.pth).")
    parser.add_argument("--output-dir", type=Path, required=True, help="Directory to save restored images.")
    parser.add_argument("--model", type=str, default=None, help="Optional model name override.")
    parser.add_argument("--tile-size", type=int, default=None, help="Optional tile size for tiled inference.")
    parser.add_argument("--tile-overlap", type=int, default=32, help="Tile overlap in pixels.")
    parser.add_argument("--device", type=str, default="auto", help="Device ('auto', 'cpu', 'cuda').")
    args = parser.parse_args()

    predictor = DehazingPredictor(
        checkpoint_path=args.checkpoint,
        model_name=args.model,
        device_pref=args.device,
    )
    results = predictor.predict_directory(
        input_dir=args.input_dir,
        output_dir=args.output_dir,
        tile_size=args.tile_size,
        tile_overlap=args.tile_overlap,
    )
    avg_ms = sum(r["inference_ms"] for r in results) / len(results)
    print(f"Dehazed {len(results)} images into '{args.output_dir}' (avg {avg_ms:.2f} ms/image).")


if __name__ == "__main__":
    main()
