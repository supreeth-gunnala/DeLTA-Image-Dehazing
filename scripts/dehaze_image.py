"""Single-image dehazing CLI."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.inference import DehazingPredictor


def main() -> None:
    parser = argparse.ArgumentParser(description="Dehaze a single hazy RGB image.")
    parser.add_argument("--input", type=Path, required=True, help="Path to hazy input image.")
    parser.add_argument("--checkpoint", type=Path, required=True, help="Path to trained checkpoint (.pth).")
    parser.add_argument("--output", type=Path, required=True, help="Path to save restored image.")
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
    res = predictor.predict_image_file(
        input_path=args.input,
        output_path=args.output,
        tile_size=args.tile_size,
        tile_overlap=args.tile_overlap,
    )
    print(
        f"Restored '{res['input_path']}' -> '{res['output_path']}' "
        f"({res['orig_size'][0]}x{res['orig_size'][1]}, {res['inference_ms']:.2f} ms, model={res['model_name']})"
    )


if __name__ == "__main__":
    main()
