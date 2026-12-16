"""CLI entry point for evaluating a trained MCGA-Net checkpoint."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Any, Dict, List

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.evaluation import Evaluator


def load_config(config_path: Path) -> Dict[str, Any]:
    if not config_path.is_file():
        raise FileNotFoundError(f"Configuration file not found: {config_path}")
    with config_path.open("r", encoding="utf-8") as f:
        return json.load(f)


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate a trained MCGA-Net checkpoint.")
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/default_config.json"),
        help="Path to JSON configuration file.",
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=Path("outputs/checkpoints/best_model.pth"),
        help="Path to trained model checkpoint (.pth).",
    )
    parser.add_argument(
        "--dataset",
        choices=["reside", "haze1k", "all"],
        default="reside",
        help="Dataset to evaluate: 'reside', 'haze1k', or 'all'.",
    )
    args = parser.parse_args()

    config = load_config(args.config)
    evaluator = Evaluator(checkpoint_path=args.checkpoint, config=config)

    results: List[Dict[str, Any]] = []
    if args.dataset in {"reside", "all"}:
        results.extend(evaluator.evaluate_reside6k())
    if args.dataset in {"haze1k", "all"}:
        results.extend(evaluator.evaluate_haze1k())

    report_path = evaluator.write_report(results)

    print("\n=== Evaluation Summary ===")
    for r in results:
        print(
            f"{r['dataset_name']:30s} | pairs={r['num_pairs']:4d} | "
            f"PSNR={r['avg_psnr']:.4f} dB | SSIM={r['avg_ssim']:.4f} | "
            f"MSE={r['avg_mse']:.6f} | MAE={r['avg_mae']:.6f} | "
            f"{r['avg_inference_ms']:.2f} ms/img"
        )
    print(f"\nReport saved to: {report_path}")


if __name__ == "__main__":
    main()
