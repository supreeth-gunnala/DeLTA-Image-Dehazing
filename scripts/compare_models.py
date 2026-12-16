"""CLI to benchmark all models and generate architecture/ablation comparison reports."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.experiments import (
    benchmark_experiments,
    generate_comparison_and_ablation_reports,
    list_experiment_configs,
)


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark models and generate comparison reports.")
    parser.add_argument("--benchmark-only", action="store_true", help="Run complexity & latency benchmarking only.")
    parser.add_argument("--generate-report", action="store_true", help="Benchmark and generate CSV/Markdown reports.")
    parser.add_argument("--device", type=str, default="auto", help="Device for benchmarking ('auto', 'cpu', 'cuda').")
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/experiments"), help="Output directory.")
    args = parser.parse_args()

    if not args.benchmark_only and not args.generate_report:
        parser.error("Specify --benchmark-only or --generate-report.")

    configs = list_experiment_configs()
    rows = benchmark_experiments(
        config_paths=configs,
        output_dir=args.output_dir,
        device_pref=args.device,
    )

    print("\n=== Complexity Benchmark ===")
    for r in rows:
        print(
            f"{r['experiment_name']:28s} | params={r['total_params']:>7,} | "
            f"GMACs={r['gmacs']:.4f} | GFLOPs={r['gflops']:.4f} | "
            f"size={r['model_size_mb']:.3f} MiB | latency={r['avg_latency_ms']:.2f} ms ({r['device']})"
        )

    if args.generate_report:
        paths = generate_comparison_and_ablation_reports(
            config_paths=configs,
            output_dir=args.output_dir,
            complexity_rows=rows,
        )
        print("\nGenerated comparison files:")
        for k, p in paths.items():
            print(f"  {k}: {p}")


if __name__ == "__main__":
    main()
