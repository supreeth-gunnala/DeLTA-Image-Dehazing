"""Benchmark MCGA-Net complexity (parameters, size, MACs/FLOPs, latency, memory)."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.metrics import profile_model
from src.models import MCGA_Net
from src.training import resolve_device


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark MCGA-Net complexity.")
    parser.add_argument("--height", type=int, default=256, help="Input height.")
    parser.add_argument("--width", type=int, default=256, help="Input width.")
    parser.add_argument("--device", type=str, default="auto", help="Device ('auto', 'cpu', 'cuda').")
    parser.add_argument("--warmup", type=int, default=3, help="Warmup forward runs.")
    parser.add_argument("--runs", type=int, default=10, help="Timed forward runs.")
    args = parser.parse_args()

    device = resolve_device(args.device)
    model = MCGA_Net().to(device)
    stats = profile_model(
        model,
        input_shape=(1, 3, args.height, args.width),
        device=device,
        warmup_runs=args.warmup,
        timed_runs=args.runs,
    )

    print("========================================")
    print("MCGA-Net Complexity Benchmark")
    print("========================================")
    print(f"Device               : {device}")
    print(f"Input shape          : {tuple(stats['input_shape'])}")
    print(f"Total parameters     : {stats['total_params']:,}")
    print(f"Trainable parameters : {stats['trainable_params']:,}")
    print(f"Model size           : {stats['model_size_mb']:.3f} MiB")
    print(f"MACs                 : {stats['gmacs']:.4f} GMACs ({stats['macs']:,})")
    print(f"FLOPs                : {stats['gflops']:.4f} GFLOPs ({stats['flops']:,})")
    print(f"Ops convention       : {stats['ops_convention']}")
    print(f"Avg inference latency: {stats['avg_latency_ms']:.2f} ms")
    peak_mem = (
        f"{stats['peak_memory_mb']:.2f} MiB"
        if stats["peak_memory_mb"] is not None
        else "Unavailable (CPU execution)"
    )
    print(f"Peak memory          : {peak_mem}")


if __name__ == "__main__":
    main()
