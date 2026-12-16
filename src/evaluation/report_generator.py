"""Automatic text report generation for MCGA-Net evaluations."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Sequence


def generate_evaluation_report(
    dataset_results: Sequence[Dict[str, Any]],
    output_path: str | Path = Path("outputs/reports/evaluation_summary.txt"),
) -> Path:
    """Write a structured evaluation summary report to `output_path`."""
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    lines = [
        "============================================================",
        "DeLTA Image Dehazing - MCGA-Net Evaluation Summary",
        "============================================================",
        "",
    ]

    for res in dataset_results:
        macs_str = (
            f"{res['gmacs']:.4f} GMACs ({res['macs']:,} MACs)"
            if res.get("macs") is not None
            else "Unavailable"
        )
        flops_str = (
            f"{res['gflops']:.4f} GFLOPs ({res['flops']:,} FLOPs)"
            if res.get("flops") is not None
            else "Unavailable"
        )
        peak_mem_str = (
            f"{res['peak_memory_mb']:.2f} MiB"
            if res.get("peak_memory_mb") is not None
            else "Unavailable (CPU execution)"
        )

        lines.extend(
            [
                f"Dataset              : {res['dataset_name']}",
                f"Model                : {res.get('model_name', 'MCGA-Net')}",
                f"Checkpoint           : {res['checkpoint_path']}",
                f"Hardware / Device    : {res['device']}",
                f"Evaluated Pairs      : {res['num_pairs']}",
                f"Average PSNR         : {res['avg_psnr']:.4f} dB",
                f"Average SSIM         : {res['avg_ssim']:.4f}",
                f"Average MSE          : {res['avg_mse']:.6f}",
                f"Average MAE          : {res['avg_mae']:.6f}",
                f"Total Parameters     : {res['total_params']:,}",
                f"Trainable Parameters : {res['trainable_params']:,}",
                f"MACs (256x256 ref)   : {macs_str}",
                f"FLOPs (256x256 ref)  : {flops_str}",
                f"Ops Convention       : {res.get('ops_convention', 'N/A')}",
                f"Avg Inference Time   : {res['avg_inference_ms']:.2f} ms / image",
                f"Peak Memory          : {peak_mem_str}",
                f"Per-Image CSV        : {res['per_image_csv']}",
                f"Predictions Dir      : {res['predictions_dir']}",
                "------------------------------------------------------------",
                "",
            ]
        )

    path.write_text("\n".join(lines), encoding="utf-8")
    return path
