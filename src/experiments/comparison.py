"""Complexity benchmarking, comparison CSVs, graphs, and Markdown report generation."""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Any, Dict, List, Sequence

import torch

from src.experiments.experiment_config import load_experiment_config
from src.metrics.model_complexity import profile_model
from src.models import build_model
from src.training import resolve_device


def benchmark_experiments(
    config_paths: Sequence[Path],
    output_dir: str | Path = Path("outputs/experiments"),
    device_pref: str = "auto",
    warmup_runs: int = 3,
    timed_runs: int = 10,
) -> List[Dict[str, Any]]:
    """Profile complexity & latency for all experiments under identical conditions."""
    out_dir = Path(output_dir)
    graphs_dir = out_dir / "graphs"
    out_dir.mkdir(parents=True, exist_ok=True)
    graphs_dir.mkdir(parents=True, exist_ok=True)

    device = resolve_device(device_pref)
    rows: List[Dict[str, Any]] = []

    for cfg_path in config_paths:
        cfg = load_experiment_config(cfg_path)
        model = build_model(cfg["model"]["name"], cfg["model"]).to(device)
        prof = profile_model(
            model,
            input_shape=(1, 3, 256, 256),
            device=device,
            warmup_runs=warmup_runs,
            timed_runs=timed_runs,
        )
        rows.append(
            {
                "experiment_name": cfg["experiment_name"],
                "model_name": cfg["model"]["name"],
                "device": str(device),
                "total_params": prof["total_params"],
                "trainable_params": prof["trainable_params"],
                "model_size_mb": round(float(prof["model_size_mb"]), 4),
                "macs": prof["macs"],
                "gmacs": round(float(prof["gmacs"]), 4),
                "flops": prof["flops"],
                "gflops": round(float(prof["gflops"]), 4),
                "avg_latency_ms": round(float(prof["avg_latency_ms"]), 3),
                "peak_memory_mb": (
                    round(float(prof["peak_memory_mb"]), 3)
                    if prof["peak_memory_mb"] is not None
                    else "N/A (CPU)"
                ),
                "warmup_runs": warmup_runs,
                "timed_runs": timed_runs,
                "ops_convention": prof["ops_convention"],
            }
        )

    csv_path = out_dir / "model_complexity_comparison.csv"
    if rows:
        with csv_path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)

    _plot_complexity_graphs(rows, graphs_dir, device_label=str(device))
    return rows


def _plot_complexity_graphs(
    rows: List[Dict[str, Any]],
    graphs_dir: Path,
    device_label: str,
) -> None:
    if not rows:
        return
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("[Comparison] Matplotlib not installed; skipping complexity graphs.")
        return

    names = [r["experiment_name"] for r in rows]
    charts = [
        ("total_params", "Total Parameters", "Parameters", "params_comparison.png"),
        ("gflops", "Computational Cost (GFLOPs, 256x256)", "GFLOPs (2 * MACs)", "flops_comparison.png"),
        ("avg_latency_ms", f"Inference Latency ({device_label}, 256x256)", "Latency (ms)", "latency_comparison.png"),
        ("model_size_mb", "Model Size (MiB)", "Size (MiB)", "model_size_comparison.png"),
    ]

    for key, title, ylabel, filename in charts:
        vals = [float(r[key]) for r in rows]
        fig, ax = plt.subplots(figsize=(10, 4.8))
        ax.bar(range(len(names)), vals)
        ax.set_xticks(range(len(names)))
        ax.set_xticklabels(names, rotation=30, ha="right", fontsize=8)
        ax.set_ylabel(ylabel)
        ax.set_title(title)
        ax.grid(True, axis="y", linestyle="--", alpha=0.4)
        fig.tight_layout()
        fig.savefig(graphs_dir / filename, dpi=150)
        plt.close(fig)


def _read_eval_metrics_if_present(cfg: Dict[str, Any]) -> Dict[str, str]:
    """Read actual trained-model RESIDE-6K test metrics if available, else return NOT TRAINED."""
    metrics_dir = Path(cfg["paths"].get("metrics_dir", "outputs/metrics"))
    csv_path = metrics_dir / "reside6k_test_per_image_metrics.csv"
    ckpt_path = Path(cfg["paths"].get("best_checkpoint", ""))

    if not ckpt_path.is_file() or not csv_path.is_file():
        return {
            "status": "NOT TRAINED",
            "psnr": "NOT TRAINED",
            "ssim": "NOT TRAINED",
            "mae": "NOT TRAINED",
            "mse": "NOT TRAINED",
        }

    psnrs, ssims, maes, mses = [], [], [], []
    with csv_path.open("r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            psnrs.append(float(row["psnr"]))
            ssims.append(float(row["ssim"]))
            maes.append(float(row["mae"]))
            mses.append(float(row["mse"]))

    if not psnrs:
        return {
            "status": "NOT TRAINED",
            "psnr": "NOT TRAINED",
            "ssim": "NOT TRAINED",
            "mae": "NOT TRAINED",
            "mse": "NOT TRAINED",
        }

    import numpy as np

    return {
        "status": f"TRAINED ({len(psnrs)} imgs)",
        "psnr": f"{np.mean(psnrs):.4f} +/- {np.std(psnrs):.4f}",
        "ssim": f"{np.mean(ssims):.4f} +/- {np.std(ssims):.4f}",
        "mae": f"{np.mean(maes):.6f} +/- {np.std(maes):.6f}",
        "mse": f"{np.mean(mses):.6f} +/- {np.std(mses):.6f}",
    }


def generate_comparison_and_ablation_reports(
    config_paths: Sequence[Path],
    output_dir: str | Path = Path("outputs/experiments"),
    complexity_rows: List[Dict[str, Any]] | None = None,
) -> Dict[str, Path]:
    """Generate architecture_comparison.csv, ablation_comparison.csv, and Markdown reports."""
    out_dir = Path(output_dir)
    reports_dir = out_dir / "reports"
    reports_dir.mkdir(parents=True, exist_ok=True)

    if complexity_rows is None:
        complexity_rows = benchmark_experiments(config_paths, output_dir=out_dir)

    comp_by_name = {r["experiment_name"]: r for r in complexity_rows}

    arch_rows: List[Dict[str, Any]] = []
    ablation_rows: List[Dict[str, Any]] = []

    for cfg_path in config_paths:
        cfg = load_experiment_config(cfg_path)
        name = cfg["experiment_name"]
        comp = comp_by_name[name]
        eval_m = _read_eval_metrics_if_present(cfg)

        row = {
            "experiment_name": name,
            "model_name": cfg["model"]["name"],
            "training_status": eval_m["status"],
            "total_params": comp["total_params"],
            "gmacs": comp["gmacs"],
            "gflops": comp["gflops"],
            "model_size_mb": comp["model_size_mb"],
            "avg_latency_ms": comp["avg_latency_ms"],
            "psnr": eval_m["psnr"],
            "ssim": eval_m["ssim"],
            "mae": eval_m["mae"],
            "mse": eval_m["mse"],
        }
        if name in {"unet_baseline", "ca_unet_baseline", "mcga_net_full"}:
            arch_rows.append(row)
        if name == "mcga_net_full" or name.startswith("ablation_"):
            ablation_rows.append(row)

    arch_csv = out_dir / "architecture_comparison.csv"
    ablation_csv = out_dir / "ablation_comparison.csv"
    for path, rows in ((arch_csv, arch_rows), (ablation_csv, ablation_rows)):
        if rows:
            with path.open("w", newline="", encoding="utf-8") as f:
                writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
                writer.writeheader()
                writer.writerows(rows)

    arch_md = reports_dir / "architecture_comparison.md"
    ablation_md = reports_dir / "ablation_analysis.md"

    arch_md.write_text(_format_markdown_report("Architecture Comparison", arch_rows), encoding="utf-8")
    ablation_md.write_text(_format_markdown_report("MCGA-Net Ablation Analysis", ablation_rows), encoding="utf-8")

    return {
        "architecture_csv": arch_csv,
        "ablation_csv": ablation_csv,
        "architecture_md": arch_md,
        "ablation_md": ablation_md,
    }


def _format_markdown_report(title: str, rows: List[Dict[str, Any]]) -> str:
    lines = [
        f"# {title}",
        "",
        "## Status Note",
        "- Complexity measurements (parameters, MACs, FLOPs, model size, CPU latency) are measured directly from the instantiated PyTorch models.",
        "- Models marked `NOT TRAINED` have not yet been trained on the full RESIDE-6K dataset; no trained-model dehazing metrics are fabricated.",
        "- PSNR/SSIM/MAE/MSE are computed per image and averaged across the test set (`mean +/- std`) when trained checkpoints are evaluated.",
        "",
        "| Experiment | Model | Status | Params | GMACs | GFLOPs | Size (MiB) | Latency (ms) | PSNR (dB) | SSIM | MAE | MSE |",
        "| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | :--- | :--- | :--- | :--- |",
    ]
    for r in rows:
        lines.append(
            f"| {r['experiment_name']} | {r['model_name']} | {r['training_status']} | "
            f"{r['total_params']:,} | {r['gmacs']} | {r['gflops']} | {r['model_size_mb']} | "
            f"{r['avg_latency_ms']} | {r['psnr']} | {r['ssim']} | {r['mae']} | {r['mse']} |"
        )
    lines.append("")
    return "\n".join(lines)
