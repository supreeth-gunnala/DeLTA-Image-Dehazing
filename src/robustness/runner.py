"""Robustness evaluation runner, CSV/Markdown reporting, and degradation curves."""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Any, Dict, List, Sequence

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from src.evaluation.visualization import save_comparison_image
from src.metrics.image_metrics import compute_all_metrics
from src.robustness.corruptions import CORRUPTION_SUITE


@torch.no_grad()
def evaluate_robustness(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    output_dir: str | Path = Path("outputs/robustness"),
    conditions: Sequence[str] | None = None,
    is_trained_checkpoint: bool = False,
) -> List[Dict[str, Any]]:
    """Evaluate `model` under each corruption applied ONLY to hazy inputs."""
    out_dir = Path(output_dir)
    graphs_dir = out_dir / "graphs"
    vis_dir = out_dir / "visuals"
    out_dir.mkdir(parents=True, exist_ok=True)
    graphs_dir.mkdir(parents=True, exist_ok=True)
    vis_dir.mkdir(parents=True, exist_ok=True)

    selected = list(conditions) if conditions is not None else list(CORRUPTION_SUITE.keys())
    if "clean" not in selected:
        selected.insert(0, "clean")

    model.eval()
    rows: List[Dict[str, Any]] = []
    clean_psnr = None
    clean_ssim = None

    for cond in selected:
        if cond not in CORRUPTION_SUITE:
            raise ValueError(f"Unknown corruption '{cond}'. Supported: {list(CORRUPTION_SUITE.keys())}")
        fn = CORRUPTION_SUITE[cond]

        tot_psnr = tot_ssim = tot_mae = tot_mse = 0.0
        n = 0
        saved_vis = False
        for batch in loader:
            hazy = batch[0].to(device)
            clear = batch[1].to(device)
            corrupted_hazy = fn(hazy)
            restored = model(corrupted_hazy)

            m = compute_all_metrics(restored, clear, data_range=1.0)
            bs = hazy.shape[0]
            tot_psnr += m["psnr"] * bs
            tot_ssim += m["ssim"] * bs
            tot_mae += m["mae"] * bs
            tot_mse += m["mse"] * bs
            n += bs

            if not saved_vis:
                save_comparison_image(
                    hazy=corrupted_hazy[0],
                    restored=restored[0],
                    clear=clear[0],
                    save_path=vis_dir / f"{cond}.png",
                    pair_id=cond,
                    psnr_val=m["psnr"],
                    ssim_val=m["ssim"],
                )
                saved_vis = True

        avg_psnr = tot_psnr / n
        avg_ssim = tot_ssim / n
        if cond == "clean":
            clean_psnr = avg_psnr
            clean_ssim = avg_ssim

        rows.append(
            {
                "condition": cond,
                "status": "TRAINED" if is_trained_checkpoint else "SMOKE_TEST_UNWEIGHTED",
                "num_samples": n,
                "psnr": round(avg_psnr, 4),
                "ssim": round(avg_ssim, 4),
                "mae": round(tot_mae / n, 6),
                "mse": round(tot_mse / n, 6),
                "delta_psnr": round(avg_psnr - (clean_psnr or avg_psnr), 4),
                "delta_ssim": round(avg_ssim - (clean_ssim or avg_ssim), 4),
            }
        )

    csv_path = out_dir / "robustness_results.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    _plot_robustness_graphs(rows, graphs_dir)
    _write_robustness_report(rows, out_dir / "robustness_report.md", is_trained_checkpoint)
    return rows


def _plot_robustness_graphs(rows: List[Dict[str, Any]], graphs_dir: Path) -> None:
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return

    conds = [r["condition"] for r in rows]
    for key, title, ylabel, fname in (
        ("psnr", "Robustness: PSNR Across Corruptions", "PSNR (dB)", "psnr_degradation.png"),
        ("ssim", "Robustness: SSIM Across Corruptions", "SSIM", "ssim_degradation.png"),
    ):
        vals = [r[key] for r in rows]
        fig, ax = plt.subplots(figsize=(10, 4.5))
        ax.bar(range(len(conds)), vals)
        ax.set_xticks(range(len(conds)))
        ax.set_xticklabels(conds, rotation=30, ha="right", fontsize=8)
        ax.set_ylabel(ylabel)
        ax.set_title(title)
        ax.grid(True, axis="y", linestyle="--", alpha=0.4)
        fig.tight_layout()
        fig.savefig(graphs_dir / fname, dpi=150)
        plt.close(fig)


def _write_robustness_report(
    rows: List[Dict[str, Any]],
    report_path: Path,
    is_trained: bool,
) -> None:
    label = "Trained Checkpoint" if is_trained else "Synthetic / Untrained Smoke Test (Not Trained Performance)"
    lines = [
        "# Robustness Evaluation Report",
        f"- Mode: **{label}**",
        "",
        "| Condition | Samples | PSNR (dB) | Delta PSNR | SSIM | Delta SSIM | MAE | MSE |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for r in rows:
        lines.append(
            f"| {r['condition']} | {r['num_samples']} | {r['psnr']:.4f} | {r['delta_psnr']:+.4f} | "
            f"{r['ssim']:.4f} | {r['delta_ssim']:+.4f} | {r['mae']:.6f} | {r['mse']:.6f} |"
        )
    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
