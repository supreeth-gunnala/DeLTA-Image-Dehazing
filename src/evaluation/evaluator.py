"""Evaluation engine for MCGA-Net on RESIDE-6K and Haze1k test splits."""

from __future__ import annotations

import csv
from pathlib import Path
import time
from typing import Any, Dict, List, Optional

import torch
from torch.utils.data import DataLoader

from src.datasets.dehazing_dataset import (
    PairedDehazingDataset,
    collect_haze1k_pairs,
    collect_reside6k_pairs,
)
from src.evaluation.report_generator import generate_evaluation_report
from src.evaluation.visualization import save_comparison_image
from src.metrics.image_metrics import compute_all_metrics
from src.metrics.model_complexity import (
    count_parameters,
    measure_macs_and_flops,
    measure_peak_memory_mb,
)
from src.models import MCGA_Net
from src.training.checkpoint import load_checkpoint
from src.training.trainer import resolve_device


class Evaluator:
    """Loads a trained MCGA-Net checkpoint and evaluates test datasets independently."""

    def __init__(
        self,
        checkpoint_path: str | Path,
        config: Dict[str, Any],
        device: Optional[torch.device] = None,
    ) -> None:
        self.checkpoint_path = Path(checkpoint_path)
        self.config = config
        self.device = device if device is not None else resolve_device(config.get("device", "auto"))

        model_cfg = config.get("model", {})
        self.model = MCGA_Net(
            in_channels=int(model_cfg.get("in_channels", 3)),
            channels=tuple(int(c) for c in model_cfg.get("channels", (24, 40, 64, 96, 128))),
            cue_channels=int(model_cfg.get("cue_channels", 16)),
        ).to(self.device)

        load_checkpoint(self.checkpoint_path, self.model, map_location=self.device)
        self.model.eval()

        self.total_params, self.trainable_params = count_parameters(self.model)
        self.ops_profile = measure_macs_and_flops(
            self.model, input_shape=(1, 3, 256, 256), device=self.device
        )
        self.peak_memory_mb = measure_peak_memory_mb(
            self.model, input_shape=(1, 3, 256, 256), device=self.device
        )

    @torch.no_grad()
    def evaluate_dataset(
        self,
        dataset_name: str,
        dataset_tag: str,
        dataset: PairedDehazingDataset,
        num_visual_samples: int = 10,
    ) -> Dict[str, Any]:
        """Evaluate a single dataset (batch_size=1 to support arbitrary test resolutions)."""
        loader = DataLoader(dataset, batch_size=1, shuffle=False, num_workers=0)

        paths_cfg = self.config.get("paths", {})
        metrics_dir = Path(paths_cfg.get("metrics_dir", "outputs/metrics"))
        preds_dir = Path(paths_cfg.get("predictions_dir", "outputs/predictions")) / dataset_tag
        metrics_dir.mkdir(parents=True, exist_ok=True)
        preds_dir.mkdir(parents=True, exist_ok=True)

        csv_path = metrics_dir / f"{dataset_tag}_per_image_metrics.csv"
        per_image_rows: List[Dict[str, Any]] = []

        total_psnr = 0.0
        total_ssim = 0.0
        total_mse = 0.0
        total_mae = 0.0
        total_time_ms = 0.0

        for idx, (hazy, clear, meta) in enumerate(loader):
            hazy = hazy.to(self.device)
            clear = clear.to(self.device)

            if self.device.type == "cuda":
                torch.cuda.synchronize(self.device)
            t0 = time.perf_counter()
            restored = self.model(hazy)
            if self.device.type == "cuda":
                torch.cuda.synchronize(self.device)
            elapsed_ms = (time.perf_counter() - t0) * 1000.0

            m = compute_all_metrics(restored, clear, data_range=1.0)
            pair_id = meta["pair_id"][0]

            total_psnr += m["psnr"]
            total_ssim += m["ssim"]
            total_mse += m["mse"]
            total_mae += m["mae"]
            total_time_ms += elapsed_ms

            per_image_rows.append(
                {
                    "pair_id": pair_id,
                    "psnr": m["psnr"],
                    "ssim": m["ssim"],
                    "mse": m["mse"],
                    "mae": m["mae"],
                    "inference_ms": elapsed_ms,
                }
            )

            if idx < num_visual_samples:
                stem = Path(pair_id).stem
                save_comparison_image(
                    hazy=hazy[0],
                    restored=restored[0],
                    clear=clear[0],
                    save_path=preds_dir / f"{idx:03d}_{stem}.png",
                    pair_id=pair_id,
                    psnr_val=m["psnr"],
                    ssim_val=m["ssim"],
                )

        with csv_path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(
                f, fieldnames=["pair_id", "psnr", "ssim", "mse", "mae", "inference_ms"]
            )
            writer.writeheader()
            writer.writerows(per_image_rows)

        n = len(per_image_rows)
        return {
            "model_name": "MCGA-Net",
            "dataset_name": dataset_name,
            "dataset_tag": dataset_tag,
            "checkpoint_path": str(self.checkpoint_path),
            "device": str(self.device),
            "num_pairs": n,
            "avg_psnr": total_psnr / n,
            "avg_ssim": total_ssim / n,
            "avg_mse": total_mse / n,
            "avg_mae": total_mae / n,
            "avg_inference_ms": total_time_ms / n,
            "total_params": self.total_params,
            "trainable_params": self.trainable_params,
            "macs": self.ops_profile["macs"],
            "flops": self.ops_profile["flops"],
            "gmacs": self.ops_profile["gmacs"],
            "gflops": self.ops_profile["gflops"],
            "ops_convention": self.ops_profile["convention"],
            "peak_memory_mb": self.peak_memory_mb,
            "per_image_csv": str(csv_path),
            "predictions_dir": str(preds_dir),
        }

    def evaluate_reside6k(self) -> List[Dict[str, Any]]:
        """Evaluate the reserved RESIDE-6K test set."""
        data_cfg = self.config.get("data", {})
        eval_cfg = self.config.get("evaluation", {})
        reside_root = data_cfg.get("reside_root", "RESIDE-6K")
        num_samples = int(eval_cfg.get("num_visual_samples", 10))

        collection = collect_reside6k_pairs(root_dir=reside_root, split="test")
        dataset = PairedDehazingDataset(collection.pairs, paired_transform=None)
        res = self.evaluate_dataset(
            dataset_name="RESIDE-6K (test)",
            dataset_tag="reside6k_test",
            dataset=dataset,
            num_visual_samples=num_samples,
        )
        return [res]

    def evaluate_haze1k(self) -> List[Dict[str, Any]]:
        """Evaluate Haze1k_thin, Haze1k_moderate, and Haze1k_thick test splits separately."""
        data_cfg = self.config.get("data", {})
        eval_cfg = self.config.get("evaluation", {})
        haze1k_root = data_cfg.get("haze1k_root", "data/raw/Haze1k")
        subsets = eval_cfg.get("haze1k_subsets", ["Haze1k_thin", "Haze1k_moderate", "Haze1k_thick"])
        num_samples = int(eval_cfg.get("num_visual_samples", 10))

        results: List[Dict[str, Any]] = []
        for subset in subsets:
            collection = collect_haze1k_pairs(root_dir=haze1k_root, subset=subset, split="test")
            dataset = PairedDehazingDataset(collection.pairs, paired_transform=None)
            res = self.evaluate_dataset(
                dataset_name=f"Haze1k / {subset} (test)",
                dataset_tag=f"{subset.lower()}_test",
                dataset=dataset,
                num_visual_samples=num_samples,
            )
            results.append(res)
        return results

    def write_report(self, results: List[Dict[str, Any]]) -> Path:
        report_path = self.config.get("paths", {}).get(
            "evaluation_report", "outputs/reports/evaluation_summary.txt"
        )
        return generate_evaluation_report(results, output_path=report_path)
