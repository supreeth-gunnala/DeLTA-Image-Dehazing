"""CSV experiment logging and Matplotlib curve plotting for MCGA-Net training."""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Dict, List


CSV_COLUMNS = [
    "epoch",
    "train_loss",
    "val_loss",
    "val_psnr",
    "val_ssim",
    "val_mse",
    "lr",
    "epoch_duration",
]


class TrainingLogger:
    """Logs per-epoch metrics to CSV and generates training curves when Matplotlib is available."""

    def __init__(self, history_csv: str | Path, graphs_dir: str | Path) -> None:
        self.history_csv = Path(history_csv)
        self.graphs_dir = Path(graphs_dir)
        self.history_csv.parent.mkdir(parents=True, exist_ok=True)
        self.graphs_dir.mkdir(parents=True, exist_ok=True)
        self.records: List[Dict[str, float]] = []

        if self.history_csv.exists():
            self._load_existing_csv()
        else:
            self._write_header()

    def _write_header(self) -> None:
        with self.history_csv.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=CSV_COLUMNS)
            writer.writeheader()

    def _load_existing_csv(self) -> None:
        with self.history_csv.open("r", newline="", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for row in reader:
                if not row or "epoch" not in row:
                    continue
                self.records.append(
                    {
                        "epoch": int(row["epoch"]),
                        "train_loss": float(row["train_loss"]),
                        "val_loss": float(row["val_loss"]),
                        "val_psnr": float(row["val_psnr"]),
                        "val_ssim": float(row["val_ssim"]),
                        "val_mse": float(row["val_mse"]),
                        "lr": float(row["lr"]),
                        "epoch_duration": float(row["epoch_duration"]),
                    }
                )

    def log_epoch(
        self,
        epoch: int,
        train_loss: float,
        val_loss: float,
        val_psnr: float,
        val_ssim: float,
        val_mse: float,
        lr: float,
        epoch_duration: float,
    ) -> None:
        """Append one epoch's metrics to CSV and update plots."""
        record = {
            "epoch": int(epoch),
            "train_loss": float(train_loss),
            "val_loss": float(val_loss),
            "val_psnr": float(val_psnr),
            "val_ssim": float(val_ssim),
            "val_mse": float(val_mse),
            "lr": float(lr),
            "epoch_duration": float(epoch_duration),
        }
        # Replace if resuming/re-running the same epoch index
        self.records = [r for r in self.records if r["epoch"] != record["epoch"]]
        self.records.append(record)
        self.records.sort(key=lambda r: r["epoch"])

        with self.history_csv.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=CSV_COLUMNS)
            writer.writeheader()
            writer.writerows(self.records)

        self.plot_curves()

    def plot_curves(self) -> None:
        """Save loss, PSNR, SSIM, and learning-rate curves if Matplotlib is installed."""
        if not self.records:
            return
        try:
            import matplotlib

            matplotlib.use("Agg")
            import matplotlib.pyplot as plt
        except ImportError:
            print("[Logger] Matplotlib not installed; skipping curve generation.")
            return

        epochs = [r["epoch"] for r in self.records]

        # 1. Loss curve
        fig, ax = plt.subplots(figsize=(7, 4.5))
        ax.plot(epochs, [r["train_loss"] for r in self.records], label="Train Loss", marker="o", markersize=3)
        ax.plot(epochs, [r["val_loss"] for r in self.records], label="Val Loss", marker="s", markersize=3)
        ax.set_xlabel("Epoch")
        ax.set_ylabel("Loss")
        ax.set_title("MCGA-Net Training & Validation Loss")
        ax.grid(True, linestyle="--", alpha=0.4)
        ax.legend()
        fig.tight_layout()
        fig.savefig(self.graphs_dir / "loss_curve.png", dpi=150)
        plt.close(fig)

        # 2. PSNR curve
        self._save_single_curve(
            plt,
            epochs,
            [r["val_psnr"] for r in self.records],
            ylabel="PSNR (dB)",
            title="Validation PSNR",
            filename="psnr_curve.png",
        )

        # 3. SSIM curve
        self._save_single_curve(
            plt,
            epochs,
            [r["val_ssim"] for r in self.records],
            ylabel="SSIM",
            title="Validation SSIM",
            filename="ssim_curve.png",
        )

        # 4. Learning rate curve
        self._save_single_curve(
            plt,
            epochs,
            [r["lr"] for r in self.records],
            ylabel="Learning Rate",
            title="Learning Rate Schedule",
            filename="learning_rate_curve.png",
        )

    def _save_single_curve(
        self,
        plt,
        epochs: List[int],
        values: List[float],
        ylabel: str,
        title: str,
        filename: str,
    ) -> None:
        fig, ax = plt.subplots(figsize=(7, 4.5))
        ax.plot(epochs, values, marker="o", markersize=3)
        ax.set_xlabel("Epoch")
        ax.set_ylabel(ylabel)
        ax.set_title(f"MCGA-Net {title}")
        ax.grid(True, linestyle="--", alpha=0.4)
        fig.tight_layout()
        fig.savefig(self.graphs_dir / filename, dpi=150)
        plt.close(fig)
