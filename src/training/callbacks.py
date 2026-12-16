"""Training callbacks: early stopping, best-checkpoint tracking, LR monitoring, and reporting."""

from __future__ import annotations

from typing import Optional


class EarlyStopping:
    """Stop training when a monitored metric stops improving."""

    def __init__(self, patience: int = 15, mode: str = "max", min_delta: float = 0.0) -> None:
        if patience <= 0:
            raise ValueError(f"patience must be positive, got {patience}.")
        if mode not in {"min", "max"}:
            raise ValueError(f"mode must be 'min' or 'max', got '{mode}'.")
        self.patience = patience
        self.mode = mode
        self.min_delta = min_delta
        self.best_value: Optional[float] = None
        self.num_bad_epochs = 0
        self.should_stop = False

    def step(self, value: float) -> bool:
        """Update early-stopping state with `value` and return whether to stop."""
        if self.best_value is None:
            self.best_value = value
            self.num_bad_epochs = 0
            return False

        improved = (
            (value > self.best_value + self.min_delta)
            if self.mode == "max"
            else (value < self.best_value - self.min_delta)
        )
        if improved:
            self.best_value = value
            self.num_bad_epochs = 0
        else:
            self.num_bad_epochs += 1
            if self.num_bad_epochs >= self.patience:
                self.should_stop = True
        return self.should_stop


class BestModelTracker:
    """Track whether the current epoch achieved a new best validation PSNR."""

    def __init__(self, initial_best_psnr: float = float("-inf")) -> None:
        self.best_psnr = float(initial_best_psnr)

    def is_better(self, val_psnr: float) -> bool:
        if val_psnr > self.best_psnr:
            self.best_psnr = float(val_psnr)
            return True
        return False


class LearningRateMonitor:
    """Extract current learning rate(s) from a PyTorch optimizer."""

    @staticmethod
    def current_lr(optimizer) -> float:
        return float(optimizer.param_groups[0]["lr"])


class ProgressReporter:
    """Format concise per-epoch training summaries."""

    @staticmethod
    def report_epoch(
        epoch: int,
        total_epochs: int,
        train_loss: float,
        val_loss: float,
        val_psnr: float,
        val_ssim: float,
        val_mse: float,
        lr: float,
        duration_sec: float,
        is_best: bool,
    ) -> None:
        best_tag = " [BEST]" if is_best else ""
        print(
            f"Epoch {epoch:03d}/{total_epochs:03d} | "
            f"train_loss={train_loss:.5f} | val_loss={val_loss:.5f} | "
            f"PSNR={val_psnr:.3f} dB | SSIM={val_ssim:.4f} | MSE={val_mse:.6f} | "
            f"lr={lr:.2e} | {duration_sec:.1f}s{best_tag}"
        )
