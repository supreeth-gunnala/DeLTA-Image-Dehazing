"""Reusable PyTorch training engine for MCGA-Net and baseline dehazing models."""

from __future__ import annotations

import math
from pathlib import Path
import time
from typing import Any, Dict, Optional

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from src.metrics.image_metrics import compute_all_metrics
from src.training.callbacks import (
    BestModelTracker,
    EarlyStopping,
    LearningRateMonitor,
    ProgressReporter,
)
from src.training.checkpoint import load_checkpoint, save_checkpoint
from src.training.logger import TrainingLogger


def resolve_device(device_pref: str = "auto") -> torch.device:
    """Resolve `auto`, `cpu`, or `cuda[:idx]` into a `torch.device`."""
    pref = str(device_pref).lower()
    if pref == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if pref.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError(f"Requested device '{device_pref}' but CUDA is not available.")
    return torch.device(device_pref)


class Trainer:
    """End-to-end training and validation engine for image dehazing models."""

    def __init__(
        self,
        model: nn.Module,
        criterion: nn.Module,
        optimizer: torch.optim.Optimizer,
        scheduler: Optional[object],
        config: Dict[str, Any],
        device: Optional[torch.device] = None,
        logger: Optional[TrainingLogger] = None,
    ) -> None:
        self.config = config
        self.device = device if device is not None else resolve_device(config.get("device", "auto"))
        self.model = model.to(self.device)
        self.criterion = criterion.to(self.device)
        self.optimizer = optimizer
        self.scheduler = scheduler

        train_cfg = config.get("training", {})
        sched_cfg = config.get("scheduler", {})
        paths_cfg = config.get("paths", {})

        self.total_epochs = int(train_cfg.get("epochs", 100))
        self.grad_clip_norm = float(train_cfg.get("grad_clip_norm", 1.0))
        self.grad_accum_steps = max(1, int(train_cfg.get("gradient_accumulation_steps", 1)))
        self.periodic_checkpoint_every = int(train_cfg.get("periodic_checkpoint_every", 0))
        self.seed = int(config.get("seed", 42))

        if bool(train_cfg.get("deterministic", False)):
            torch.use_deterministic_algorithms(True, warn_only=True)
            if torch.cuda.is_available():
                torch.backends.cudnn.deterministic = True
                torch.backends.cudnn.benchmark = False

        self.use_amp = bool(config.get("mixed_precision", True)) and self.device.type == "cuda"
        self.scaler = torch.amp.GradScaler("cuda", enabled=self.use_amp) if self.use_amp else None

        self.scheduler_monitor = str(sched_cfg.get("monitor", "val_psnr"))
        early_patience = int(train_cfg.get("early_stopping_patience", 15))
        early_mode = "max" if "psnr" in self.scheduler_monitor or "ssim" in self.scheduler_monitor else "min"
        self.early_stopping = EarlyStopping(patience=early_patience, mode=early_mode)
        self.best_psnr_tracker = BestModelTracker()
        self.best_ssim_tracker = BestModelTracker()

        # Backward-compatible alias
        self.best_tracker = self.best_psnr_tracker

        ckpt_dir = Path(paths_cfg.get("checkpoints_dir", "outputs/checkpoints"))
        self.best_checkpoint_path = Path(paths_cfg.get("best_checkpoint", ckpt_dir / "best_model.pth"))
        self.best_ssim_checkpoint_path = Path(
            paths_cfg.get("best_ssim_checkpoint", self.best_checkpoint_path.parent / "best_model_ssim.pth")
        )
        self.latest_checkpoint_path = Path(paths_cfg.get("latest_checkpoint", ckpt_dir / "latest_checkpoint.pth"))

        if logger is not None:
            self.logger = logger
        else:
            self.logger = TrainingLogger(
                history_csv=paths_cfg.get("history_csv", "outputs/logs/training_history.csv"),
                graphs_dir=paths_cfg.get("graphs_dir", "outputs/graphs"),
            )

        self.start_epoch = 1

    def resume_from_checkpoint(self, checkpoint_path: str | Path) -> int:
        """Load training state from checkpoint and return the next epoch to run."""
        ckpt = load_checkpoint(
            filepath=checkpoint_path,
            model=self.model,
            optimizer=self.optimizer,
            scheduler=self.scheduler,
            scaler=self.scaler,
            map_location=self.device,
            expected_model_config=self.config.get("model"),
        )
        last_epoch = int(ckpt.get("epoch", 0))
        best_psnr = float(ckpt.get("best_val_psnr", float("-inf")))
        best_ssim = float(ckpt.get("best_val_ssim", float("-inf")))
        self.best_psnr_tracker.best_psnr = best_psnr
        self.best_ssim_tracker.best_psnr = best_ssim
        self.early_stopping.best_value = (
            best_psnr if self.early_stopping.mode == "max" and math.isfinite(best_psnr) else None
        )
        self.start_epoch = last_epoch + 1
        return self.start_epoch

    def _optimizer_step(self) -> None:
        if self.use_amp and self.scaler is not None:
            self.scaler.unscale_(self.optimizer)
            if self.grad_clip_norm > 0.0:
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.grad_clip_norm)
            self.scaler.step(self.optimizer)
            self.scaler.update()
        else:
            if self.grad_clip_norm > 0.0:
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.grad_clip_norm)
            self.optimizer.step()
        self.optimizer.zero_grad(set_to_none=True)

    def train_one_epoch(self, train_loader: DataLoader) -> Dict[str, float]:
        """Run one training epoch and return loss, duration, and throughput."""
        if len(train_loader) == 0:
            raise ValueError("train_loader is empty.")

        self.model.train()
        self.optimizer.zero_grad(set_to_none=True)
        running_loss = 0.0
        num_batches = 0
        num_samples = 0
        t0 = time.perf_counter()

        for batch_idx, batch in enumerate(train_loader):
            hazy = batch[0].to(self.device, non_blocking=self.device.type == "cuda")
            clear = batch[1].to(self.device, non_blocking=self.device.type == "cuda")

            if self.use_amp and self.scaler is not None:
                with torch.amp.autocast("cuda"):
                    pred = self.model(hazy)

                # Calculate loss in FP32 for numerical stability
                pred_fp32 = pred.float()
                clear_fp32 = clear.float()

                loss, components = self.criterion(
                    pred_fp32, clear_fp32, return_components=True
                )

                if not torch.isfinite(pred_fp32).all():
                    raise RuntimeError(
                        f"NON-FINITE PREDICTION at batch {batch_idx}"
                    )

                if not torch.isfinite(loss):
                    component_details = {
                        name: float(value.detach().cpu().item())
                        for name, value in components.items()
                    }

                    pred_finite = bool(torch.isfinite(pred_fp32).all().item())
                    pred_min = float(pred_fp32.nan_to_num().min().item())
                    pred_max = float(pred_fp32.nan_to_num().max().item())

                    raise RuntimeError(
                        f"NON-FINITE LOSS at batch {batch_idx} | "
                        f"Components: {component_details} | "
                        f"Prediction finite: {pred_finite} | "
                        f"Prediction range after nan_to_num: "
                        f"[{pred_min}, {pred_max}]"
                    )

                scaled_loss = loss / self.grad_accum_steps
                self.scaler.scale(scaled_loss).backward()
            else:
                pred = self.model(hazy)
                loss = self.criterion(pred, clear)
                if not torch.isfinite(loss):
                    raise RuntimeError(f"Non-finite training loss detected at batch {batch_idx}: {loss.item()}")
                scaled_loss = loss / self.grad_accum_steps
                scaled_loss.backward()

            if (batch_idx + 1) % self.grad_accum_steps == 0 or (batch_idx + 1) == len(train_loader):
                self._optimizer_step()

            running_loss += float(loss.item())
            num_batches += 1
            num_samples += hazy.shape[0]

        train_time = max(1e-6, time.perf_counter() - t0)
        return {
            "train_loss": running_loss / num_batches,
            "train_time_sec": train_time,
            "throughput_imgs_per_sec": num_samples / train_time,
        }

    @torch.no_grad()
    def validate_one_epoch(self, val_loader: DataLoader) -> Dict[str, float]:
        """Run one validation epoch and return val metrics and validation time."""
        if len(val_loader) == 0:
            raise ValueError("val_loader is empty.")

        self.model.eval()
        total_loss = 0.0
        total_psnr = 0.0
        total_ssim = 0.0
        total_mse = 0.0
        num_samples = 0
        t0 = time.perf_counter()

        for batch_idx, batch in enumerate(val_loader):
            hazy = batch[0].to(self.device, non_blocking=self.device.type == "cuda")
            clear = batch[1].to(self.device, non_blocking=self.device.type == "cuda")
            batch_size = hazy.shape[0]

            pred = self.model(hazy)
            loss = self.criterion(pred, clear)
            if not torch.isfinite(loss):
                raise RuntimeError(f"Non-finite validation loss at batch {batch_idx}: {loss.item()}")

            metrics = compute_all_metrics(pred, clear, data_range=1.0)
            total_loss += float(loss.item()) * batch_size
            total_psnr += metrics["psnr"] * batch_size
            total_ssim += metrics["ssim"] * batch_size
            total_mse += metrics["mse"] * batch_size
            num_samples += batch_size

        val_time = max(1e-6, time.perf_counter() - t0)
        return {
            "val_loss": total_loss / num_samples,
            "val_psnr": total_psnr / num_samples,
            "val_ssim": total_ssim / num_samples,
            "val_mse": total_mse / num_samples,
            "val_time_sec": val_time,
        }

    def _step_scheduler(self, val_stats: Dict[str, float]) -> None:
        if self.scheduler is None:
            return
        if isinstance(self.scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau):
            monitor_val = (
                val_stats["val_psnr"]
                if self.scheduler_monitor == "val_psnr"
                else val_stats["val_loss"]
            )
            self.scheduler.step(monitor_val)
        else:
            # Supports CosineAnnealingLR and WarmupSchedulerWrapper
            monitor_val = (
                val_stats["val_psnr"]
                if self.scheduler_monitor == "val_psnr"
                else val_stats["val_loss"]
            )
            try:
                self.scheduler.step(monitor_val)  # type: ignore[call-arg]
            except TypeError:
                self.scheduler.step()  # type: ignore[call-arg]

    def fit(
        self,
        train_loader: DataLoader,
        val_loader: DataLoader,
        max_epochs: Optional[int] = None,
    ) -> Dict[str, Any]:
        """Execute the full training loop from `self.start_epoch` to `end_epoch`."""
        end_epoch = self.total_epochs if max_epochs is None else int(max_epochs)
        last_summary: Dict[str, Any] = {}

        for epoch in range(self.start_epoch, end_epoch + 1):
            t0 = time.perf_counter()
            train_stats = self.train_one_epoch(train_loader)
            val_stats = self.validate_one_epoch(val_loader)
            duration = time.perf_counter() - t0

            self._step_scheduler(val_stats)

            current_lr = LearningRateMonitor.current_lr(self.optimizer)
            is_best_psnr = self.best_psnr_tracker.is_better(val_stats["val_psnr"])
            is_best_ssim = self.best_ssim_tracker.is_better(val_stats["val_ssim"])

            self.logger.log_epoch(
                epoch=epoch,
                train_loss=train_stats["train_loss"],
                val_loss=val_stats["val_loss"],
                val_psnr=val_stats["val_psnr"],
                val_ssim=val_stats["val_ssim"],
                val_mse=val_stats["val_mse"],
                lr=current_lr,
                epoch_duration=duration,
            )

            ckpt_kwargs = dict(
                model=self.model,
                optimizer=self.optimizer,
                scheduler=self.scheduler,
                epoch=epoch,
                best_val_psnr=self.best_psnr_tracker.best_psnr,
                best_val_ssim=self.best_ssim_tracker.best_psnr,
                config=self.config,
                seed=self.seed,
                scaler=self.scaler,
                history=self.logger.records,
                metadata={"val_stats": val_stats, "train_stats": train_stats},
            )

            save_checkpoint(filepath=self.latest_checkpoint_path, **ckpt_kwargs)

            if is_best_psnr:
                save_checkpoint(filepath=self.best_checkpoint_path, **ckpt_kwargs)

            if is_best_ssim:
                save_checkpoint(filepath=self.best_ssim_checkpoint_path, **ckpt_kwargs)

            if self.periodic_checkpoint_every > 0 and epoch % self.periodic_checkpoint_every == 0:
                periodic_path = self.latest_checkpoint_path.parent / f"checkpoint_epoch_{epoch:03d}.pth"
                save_checkpoint(filepath=periodic_path, **ckpt_kwargs)

            ProgressReporter.report_epoch(
                epoch=epoch,
                total_epochs=end_epoch,
                train_loss=train_stats["train_loss"],
                val_loss=val_stats["val_loss"],
                val_psnr=val_stats["val_psnr"],
                val_ssim=val_stats["val_ssim"],
                val_mse=val_stats["val_mse"],
                lr=current_lr,
                duration_sec=duration,
                is_best=is_best_psnr,
            )

            last_summary = {
                "epoch": epoch,
                **train_stats,
                **val_stats,
                "lr": current_lr,
                "best_val_psnr": self.best_psnr_tracker.best_psnr,
                "best_val_ssim": self.best_ssim_tracker.best_psnr,
                "is_best": is_best_psnr,
            }

            early_val = (
                val_stats["val_psnr"]
                if self.early_stopping.mode == "max"
                else val_stats["val_loss"]
            )
            if self.early_stopping.step(early_val):
                print(
                    f"[EarlyStopping] Stopping early at epoch {epoch} "
                    f"(no improvement for {self.early_stopping.patience} epochs)."
                )
                break

        return last_summary
