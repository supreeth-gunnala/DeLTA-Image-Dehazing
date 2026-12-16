"""Learning-rate scheduler builder with ReduceLROnPlateau, CosineAnnealingLR, and optional warmup."""

from __future__ import annotations

from typing import Any, Dict, Optional

import torch


class WarmupSchedulerWrapper:
    """Wraps a base scheduler with linear learning-rate warmup for `warmup_epochs` epochs."""

    def __init__(
        self,
        optimizer: torch.optim.Optimizer,
        base_scheduler: object,
        warmup_epochs: int = 0,
        warmup_start_factor: float = 0.1,
    ) -> None:
        self.optimizer = optimizer
        self.base_scheduler = base_scheduler
        self.warmup_epochs = int(warmup_epochs)
        self.warmup_start_factor = float(warmup_start_factor)
        self.base_lrs = [float(g["lr"]) for g in optimizer.param_groups]
        self.last_epoch = 0

        if self.warmup_epochs > 0:
            self._set_lr_scale(self.warmup_start_factor)

    def _set_lr_scale(self, scale: float) -> None:
        for group, base_lr in zip(self.optimizer.param_groups, self.base_lrs):
            group["lr"] = base_lr * scale

    def step(self, metric: Optional[float] = None) -> None:
        self.last_epoch += 1
        if self.warmup_epochs > 0 and self.last_epoch <= self.warmup_epochs:
            progress = self.last_epoch / float(self.warmup_epochs)
            scale = self.warmup_start_factor + (1.0 - self.warmup_start_factor) * progress
            self._set_lr_scale(scale)
            return

        if isinstance(self.base_scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau):
            if metric is None:
                raise ValueError("ReduceLROnPlateau requires a validation metric.")
            self.base_scheduler.step(metric)
        else:
            self.base_scheduler.step()  # type: ignore[union-attr]

    def state_dict(self) -> Dict[str, Any]:
        return {
            "warmup_epochs": self.warmup_epochs,
            "warmup_start_factor": self.warmup_start_factor,
            "base_lrs": self.base_lrs,
            "last_epoch": self.last_epoch,
            "base_scheduler": self.base_scheduler.state_dict(),  # type: ignore[union-attr]
        }

    def load_state_dict(self, state: Dict[str, Any]) -> None:
        self.warmup_epochs = int(state.get("warmup_epochs", self.warmup_epochs))
        self.warmup_start_factor = float(state.get("warmup_start_factor", self.warmup_start_factor))
        self.base_lrs = list(state.get("base_lrs", self.base_lrs))
        self.last_epoch = int(state.get("last_epoch", 0))
        if "base_scheduler" in state:
            self.base_scheduler.load_state_dict(state["base_scheduler"])  # type: ignore[union-attr]


def build_scheduler(
    optimizer: torch.optim.Optimizer,
    sched_cfg: Dict[str, Any],
    total_epochs: int = 100,
) -> object:
    """Build ReduceLROnPlateau or CosineAnnealingLR, optionally wrapped with linear warmup."""
    name = str(sched_cfg.get("name", "ReduceLROnPlateau")).lower()
    warmup_epochs = int(sched_cfg.get("warmup_epochs", 0))
    warmup_start_factor = float(sched_cfg.get("warmup_start_factor", 0.1))

    if name == "reducelronplateau":
        monitor = str(sched_cfg.get("monitor", "val_psnr"))
        default_mode = "max" if "psnr" in monitor or "ssim" in monitor else "min"
        base: object = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer,
            mode=str(sched_cfg.get("mode", default_mode)),
            factor=float(sched_cfg.get("factor", 0.5)),
            patience=int(sched_cfg.get("patience", 5)),
            min_lr=float(sched_cfg.get("min_lr", 1e-6)),
        )
    elif name == "cosineannealinglr":
        t_max = max(1, int(sched_cfg.get("t_max", total_epochs - warmup_epochs)))
        base = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer,
            T_max=t_max,
            eta_min=float(sched_cfg.get("min_lr", 1e-6)),
        )
    else:
        raise ValueError(
            f"Unsupported scheduler '{name}'. Supported: 'ReduceLROnPlateau', 'CosineAnnealingLR'."
        )

    if warmup_epochs > 0:
        return WarmupSchedulerWrapper(
            optimizer,
            base_scheduler=base,
            warmup_epochs=warmup_epochs,
            warmup_start_factor=warmup_start_factor,
        )
    return base
