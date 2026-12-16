"""CLI entry point for training MCGA-Net on RESIDE-6K."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import random
import sys
from typing import Any, Dict

import numpy as np
import torch
from torch.utils.data import DataLoader

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.datasets import (
    PairedDehazingDataset,
    PairedRandomTransform,
    collect_reside6k_pairs,
    split_pairs_deterministically,
)
from src.losses import CombinedDehazingLoss
from src.models import MCGA_Net
from src.training import (
    Trainer,
    build_optimizer,
    build_scheduler,
    resolve_device,
)


def set_global_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_config(config_path: Path) -> Dict[str, Any]:
    if not config_path.is_file():
        raise FileNotFoundError(f"Configuration file not found: {config_path}")
    with config_path.open("r", encoding="utf-8") as f:
        return json.load(f)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train MCGA-Net on RESIDE-6K.")
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/default_config.json"),
        help="Path to JSON configuration file.",
    )
    parser.add_argument(
        "--resume",
        type=Path,
        default=None,
        help="Optional path to checkpoint (.pth) to resume training from.",
    )
    args = parser.parse_args()

    config = load_config(args.config)
    seed = int(config.get("seed", 42))
    set_global_seed(seed)

    device = resolve_device(config.get("device", "auto"))
    data_cfg = config.get("data", {})
    model_cfg = config.get("model", {})
    loss_cfg = config.get("loss", {})
    opt_cfg = config.get("optimizer", {})
    sched_cfg = config.get("scheduler", {})

    # Collect RESIDE-6K training pairs only (test set is strictly reserved)
    reside_root = Path(data_cfg.get("reside_root", "RESIDE-6K"))
    collection = collect_reside6k_pairs(root_dir=reside_root, split="train")
    train_pairs, val_pairs = split_pairs_deterministically(
        collection.pairs,
        val_ratio=float(data_cfg.get("val_ratio", 0.1)),
        seed=seed,
    )

    train_transform = PairedRandomTransform(
        crop_size=int(data_cfg.get("crop_size", 256)),
        horizontal_flip_prob=float(data_cfg.get("horizontal_flip_prob", 0.5)),
        vertical_flip_prob=float(data_cfg.get("vertical_flip_prob", 0.0)),
    )
    train_dataset = PairedDehazingDataset(train_pairs, paired_transform=train_transform)
    val_dataset = PairedDehazingDataset(val_pairs, paired_transform=None)

    batch_size = int(data_cfg.get("batch_size", 4))
    num_workers = int(data_cfg.get("num_workers", 0))
    pin_memory = device.type == "cuda"

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=pin_memory,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
    )

    model = MCGA_Net(
        in_channels=int(model_cfg.get("in_channels", 3)),
        channels=tuple(int(c) for c in model_cfg.get("channels", (24, 40, 64, 96, 128))),
        cue_channels=int(model_cfg.get("cue_channels", 16)),
    )
    criterion = CombinedDehazingLoss(
        charbonnier_weight=float(loss_cfg.get("charbonnier_weight", 1.0)),
        ssim_weight=float(loss_cfg.get("ssim_weight", 0.2)),
        edge_weight=float(loss_cfg.get("edge_weight", 0.05)),
        charbonnier_eps=float(loss_cfg.get("charbonnier_eps", 1e-3)),
    )
    optimizer = build_optimizer(model, opt_cfg)
    scheduler = build_scheduler(optimizer, sched_cfg)

    trainer = Trainer(
        model=model,
        criterion=criterion,
        optimizer=optimizer,
        scheduler=scheduler,
        config=config,
        device=device,
    )

    if args.resume is not None:
        next_epoch = trainer.resume_from_checkpoint(args.resume)
        print(f"Resumed from {args.resume}; continuing at epoch {next_epoch}.")

    print(
        f"Starting MCGA-Net training on {device} | "
        f"train={len(train_dataset)}, val={len(val_dataset)}, "
        f"batch_size={batch_size}, epochs={trainer.total_epochs}"
    )
    trainer.fit(train_loader, val_loader)


if __name__ == "__main__":
    main()
