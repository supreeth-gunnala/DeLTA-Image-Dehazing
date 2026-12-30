"""Training and validation engine for AMGN-RUNet."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from base_paper.amgn import compute_ground_truth_attention_map
from base_paper.checkpoint import load_checkpoint, save_checkpoint
from base_paper.dataset import (
    PairedDehazeDataset,
    discover_pairs_from_dirs,
    load_pairs_from_manifest,
    split_pairs,
)
from base_paper.losses import AMGNRUNetLoss
from base_paper.metrics import evaluate_metrics
from base_paper.model import AMGNRUNet
from base_paper.utils import ensure_dir, resolve_device, save_config, set_seed


VALID_PROTOCOLS = {"paper_full", "shared_split"}


def get_accumulation_group_size(step: int, total_steps: int, grad_accum_steps: int) -> int:
    """Return the actual number of micro-batches in the accumulation group containing `step`.

    For complete groups this equals `grad_accum_steps`; for a trailing incomplete group
    at the end of an epoch it equals `total_steps % grad_accum_steps`.
    """
    if grad_accum_steps <= 1:
        return 1
    group_start = (step // grad_accum_steps) * grad_accum_steps
    group_end = min(group_start + grad_accum_steps, total_steps)
    return max(1, group_end - group_start)


def resolve_protocol(config: dict[str, Any]) -> str:
    """Validate and return the configured training protocol ('paper_full' or 'shared_split')."""
    protocol = str(config.get("protocol", "shared_split"))
    if protocol not in VALID_PROTOCOLS:
        raise ValueError(
            f"Invalid training protocol '{protocol}'. Expected one of {sorted(VALID_PROTOCOLS)}."
        )
    return protocol


def build_dataloaders(config: dict[str, Any]) -> tuple[DataLoader, DataLoader | None, dict[str, int]]:
    """Construct training and optional validation DataLoaders from configuration."""
    protocol = resolve_protocol(config)
    data_cfg = config["data"]
    train_cfg = config["training"]
    seed = config.get("seed", 42)

    if data_cfg.get("train_manifest_csv"):
        all_train_pairs = load_pairs_from_manifest(data_cfg["train_manifest_csv"])
    else:
        report = discover_pairs_from_dirs(data_cfg["train_hazy_dir"], data_cfg["train_clear_dir"])
        if report.missing_clear_for_hazy:
            print(f"[Dataset Warning] {len(report.missing_clear_for_hazy)} hazy images lacked a clear match.")
        if report.missing_hazy_for_clear:
            print(f"[Dataset Warning] {len(report.missing_hazy_for_clear)} clear images lacked a hazy match.")
        if report.duplicate_hazy_stems or report.duplicate_clear_stems:
            print(
                f"[Dataset Warning] Duplicate stems found "
                f"(hazy={len(report.duplicate_hazy_stems)}, clear={len(report.duplicate_clear_stems)})."
            )
        all_train_pairs = report.pairs

    if not all_train_pairs:
        raise ValueError("Zero training image pairs discovered. Check train_hazy_dir / train_clear_dir or manifest.")

    val_pairs: list[Any] = []
    if protocol == "paper_full":
        train_pairs = all_train_pairs
    else:
        if data_cfg.get("val_manifest_csv"):
            train_pairs = all_train_pairs
            val_pairs = load_pairs_from_manifest(data_cfg["val_manifest_csv"])
        elif data_cfg.get("val_hazy_dir") and data_cfg.get("val_clear_dir"):
            train_pairs = all_train_pairs
            val_pairs = discover_pairs_from_dirs(data_cfg["val_hazy_dir"], data_cfg["val_clear_dir"]).pairs
        else:
            train_pairs, val_pairs = split_pairs(
                all_train_pairs,
                val_ratio=data_cfg.get("val_split_ratio", 0.1),
                seed=seed,
            )

    print(
        f"[Dataset] protocol={protocol} | discovered={len(all_train_pairs)} "
        f"| train={len(train_pairs)} | val={len(val_pairs)}"
    )

    image_size = data_cfg.get("image_size", [400, 400])
    train_ds = PairedDehazeDataset(
        pairs=train_pairs,
        image_size=image_size,
        random_horizontal_flip=data_cfg.get("random_horizontal_flip", False),
        random_vertical_flip=data_cfg.get("random_vertical_flip", False),
    )

    micro_batch_size = train_cfg.get("micro_batch_size", 4)
    num_workers = data_cfg.get("num_workers", 2)
    pin_memory = data_cfg.get("pin_memory", True) and torch.cuda.is_available()

    train_loader = DataLoader(
        train_ds,
        batch_size=micro_batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=pin_memory,
        drop_last=False,
    )

    val_loader: DataLoader | None = None
    if val_pairs:
        val_ds = PairedDehazeDataset(
            pairs=val_pairs,
            image_size=image_size,
            random_horizontal_flip=False,
            random_vertical_flip=False,
        )
        val_loader = DataLoader(
            val_ds,
            batch_size=micro_batch_size,
            shuffle=False,
            num_workers=num_workers,
            pin_memory=pin_memory,
            drop_last=False,
        )

    counts = {
        "discovered_pairs": len(all_train_pairs),
        "train_pairs": len(train_pairs),
        "val_pairs": len(val_pairs),
    }
    return train_loader, val_loader, counts


def build_optimizer_and_scheduler(
    model: torch.nn.Module,
    train_cfg: dict[str, Any],
) -> tuple[torch.optim.Optimizer, torch.optim.lr_scheduler._LRScheduler]:
    """Create Adam optimizer and CosineAnnealingLR scheduler."""
    opt_cfg = train_cfg["optimizer"]
    sched_cfg = train_cfg["scheduler"]

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=opt_cfg.get("lr", 1e-4),
        betas=tuple(opt_cfg.get("betas", [0.9, 0.999])),
        weight_decay=opt_cfg.get("weight_decay", 0.0),
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=sched_cfg.get("t_max", train_cfg.get("epochs", 300)),
        eta_min=sched_cfg.get("eta_min", 1e-6),
    )
    return optimizer, scheduler


def validate_epoch(
    model: AMGNRUNet,
    val_loader: DataLoader,
    criterion: AMGNRUNetLoss,
    device: torch.device,
    epoch: int,
    mgt_epsilon: float = 1e-6,
    ssim_window_size: int = 11,
    ssim_sigma: float = 1.5,
) -> dict[str, float]:
    """Evaluate model on the validation DataLoader."""
    model.eval()
    totals = {"total_loss": 0.0, "recon_loss": 0.0, "mask_loss": 0.0, "psnr": 0.0, "ssim": 0.0, "mae": 0.0, "mse": 0.0}
    count = 0

    with torch.no_grad():
        for batch in val_loader:
            hazy = batch["hazy"].to(device, non_blocking=True)
            clear = batch["clear"].to(device, non_blocking=True)
            m_gt = compute_ground_truth_attention_map(hazy, clear, epsilon=mgt_epsilon)

            output = model(hazy)
            losses = criterion(output.dehazed, clear, output.attention_map, m_gt, epoch=epoch)
            metrics = evaluate_metrics(
                output.dehazed,
                clear,
                window_size=ssim_window_size,
                sigma=ssim_sigma,
            )

            bs = hazy.shape[0]
            totals["total_loss"] += float(losses["total_loss"].item()) * bs
            totals["recon_loss"] += float(losses["recon_loss"].item()) * bs
            totals["mask_loss"] += float(losses["mask_loss"].item()) * bs
            for k, v in metrics.items():
                totals[k] += v * bs
            count += bs

    if count == 0:
        return totals
    return {k: v / count for k, v in totals.items()}


def train(
    config: dict[str, Any],
    resume_path: str | Path | None = None,
    max_epochs_override: int | None = None,
) -> dict[str, Any]:
    """Run full training loop with gradient accumulation, AMP, validation, and checkpointing."""
    set_seed(config.get("seed", 42))
    device = resolve_device(config.get("device", "auto"))

    train_cfg = config["training"]
    model_cfg = config["model"]
    eval_cfg = config.get("evaluation", {})

    protocol = resolve_protocol(config)
    ckpt_dir = ensure_dir(train_cfg.get("checkpoint_dir", "checkpoints"))
    log_dir = ensure_dir(train_cfg.get("log_dir", "logs"))

    train_loader, val_loader, dataset_counts = build_dataloaders(config)
    resolved_to_save = dict(config)
    resolved_to_save["protocol"] = protocol
    resolved_to_save["dataset_counts"] = dataset_counts
    save_config(resolved_to_save, log_dir / "resolved_config.json")

    model = AMGNRUNet.from_config(model_cfg).to(device)
    loss_cfg = train_cfg["loss"]
    criterion = AMGNRUNetLoss(
        lambda_mask=loss_cfg.get("lambda_mask", 0.2),
        mask_warmup_epochs=loss_cfg.get("mask_warmup_epochs", 0),
        mask_warmup_start_weight=loss_cfg.get("mask_warmup_start_weight", 0.0),
        smooth_l1_beta=loss_cfg.get("smooth_l1_beta", 1.0),
    )

    optimizer, scheduler = build_optimizer_and_scheduler(model, train_cfg)
    use_amp = bool(train_cfg.get("amp", True) and device.type == "cuda")
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    start_epoch = 0
    best_metrics = {"psnr": 0.0, "ssim": 0.0}
    if resume_path is not None:
        ckpt = load_checkpoint(
            resume_path,
            model=model,
            optimizer=optimizer,
            scheduler=scheduler,
            scaler=scaler if use_amp else None,
            map_location=device,
            restore_rng=True,
        )
        start_epoch = int(ckpt.get("epoch", 0)) + 1
        best_metrics = ckpt.get("best_metrics", best_metrics)

    total_epochs = max_epochs_override if max_epochs_override is not None else int(train_cfg.get("epochs", 300))
    grad_accum_steps = int(train_cfg.get("gradient_accumulation_steps", 1))
    grad_clip_norm = train_cfg.get("grad_clip_norm")
    mgt_epsilon = float(model_cfg.get("mgt_epsilon", 1e-6))

    history_path = log_dir / "training_history.jsonl"

    for epoch in range(start_epoch, total_epochs):
        model.train()
        epoch_start = time.perf_counter()
        running = {"total_loss": 0.0, "recon_loss": 0.0, "mask_loss": 0.0}
        samples_seen = 0

        total_steps = len(train_loader)
        optimizer.zero_grad(set_to_none=True)
        pbar = tqdm(enumerate(train_loader), total=total_steps, desc=f"Epoch {epoch + 1}/{total_epochs}")
        for step, batch in pbar:
            hazy = batch["hazy"].to(device, non_blocking=True)
            clear = batch["clear"].to(device, non_blocking=True)
            m_gt = compute_ground_truth_attention_map(hazy, clear, epsilon=mgt_epsilon)

            actual_group_steps = get_accumulation_group_size(step, total_steps, grad_accum_steps)
            with torch.amp.autocast("cuda", enabled=use_amp):
                output = model(hazy, gt_attention_map=m_gt)
                losses = criterion(output.dehazed, clear, output.attention_map, m_gt, epoch=epoch)
                scaled_loss = losses["total_loss"] / actual_group_steps

            scaler.scale(scaled_loss).backward()

            is_update_step = ((step + 1) % grad_accum_steps == 0) or ((step + 1) == total_steps)
            if is_update_step:
                if grad_clip_norm is not None:
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), float(grad_clip_norm))
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)

            bs = hazy.shape[0]
            running["total_loss"] += float(losses["total_loss"].item()) * bs
            running["recon_loss"] += float(losses["recon_loss"].item()) * bs
            running["mask_loss"] += float(losses["mask_loss"].item()) * bs
            samples_seen += bs

            if (step + 1) % int(train_cfg.get("log_every_n_steps", 50)) == 0:
                pbar.set_postfix(
                    loss=f"{running['total_loss'] / samples_seen:.4f}",
                    l1=f"{running['recon_loss'] / samples_seen:.4f}",
                    mask=f"{running['mask_loss'] / samples_seen:.4f}",
                )

        scheduler.step()
        train_stats = {k: v / max(1, samples_seen) for k, v in running.items()}

        val_stats: dict[str, float] = {}
        if val_loader is not None and (epoch + 1) % int(train_cfg.get("val_every_n_epochs", 1)) == 0:
            val_stats = validate_epoch(
                model=model,
                val_loader=val_loader,
                criterion=criterion,
                device=device,
                epoch=epoch,
                mgt_epsilon=mgt_epsilon,
                ssim_window_size=eval_cfg.get("ssim_window_size", 11),
                ssim_sigma=eval_cfg.get("ssim_sigma", 1.5),
            )
            if val_stats["psnr"] > best_metrics["psnr"]:
                best_metrics["psnr"] = val_stats["psnr"]
                save_checkpoint(
                    ckpt_dir / "best_psnr.pt",
                    model=model,
                    optimizer=optimizer,
                    scheduler=scheduler,
                    scaler=scaler if use_amp else None,
                    epoch=epoch,
                    best_metrics=best_metrics,
                    config=config,
                )
            if val_stats["ssim"] > best_metrics["ssim"]:
                best_metrics["ssim"] = val_stats["ssim"]
                save_checkpoint(
                    ckpt_dir / "best_ssim.pt",
                    model=model,
                    optimizer=optimizer,
                    scheduler=scheduler,
                    scaler=scaler if use_amp else None,
                    epoch=epoch,
                    best_metrics=best_metrics,
                    config=config,
                )

        save_checkpoint(
            ckpt_dir / "latest.pt",
            model=model,
            optimizer=optimizer,
            scheduler=scheduler,
            scaler=scaler if use_amp else None,
            epoch=epoch,
            best_metrics=best_metrics,
            config=config,
        )

        if (epoch + 1) % int(train_cfg.get("save_every_n_epochs", 10)) == 0:
            save_checkpoint(
                ckpt_dir / f"epoch_{epoch + 1:03d}.pt",
                model=model,
                optimizer=optimizer,
                scheduler=scheduler,
                scaler=scaler if use_amp else None,
                epoch=epoch,
                best_metrics=best_metrics,
                config=config,
            )

        record = {
            "epoch": epoch + 1,
            "protocol": protocol,
            "lr": optimizer.param_groups[0]["lr"],
            "elapsed_sec": time.perf_counter() - epoch_start,
            "train": train_stats,
            "val": val_stats,
            "best": best_metrics,
        }
        with history_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(record) + "\n")

    return best_metrics
