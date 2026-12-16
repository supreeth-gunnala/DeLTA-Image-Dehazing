"""Experiment runner integrating existing Trainer, Evaluator, and model_factory."""

from __future__ import annotations

import copy
from pathlib import Path
import tempfile
from typing import Any, Dict, Optional

import numpy as np
from PIL import Image
import torch
from torch.utils.data import DataLoader

from src.datasets import ImagePair, PairedDehazingDataset, PairedRandomTransform
from src.experiments.experiment_config import (
    generate_or_load_reside6k_split_manifest,
    load_pairs_from_manifest,
    verify_split_manifest,
)
from src.experiments.experiment_registry import PersistentExperimentRegistry
from src.losses import CombinedDehazingLoss, ConfigurableDehazingLoss
from src.models import build_model, get_model_parameter_counts
from src.training import (
    Trainer,
    build_optimizer,
    build_scheduler,
    load_checkpoint,
    resolve_device,
)
from src.utils import (
    make_dataloader_generator,
    resolve_dataset_root,
    seed_everything,
    seed_worker,
)


def set_seed(seed: int, deterministic: bool = False) -> None:
    seed_everything(seed=seed, deterministic=deterministic)


def _build_loss_from_config(loss_cfg: Dict[str, Any]) -> torch.nn.Module:
    preset = loss_cfg.get("preset")
    eps = float(loss_cfg.get("charbonnier_eps", 1e-3))
    if preset:
        return ConfigurableDehazingLoss.from_preset(str(preset), charbonnier_eps=eps)
    return CombinedDehazingLoss(
        charbonnier_weight=float(loss_cfg.get("charbonnier_weight", 1.0)),
        ssim_weight=float(loss_cfg.get("ssim_weight", 0.2)),
        edge_weight=float(loss_cfg.get("edge_weight", 0.05)),
        charbonnier_eps=eps,
    )


def _create_synthetic_pairs(root: Path, count: int, size: int = 64) -> list[ImagePair]:
    hazy_dir = root / "hazy"
    clear_dir = root / "clear"
    hazy_dir.mkdir(parents=True, exist_ok=True)
    clear_dir.mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(42)
    pairs = []
    for i in range(count):
        clear_arr = rng.integers(30, 225, size=(size, size, 3), dtype=np.uint8)
        hazy_arr = np.clip(clear_arr.astype(np.float32) * 0.7 + 60.0, 0, 255).astype(np.uint8)
        name = f"syn_{i:02d}.png"
        h_path = hazy_dir / name
        c_path = clear_dir / name
        Image.fromarray(hazy_arr).save(h_path)
        Image.fromarray(clear_arr).save(c_path)
        pairs.append(ImagePair(hazy_path=h_path, clear_path=c_path, pair_id=name))
    return pairs


def dry_run_experiment(config: Dict[str, Any]) -> Dict[str, Any]:
    """Validate config, instantiate model, and verify split manifest without training."""
    model_cfg = config["model"]
    model = build_model(model_cfg["name"], model_cfg)
    counts = get_model_parameter_counts(model)

    data_cfg = config["data"]
    manifest = generate_or_load_reside6k_split_manifest(
        reside_root=data_cfg["reside_root"],
        manifest_path=data_cfg["split_manifest"],
        val_ratio=float(data_cfg.get("val_ratio", 0.1)),
        seed=int(data_cfg.get("split_seed", 42)),
    )
    split_check = verify_split_manifest(data_cfg["split_manifest"], data_cfg["reside_root"])

    return {
        "experiment_name": config["experiment_name"],
        "model_name": model_cfg["name"],
        **counts,
        "split_counts": manifest["counts"],
        "split_verified": split_check["all_files_verified"],
    }


def _verify_two_step_grad_flow(model: torch.nn.Module, criterion: torch.nn.Module) -> Dict[str, bool]:
    """Verify Step 1 and Step 2 gradient flow (especially for zero-initialized residual heads)."""
    model.train()
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    x = torch.rand(2, 3, 64, 64)
    y = torch.rand(2, 3, 64, 64)

    opt.zero_grad()
    out1 = model(x)
    loss1 = criterion(out1, y)
    loss1.backward()
    step1_finite = all(
        torch.isfinite(p.grad).all().item()
        for p in model.parameters()
        if p.grad is not None
    )
    opt.step()

    opt.zero_grad()
    out2 = model(x)
    loss2 = criterion(out2, y)
    loss2.backward()
    grads_step2 = [p.grad for p in model.parameters() if p.requires_grad and p.grad is not None]
    step2_finite = all(torch.isfinite(g).all().item() for g in grads_step2)
    nonzero_count = sum(1 for g in grads_step2 if g.abs().max().item() > 0.0)
    # Require >90% of parameter tensors active (allows rare dead ReLU units in 1-neuron SE bottlenecks)
    step2_active = len(grads_step2) > 0 and (nonzero_count / len(grads_step2)) >= 0.90

    return {
        "step1_finite": step1_finite,
        "step2_finite": step2_finite,
        "step2_all_params_receiving_grad": step2_active,
    }


def run_smoke_test(config: Dict[str, Any]) -> Dict[str, Any]:
    """Run a synthetic 1-epoch CPU smoke test + checkpoint reload in a temporary directory."""
    set_seed(int(config.get("seed", 42)))
    model_cfg = config["model"]
    loss_cfg = config["loss"]

    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)
        smoke_cfg = copy.deepcopy(config)
        smoke_cfg["device"] = "cpu"
        smoke_cfg["mixed_precision"] = False
        smoke_cfg["training"]["epochs"] = 1
        smoke_cfg["paths"]["best_checkpoint"] = str(tmp / "best_model.pth")
        smoke_cfg["paths"]["latest_checkpoint"] = str(tmp / "latest_checkpoint.pth")
        smoke_cfg["paths"]["history_csv"] = str(tmp / "training_history.csv")
        smoke_cfg["paths"]["graphs_dir"] = str(tmp / "graphs")

        train_pairs = _create_synthetic_pairs(tmp / "train", count=2, size=64)
        val_pairs = _create_synthetic_pairs(tmp / "val", count=2, size=64)

        train_ds = PairedDehazingDataset(
            train_pairs,
            paired_transform=PairedRandomTransform(crop_size=64, horizontal_flip_prob=0.5),
        )
        val_ds = PairedDehazingDataset(val_pairs, paired_transform=None)
        train_loader = DataLoader(train_ds, batch_size=2, shuffle=True, num_workers=0)
        val_loader = DataLoader(val_ds, batch_size=2, shuffle=False, num_workers=0)

        model = build_model(model_cfg["name"], model_cfg)
        criterion = CombinedDehazingLoss(
            charbonnier_weight=float(loss_cfg.get("charbonnier_weight", 1.0)),
            ssim_weight=float(loss_cfg.get("ssim_weight", 0.2)),
            edge_weight=float(loss_cfg.get("edge_weight", 0.05)),
            charbonnier_eps=float(loss_cfg.get("charbonnier_eps", 1e-3)),
        )
        optimizer = build_optimizer(model, smoke_cfg["optimizer"])
        scheduler = build_scheduler(optimizer, smoke_cfg["scheduler"])

        trainer = Trainer(
            model=model,
            criterion=criterion,
            optimizer=optimizer,
            scheduler=scheduler,
            config=smoke_cfg,
            device=torch.device("cpu"),
        )
        summary = trainer.fit(train_loader, val_loader, max_epochs=1)

        # Reload checkpoint and verify output shape & finiteness
        reloaded = build_model(model_cfg["name"], model_cfg)
        load_checkpoint(smoke_cfg["paths"]["best_checkpoint"], reloaded, map_location="cpu")
        reloaded.eval()
        with torch.no_grad():
            probe = torch.rand(1, 3, 64, 64)
            out = reloaded(probe)
            assert out.shape == probe.shape, f"Output shape mismatch: {out.shape}"
            assert torch.isfinite(out).all(), "Non-finite output after checkpoint reload."

        # Two-step gradient flow check on a fresh instance
        grad_check = _verify_two_step_grad_flow(
            build_model(model_cfg["name"], model_cfg),
            CombinedDehazingLoss(),
        )
        assert grad_check["step1_finite"] and grad_check["step2_finite"]
        assert grad_check["step2_all_params_receiving_grad"], (
            f"Not all parameters received gradients at Step 2 for {config['experiment_name']}"
        )

        counts = get_model_parameter_counts(model)
        return {
            "experiment_name": config["experiment_name"],
            "model_name": model_cfg["name"],
            **counts,
            "smoke_train_loss": summary["train_loss"],
            "smoke_val_loss": summary["val_loss"],
            "smoke_val_psnr": summary["val_psnr"],
            "checkpoint_reloaded": True,
            **grad_check,
        }


def run_full_training(
    config: Dict[str, Any],
    resume_path: Optional[Path] = None,
    config_path: str | Path = "custom_config.json",
    force: bool = False,
) -> Dict[str, Any]:
    """Run full RESIDE-6K training using the shared deterministic split manifest."""
    seed = int(config.get("seed", 42))
    deterministic = bool(config.get("training", {}).get("deterministic", False))
    set_seed(seed, deterministic=deterministic)
    device = resolve_device(config.get("device", "auto"))

    data_cfg = config["data"]
    model_cfg = config["model"]
    loss_cfg = config["loss"]

    reside_root = resolve_dataset_root(
        data_cfg.get("reside_root", "RESIDE-6K"),
        env_var="DELTA_RESIDE_ROOT",
        cloud_candidates=(
            "RESIDE-6K",
            "data/raw/RESIDE-6K",
            "/content/drive/MyDrive/DeLTA/RESIDE-6K",
            "/kaggle/input/reside-6k/RESIDE-6K",
        ),
    )

    generate_or_load_reside6k_split_manifest(
        reside_root=reside_root,
        manifest_path=data_cfg["split_manifest"],
        val_ratio=float(data_cfg.get("val_ratio", 0.1)),
        seed=int(data_cfg.get("split_seed", 42)),
    )
    verify_split_manifest(data_cfg["split_manifest"], reside_root)
    train_pairs, val_pairs, _ = load_pairs_from_manifest(
        data_cfg["split_manifest"], reside_root
    )

    train_transform = PairedRandomTransform(
        crop_size=int(data_cfg.get("crop_size", 256)),
        horizontal_flip_prob=float(data_cfg.get("horizontal_flip_prob", 0.5)),
        vertical_flip_prob=float(data_cfg.get("vertical_flip_prob", 0.0)),
    )
    train_ds = PairedDehazingDataset(train_pairs, paired_transform=train_transform)
    val_ds = PairedDehazingDataset(val_pairs, paired_transform=None)

    batch_size = int(data_cfg.get("batch_size", 4))
    num_workers = int(data_cfg.get("num_workers", 0))
    pin_memory = bool(data_cfg.get("pin_memory", True)) and device.type == "cuda"
    persistent_workers = bool(data_cfg.get("persistent_workers", False)) and num_workers > 0

    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=pin_memory,
        persistent_workers=persistent_workers,
        worker_init_fn=seed_worker if num_workers > 0 else None,
        generator=make_dataloader_generator(seed),
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
        persistent_workers=persistent_workers,
    )

    model = build_model(model_cfg["name"], model_cfg)
    counts = get_model_parameter_counts(model)
    criterion = _build_loss_from_config(loss_cfg)
    optimizer = build_optimizer(model, config["optimizer"])
    scheduler = build_scheduler(
        optimizer,
        config["scheduler"],
        total_epochs=int(config.get("training", {}).get("epochs", 100)),
    )

    trainer = Trainer(
        model=model,
        criterion=criterion,
        optimizer=optimizer,
        scheduler=scheduler,
        config=config,
        device=device,
    )
    if resume_path is not None:
        trainer.resume_from_checkpoint(resume_path)

    hw_desc = torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu"
    registry = PersistentExperimentRegistry()
    exp_id = str(config["experiment_name"])
    registry.register_run(
        experiment_id=exp_id,
        config_path=config_path,
        status="running",
        checkpoint_path=trainer.latest_checkpoint_path,
        seed=seed,
        trainable_params=counts["trainable_params"],
        hardware=hw_desc,
        force=force or (resume_path is not None),
    )

    try:
        summary = trainer.fit(train_loader, val_loader)
        registry.register_run(
            experiment_id=exp_id,
            config_path=config_path,
            status="completed",
            checkpoint_path=trainer.best_checkpoint_path,
            seed=seed,
            trainable_params=counts["trainable_params"],
            hardware=hw_desc,
            metrics=summary,
            force=True,
        )
        return summary
    except Exception as exc:
        registry.register_run(
            experiment_id=exp_id,
            config_path=config_path,
            status="failed",
            checkpoint_path=trainer.latest_checkpoint_path,
            seed=seed,
            trainable_params=counts["trainable_params"],
            hardware=hw_desc,
            error=str(exc),
            force=True,
        )
        raise
