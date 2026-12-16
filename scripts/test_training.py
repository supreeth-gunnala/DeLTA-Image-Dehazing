"""End-to-end synthetic CPU smoke test for training, checkpointing, resuming, and evaluation."""

from __future__ import annotations

import csv
from pathlib import Path
import sys
import tempfile

import numpy as np
from PIL import Image
import torch
from torch.utils.data import DataLoader

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.datasets import ImagePair, PairedDehazingDataset, PairedRandomTransform
from src.evaluation import Evaluator
from src.losses import CombinedDehazingLoss
from src.models import MCGA_Net
from src.training import Trainer, build_optimizer, build_scheduler


def _create_synthetic_pairs(root: Path, count: int) -> list[ImagePair]:
    hazy_dir = root / "hazy"
    clear_dir = root / "clear"
    hazy_dir.mkdir(parents=True, exist_ok=True)
    clear_dir.mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(42)
    pairs = []
    for i in range(count):
        clear_arr = rng.integers(30, 225, size=(64, 64, 3), dtype=np.uint8)
        hazy_arr = np.clip(clear_arr.astype(np.float32) * 0.7 + 60.0, 0, 255).astype(np.uint8)
        name = f"sample_{i:02d}.png"
        h_path = hazy_dir / name
        c_path = clear_dir / name
        Image.fromarray(hazy_arr).save(h_path)
        Image.fromarray(clear_arr).save(c_path)
        pairs.append(ImagePair(hazy_path=h_path, clear_path=c_path, pair_id=name))
    return pairs


def main() -> None:
    torch.manual_seed(42)

    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)
        train_pairs = _create_synthetic_pairs(tmp / "data_train", count=4)
        val_pairs = _create_synthetic_pairs(tmp / "data_val", count=2)

        train_ds = PairedDehazingDataset(
            train_pairs,
            paired_transform=PairedRandomTransform(crop_size=64, horizontal_flip_prob=0.5),
        )
        val_ds = PairedDehazingDataset(val_pairs, paired_transform=None)

        train_loader = DataLoader(train_ds, batch_size=2, shuffle=True, num_workers=0)
        val_loader = DataLoader(val_ds, batch_size=2, shuffle=False, num_workers=0)

        config = {
            "seed": 42,
            "device": "cpu",
            "mixed_precision": False,
            "model": {"in_channels": 3, "channels": [24, 40, 64, 96, 128], "cue_channels": 16},
            "optimizer": {"name": "AdamW", "lr": 1e-4, "weight_decay": 1e-5},
            "scheduler": {"name": "ReduceLROnPlateau", "monitor": "val_psnr", "mode": "max", "patience": 2},
            "training": {"epochs": 2, "grad_clip_norm": 1.0, "early_stopping_patience": 15},
            "paths": {
                "best_checkpoint": str(tmp / "checkpoints" / "best_model.pth"),
                "latest_checkpoint": str(tmp / "checkpoints" / "latest_checkpoint.pth"),
                "history_csv": str(tmp / "logs" / "training_history.csv"),
                "graphs_dir": str(tmp / "graphs"),
                "metrics_dir": str(tmp / "metrics"),
                "predictions_dir": str(tmp / "predictions"),
                "evaluation_report": str(tmp / "reports" / "evaluation_summary.txt"),
            },
        }

        # 1. Epoch 1 training + validation + checkpoint saving
        model = MCGA_Net()
        criterion = CombinedDehazingLoss()
        optimizer = build_optimizer(model, config["optimizer"])
        scheduler = build_scheduler(optimizer, config["scheduler"])

        trainer = Trainer(
            model=model,
            criterion=criterion,
            optimizer=optimizer,
            scheduler=scheduler,
            config=config,
            device=torch.device("cpu"),
        )
        summary_ep1 = trainer.fit(train_loader, val_loader, max_epochs=1)
        assert summary_ep1["epoch"] == 1
        assert Path(config["paths"]["latest_checkpoint"]).is_file()
        assert Path(config["paths"]["best_checkpoint"]).is_file()
        print(f"[PASS] Epoch 1 completed: train_loss={summary_ep1['train_loss']:.5f}, val_psnr={summary_ep1['val_psnr']:.3f} dB")

        # 2. Resume from latest_checkpoint.pth and run Epoch 2
        model2 = MCGA_Net()
        opt2 = build_optimizer(model2, config["optimizer"])
        sched2 = build_scheduler(opt2, config["scheduler"])
        trainer2 = Trainer(
            model=model2,
            criterion=CombinedDehazingLoss(),
            optimizer=opt2,
            scheduler=sched2,
            config=config,
            device=torch.device("cpu"),
        )
        next_ep = trainer2.resume_from_checkpoint(config["paths"]["latest_checkpoint"])
        assert next_ep == 2, f"Expected next epoch 2, got {next_ep}"
        summary_ep2 = trainer2.fit(train_loader, val_loader, max_epochs=2)
        assert summary_ep2["epoch"] == 2
        print(f"[PASS] Resumed and completed Epoch 2: train_loss={summary_ep2['train_loss']:.5f}, val_psnr={summary_ep2['val_psnr']:.3f} dB")

        # 3. Verify CSV log and curve images
        with Path(config["paths"]["history_csv"]).open("r", encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
        assert len(rows) == 2, f"Expected 2 CSV rows, got {len(rows)}"
        for curve in ("loss_curve.png", "psnr_curve.png", "ssim_curve.png", "learning_rate_curve.png"):
            assert (Path(config["paths"]["graphs_dir"]) / curve).is_file(), f"Missing {curve}"
        print("[PASS] CSV history (2 epochs) and all 4 curve PNGs verified.")

        # 4. Verify Evaluator + visualization + report generation
        evaluator = Evaluator(
            checkpoint_path=config["paths"]["best_checkpoint"],
            config=config,
            device=torch.device("cpu"),
        )
        eval_res = evaluator.evaluate_dataset(
            dataset_name="Synthetic Test",
            dataset_tag="synthetic_test",
            dataset=val_ds,
            num_visual_samples=2,
        )
        report_path = evaluator.write_report([eval_res])
        assert report_path.is_file()
        assert Path(eval_res["per_image_csv"]).is_file()
        assert len(list(Path(eval_res["predictions_dir"]).glob("*.png"))) == 2
        print(
            f"[PASS] Evaluator verified: pairs={eval_res['num_pairs']}, "
            f"PSNR={eval_res['avg_psnr']:.3f} dB, report={report_path.name}"
        )


if __name__ == "__main__":
    main()
