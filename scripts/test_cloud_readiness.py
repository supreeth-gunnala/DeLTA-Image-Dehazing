"""Automated cloud GPU training readiness tests (Colab, Kaggle, Reproducibility, Resume)."""

from __future__ import annotations

import json
import os
from pathlib import Path
import random
import sys
import tempfile

import numpy as np
from PIL import Image
import torch
from torch.utils.data import DataLoader

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.datasets import ImagePair, PairedDehazingDataset
from src.evaluation import Evaluator
from src.experiments import (
    PersistentExperimentRegistry,
    generate_or_load_reside6k_split_manifest,
    load_experiment_config,
    verify_split_manifest,
)
from src.losses import ConfigurableDehazingLoss
from src.models import build_model
from src.training import Trainer, build_optimizer, build_scheduler
from src.utils import (
    make_dataloader_generator,
    resolve_dataset_root,
    seed_everything,
    seed_worker,
)


def _make_synthetic_pairs(root: Path, count: int = 4) -> list[ImagePair]:
    h_dir = root / "hazy"
    c_dir = root / "clear"
    h_dir.mkdir(parents=True, exist_ok=True)
    c_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(42)
    pairs = []
    for i in range(count):
        c_arr = rng.integers(30, 225, size=(64, 64, 3), dtype=np.uint8)
        h_arr = np.clip(c_arr.astype(np.float32) * 0.7 + 55.0, 0, 255).astype(np.uint8)
        name = f"cloud_{i:02d}.png"
        Image.fromarray(h_arr).save(h_dir / name)
        Image.fromarray(c_arr).save(c_dir / name)
        pairs.append(ImagePair(h_dir / name, c_dir / name, name))
    return pairs


def test_cloud_configs_and_notebook() -> None:
    for fname in ("colab.json", "kaggle.json", "debug_smoke.json", "full_research.json"):
        cfg = load_experiment_config(Path("configs/cloud") / fname)
        model = build_model(cfg["model"]["name"], cfg["model"])
        assert model is not None

    nb_path = Path("notebooks/DeLTA_Colab_Training.ipynb")
    assert nb_path.is_file()
    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    assert "cells" in nb and len(nb["cells"]) >= 5
    print("[PASS] Cloud configs (4) and Colab notebook JSON verified.")


def test_reproducibility() -> None:
    seed_everything(42, deterministic=True)
    seq1 = (random.random(), float(np.random.rand()), float(torch.rand(1).item()))
    seed_everything(42, deterministic=True)
    seq2 = (random.random(), float(np.random.rand()), float(torch.rand(1).item()))
    assert seq1 == seq2, f"Repeated seed_everything(42) differed: {seq1} vs {seq2}"

    g1 = make_dataloader_generator(42)
    g2 = make_dataloader_generator(42)
    assert torch.equal(torch.rand(5, generator=g1), torch.rand(5, generator=g2))
    seed_worker(0)
    print("[PASS] Reproducibility (Python/NumPy/PyTorch/DataLoader generator) verified.")


def test_cloud_dataset_resolution_and_manifest() -> None:
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)
        fake_reside = tmp / "drive" / "RESIDE-6K"
        fake_reside.mkdir(parents=True)
        os.environ["DELTA_TEST_RESIDE_ROOT"] = str(fake_reside)
        try:
            resolved = resolve_dataset_root(
                configured_path="/nonexistent/path",
                env_var="DELTA_TEST_RESIDE_ROOT",
                cloud_candidates=("/also/nonexistent",),
            )
            assert resolved == fake_reside
        finally:
            del os.environ["DELTA_TEST_RESIDE_ROOT"]

        m_path = tmp / "split.json"
        generate_or_load_reside6k_split_manifest("RESIDE-6K", m_path, val_ratio=0.1, seed=42)
        check = verify_split_manifest(m_path, "RESIDE-6K")
        assert check["train_count"] == 5400 and check["val_count"] == 600 and check["test_count"] == 1000
    print("[PASS] Cloud dataset path resolution & split manifest verified.")


def test_interrupted_training_resume_and_isolation() -> None:
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)
        pairs = _make_synthetic_pairs(tmp / "data", count=4)
        ds = PairedDehazingDataset(pairs)
        loader = DataLoader(ds, batch_size=2, shuffle=False, generator=make_dataloader_generator(42))

        cfg = load_experiment_config("configs/cloud/debug_smoke.json")
        cfg["device"] = "cpu"
        cfg["mixed_precision"] = False
        cfg["paths"] = {
            "checkpoints_dir": str(tmp / "ckpt"),
            "best_checkpoint": str(tmp / "ckpt" / "best_model.pth"),
            "best_ssim_checkpoint": str(tmp / "ckpt" / "best_model_ssim.pth"),
            "latest_checkpoint": str(tmp / "ckpt" / "latest_checkpoint.pth"),
            "history_csv": str(tmp / "logs" / "history.csv"),
            "graphs_dir": str(tmp / "graphs"),
            "metrics_dir": str(tmp / "metrics"),
            "predictions_dir": str(tmp / "preds"),
            "evaluation_report": str(tmp / "reports" / "eval.txt"),
        }

        # Epoch 1 (simulate interruption after epoch 1)
        m1 = build_model(cfg["model"]["name"], cfg["model"])
        opt1 = build_optimizer(m1, cfg["optimizer"])
        sched1 = build_scheduler(opt1, cfg["scheduler"], total_epochs=2)
        t1 = Trainer(m1, ConfigurableDehazingLoss.from_preset("C_charbonnier_ssim_edge"), opt1, sched1, cfg, torch.device("cpu"))
        s1 = t1.fit(loader, loader, max_epochs=1)
        assert s1["epoch"] == 1

        # Resume at Epoch 2
        m2 = build_model(cfg["model"]["name"], cfg["model"])
        opt2 = build_optimizer(m2, cfg["optimizer"])
        sched2 = build_scheduler(opt2, cfg["scheduler"], total_epochs=2)
        t2 = Trainer(m2, ConfigurableDehazingLoss.from_preset("C_charbonnier_ssim_edge"), opt2, sched2, cfg, torch.device("cpu"))
        next_ep = t2.resume_from_checkpoint(cfg["paths"]["latest_checkpoint"])
        assert next_ep == 2
        s2 = t2.fit(loader, loader, max_epochs=2)
        assert s2["epoch"] == 2

        # Evaluation & Registry isolation
        ev = Evaluator(cfg["paths"]["best_checkpoint"], cfg, device=torch.device("cpu"))
        res = ev.evaluate_dataset("Cloud Smoke", "cloud_smoke", ds, num_visual_samples=1)
        assert res["num_pairs"] == 4

        reg = PersistentExperimentRegistry(tmp / "registry.json")
        reg.register_run("cloud_smoke_1", "configs/cloud/debug_smoke.json", status="completed", checkpoint_path=cfg["paths"]["best_checkpoint"])
    print(f"[PASS] Interrupted training resume, evaluation, and registry isolation verified (CUDA available={torch.cuda.is_available()}).")


def main() -> None:
    test_cloud_configs_and_notebook()
    test_reproducibility()
    test_cloud_dataset_resolution_and_manifest()
    test_interrupted_training_resume_and_isolation()
    print("\nALL CLOUD READINESS TESTS PASSED.")


if __name__ == "__main__":
    main()
