"""Master system test suite for DeLTA Image Dehazing.

Covers module imports, data/augmentations, models/ablations, losses, training,
metrics, evaluation, robustness, tiled inference, export, app helpers,
interpretability, statistics, persistent registry, and a full 16-step
end-to-end synthetic research workflow in temporary directories.
"""

from __future__ import annotations

import importlib
import math
from pathlib import Path
import sys
import tempfile
import traceback
from typing import Dict, List

import numpy as np
from PIL import Image
import torch
from torch.utils.data import DataLoader, TensorDataset

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.app_utils import compute_pair_metrics_from_pil, run_single_image_dehaze
from scripts.export_model import export_model
from src.datasets import ImagePair, PairedDehazingDataset
from src.datasets.augmentations import PairedAugmentationPipeline, build_augmentation_from_config
from src.datasets.dataset_registry import DatasetRegistry
from src.evaluation import Evaluator
from src.evaluation.qualitative import save_detailed_sample_analysis, save_multi_model_comparison_grid
from src.experiments import (
    PersistentExperimentRegistry,
    generate_statistical_report,
    list_experiment_configs,
    load_experiment_config,
    paired_metric_comparison,
    summarize_metric_distribution,
)
from src.inference import DehazingPredictor
from src.interpretability import extract_mcga_internals, save_mcga_internals_figure
from src.losses import (
    LOSS_EXPERIMENTS,
    CharbonnierLoss,
    ColorConsistencyLoss,
    ConfigurableDehazingLoss,
    EdgePreservationLoss,
    FrequencyDomainLoss,
    GradientConsistencyLoss,
    L1ReconstructionLoss,
    L2ReconstructionLoss,
    MSSSIMLoss,
    SSIMLoss,
    is_perceptual_loss_available,
)
from src.metrics import (
    aggregate_metrics,
    compute_all_metrics,
    compute_per_image_metrics_batch,
)
from src.models import MCGA_Net, build_model
from src.robustness import evaluate_robustness
from src.training import Trainer, build_optimizer, build_scheduler, load_checkpoint


def _make_pairs(root: Path, n: int = 4, size: int = 64) -> list[ImagePair]:
    h_dir = root / "hazy"
    c_dir = root / "clear"
    h_dir.mkdir(parents=True, exist_ok=True)
    c_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(42)
    pairs = []
    for i in range(n):
        c_arr = rng.integers(30, 225, size=(size, size, 3), dtype=np.uint8)
        h_arr = np.clip(c_arr.astype(np.float32) * 0.7 + 55.0, 0, 255).astype(np.uint8)
        name = f"img_{i:02d}.png"
        Image.fromarray(h_arr).save(h_dir / name)
        Image.fromarray(c_arr).save(c_dir / name)
        pairs.append(ImagePair(h_dir / name, c_dir / name, name))
    return pairs


def check_optional_dependencies() -> Dict[str, bool]:
    pkgs = ["streamlit", "onnx", "onnxruntime", "skimage", "lpips", "thop", "fvcore", "ptflops"]
    status: Dict[str, bool] = {}
    for pkg in pkgs:
        try:
            importlib.import_module(pkg)
            status[pkg] = True
        except ImportError:
            status[pkg] = False
    return status


def test_imports() -> None:
    modules = [
        "src",
        "src.datasets",
        "src.datasets.dehazing_dataset",
        "src.datasets.dataset_registry",
        "src.datasets.augmentations",
        "src.models",
        "src.models.blocks",
        "src.models.unet",
        "src.models.ca_unet",
        "src.models.mcga_net",
        "src.models.model_factory",
        "src.losses",
        "src.losses.dehazing_losses",
        "src.losses.advanced_losses",
        "src.metrics",
        "src.metrics.image_metrics",
        "src.metrics.model_complexity",
        "src.training",
        "src.training.trainer",
        "src.training.checkpoint",
        "src.evaluation",
        "src.evaluation.evaluator",
        "src.evaluation.qualitative",
        "src.robustness",
        "src.inference",
        "src.interpretability",
        "src.experiments",
        "src.experiments.statistics",
        "app.app_utils",
        "app.streamlit_app",
    ]
    for m in modules:
        importlib.import_module(m)
    print(f"[PASS] Imports: {len(modules)}/{len(modules)} modules resolved without circular errors.")


def test_a_data_and_augmentations() -> None:
    rng = np.random.default_rng(0)
    h = Image.fromarray(rng.integers(0, 255, (128, 128, 3), dtype=np.uint8))
    c = Image.fromarray(rng.integers(0, 255, (128, 128, 3), dtype=np.uint8))
    aug1 = build_augmentation_from_config("configs/augmentation/default.json")
    aug2 = build_augmentation_from_config("configs/augmentation/default.json")
    h1, c1 = aug1(h, c)
    h2, c2 = aug2(h, c)
    assert h1.size == (256, 256) and c1.size == (256, 256)
    assert np.array_equal(np.asarray(h1), np.asarray(h2))
    assert np.array_equal(np.asarray(c1), np.asarray(c2))

    reg = DatasetRegistry()
    specs = reg.list_datasets()
    assert specs["reside6k"].available and not specs["nh_haze"].available
    print("[PASS] Section A: Augmentations & DatasetRegistry")


def test_b_models() -> None:
    for cfg_path in list_experiment_configs():
        cfg = load_experiment_config(cfg_path)
        m = build_model(cfg["model"]["name"], cfg["model"])
        for shape in ((1, 3, 64, 64), (2, 3, 63, 65)):
            x = torch.rand(*shape)
            out = m(x)
            assert out.shape == x.shape and torch.isfinite(out).all()
    print("[PASS] Section B: Models (UNet, CA_UNet, MCGA_Net + 5 ablations)")


def test_c_losses() -> None:
    target = torch.rand(2, 3, 64, 64)
    pred = torch.rand(2, 3, 64, 64, requires_grad=True)
    for fn in (
        CharbonnierLoss(),
        L1ReconstructionLoss(),
        L2ReconstructionLoss(),
        SSIMLoss(),
        MSSSIMLoss(),
        EdgePreservationLoss(),
        GradientConsistencyLoss(),
        ColorConsistencyLoss(),
        FrequencyDomainLoss(),
    ):
        val = fn(pred, target)
        assert torch.isfinite(val)
        val.backward()
        assert pred.grad is not None and torch.isfinite(pred.grad).all()
        pred.grad.zero_()

    for preset in LOSS_EXPERIMENTS:
        c_loss = ConfigurableDehazingLoss.from_preset(preset)
        v, comps = c_loss(pred, target, return_components=True)
        assert torch.isfinite(v) and "total" in comps

    assert not is_perceptual_loss_available(None)
    print("[PASS] Section C: All Losses & Presets A-E")


def test_tiled_inference_and_errors(checkpoint_path: Path, tmp: Path) -> None:
    pred_engine = DehazingPredictor(checkpoint_path, device_pref="cpu")

    # Small image (< tile_size)
    small = torch.rand(1, 3, 64, 64)
    out_small, _ = pred_engine.predict_tensor(small, tile_size=128, tile_overlap=32)
    assert out_small.shape == small.shape and torch.isfinite(out_small).all()

    # Large image (> tile_size, non-multiple) + seam-consistency check vs direct pass
    large = torch.rand(1, 3, 200, 210)
    out_direct, _ = pred_engine.predict_tensor(large, tile_size=None)
    out_tiled, _ = pred_engine.predict_tensor(large, tile_size=128, tile_overlap=32)
    assert out_tiled.shape == large.shape and torch.isfinite(out_tiled).all()
    seam_diff = float((out_tiled - out_direct).abs().max().item())
    assert seam_diff < 0.05, f"Unexpectedly large tiled vs direct difference: {seam_diff}"

    # Missing checkpoint & missing image checks
    for fn in (
        lambda: DehazingPredictor(tmp / "nonexistent.pth"),
        lambda: pred_engine.predict_image_file(tmp / "nonexistent.png"),
    ):
        raised = False
        try:
            fn()
        except FileNotFoundError:
            raised = True
        assert raised
    print(f"[PASS] Tiled Inference & Error Handling (max tiled-vs-direct diff={seam_diff:.5f})")


def test_end_to_end_16_step_workflow() -> None:
    """Phase 11: Complete 16-step synthetic research workflow in a temporary directory."""
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)

        # 1. Create synthetic paired hazy & clear images
        train_pairs = _make_pairs(tmp / "train_data", n=4, size=80)
        val_pairs = _make_pairs(tmp / "val_data", n=2, size=80)

        # 2-3. Load paired dataset & apply training augmentation
        aug = PairedAugmentationPipeline(crop_size=64, horizontal_flip_prob=0.5, seed=42)
        train_ds = PairedDehazingDataset(train_pairs, paired_transform=aug)
        val_ds = PairedDehazingDataset(val_pairs, paired_transform=None)
        train_loader = DataLoader(train_ds, batch_size=2, shuffle=True, num_workers=0)
        val_loader = DataLoader(val_ds, batch_size=2, shuffle=False, num_workers=0)

        # 4-5. Build MCGA-Net & configured loss
        cfg = load_experiment_config("configs/experiments/mcga_net.json")
        cfg["device"] = "cpu"
        cfg["mixed_precision"] = False
        cfg["training"]["epochs"] = 1
        cfg["training"]["gradient_accumulation_steps"] = 2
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

        model = build_model(cfg["model"]["name"], cfg["model"])
        criterion = ConfigurableDehazingLoss.from_preset("C_charbonnier_ssim_edge")
        opt = build_optimizer(model, cfg["optimizer"])
        sched = build_scheduler(opt, cfg["scheduler"], total_epochs=1)

        # 6-8. Train 1 synthetic epoch, validate, save checkpoints
        trainer = Trainer(model, criterion, opt, sched, cfg, torch.device("cpu"))
        trainer.fit(train_loader, val_loader, max_epochs=1)
        ckpt_path = Path(cfg["paths"]["best_checkpoint"])
        assert ckpt_path.is_file()

        # 9. Reload checkpoint
        reloaded = build_model(cfg["model"]["name"], cfg["model"])
        load_checkpoint(ckpt_path, reloaded, expected_model_config=cfg["model"])

        # 10-11. Single-image & directory inference
        predictor = DehazingPredictor(ckpt_path, device_pref="cpu")
        single_res = predictor.predict_image_file(val_pairs[0].hazy_path, tmp / "single_out.png")
        dir_res = predictor.predict_directory(tmp / "val_data" / "hazy", tmp / "dir_out")
        assert single_res["orig_size"] == (80, 80) and len(dir_res) == 2

        # Also run tiled inference & error checks
        test_tiled_inference_and_errors(ckpt_path, tmp)

        # 12. Calculate image metrics
        pred_t = torch.rand(2, 3, 64, 64)
        gt_t = torch.rand(2, 3, 64, 64)
        m_single = compute_all_metrics(pred_t[:1], gt_t[:1])
        m_batch = compute_per_image_metrics_batch(pred_t, gt_t)
        agg = aggregate_metrics(m_batch)
        assert math.isfinite(m_single["psnr"]) and "ms_ssim" in agg

        # 13. Generate qualitative comparisons
        save_detailed_sample_analysis(pred_t[0], pred_t[1], gt_t[0], tmp / "qual_detail.png", pair_id="e2e")
        save_multi_model_comparison_grid(pred_t[0], gt_t[0], {"MCGA-Net": pred_t[1]}, tmp / "qual_grid.png")

        # 14. Robustness evaluation
        rob_rows = evaluate_robustness(
            reloaded,
            DataLoader(TensorDataset(pred_t, gt_t), batch_size=2),
            torch.device("cpu"),
            output_dir=tmp / "rob",
            conditions=("clean", "gaussian_noise", "jpeg_compression"),
        )
        assert len(rob_rows) == 3

        # 15. Generate experiment report
        ev = Evaluator(ckpt_path, cfg, device=torch.device("cpu"))
        ev_res = ev.evaluate_dataset("Synthetic E2E", "syn_e2e", val_ds, num_visual_samples=2)
        rep_path = ev.write_report([ev_res])
        assert rep_path.is_file()

        # 16. Register experiment + export + app helpers + interpretability + statistics
        reg = PersistentExperimentRegistry(tmp / "registry.json")
        reg.register_run("e2e_synthetic", "configs/experiments/mcga_net.json", status="completed", checkpoint_path=ckpt_path)

        exp_rep = export_model(ckpt_path, tmp / "export", formats=("state_dict", "torchscript", "onnx"), input_size=64)
        assert exp_rep["formats"]["state_dict"]["max_diff"] < 1e-6

        app_res = run_single_image_dehaze(Image.open(val_pairs[0].hazy_path), ckpt_path, device_pref="cpu")
        app_m = compute_pair_metrics_from_pil(app_res["restored_image"], Image.open(val_pairs[0].clear_path))
        assert math.isfinite(app_m["psnr"])

        internals = extract_mcga_internals(MCGA_Net(), torch.rand(1, 3, 64, 64))
        save_mcga_internals_figure(torch.rand(1, 3, 64, 64), internals, tmp / "internals.png")

        stat_sum = summarize_metric_distribution([20.1, 21.3, 19.8, 22.0])
        comp = paired_metric_comparison([20.0, 21.0, 19.5, 21.5], [21.0, 22.1, 20.4, 22.8])
        stat_md = generate_statistical_report([{"label": "MCGA vs UNet", "metric": "PSNR", **comp}], tmp / "stats.md")
        assert stat_sum["n"] == 4 and stat_md.is_file()

    print("[PASS] 16-Step End-to-End Synthetic Research Workflow")


def main() -> int:
    opt_deps = check_optional_dependencies()
    missing_opt = [k for k, v in opt_deps.items() if not v]
    print("Optional dependencies missing (skipped cleanly where applicable):", missing_opt)

    tests = [
        ("Imports", test_imports),
        ("Data & Augmentations", test_a_data_and_augmentations),
        ("Models & Ablations", test_b_models),
        ("Losses & Presets", test_c_losses),
        ("16-Step E2E Workflow", test_end_to_end_16_step_workflow),
    ]
    failures: List[str] = []
    for label, fn in tests:
        try:
            fn()
        except Exception:
            failures.append(label)
            traceback.print_exc()

    print("\n========================================")
    if not failures:
        print("MASTER TEST SUITE: ALL CRITICAL SECTIONS PASSED (0 failures)")
        return 0
    print(f"MASTER TEST SUITE: FAILED ({len(failures)} section(s): {failures})")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
