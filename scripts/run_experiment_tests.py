"""Comprehensive automated CPU test suite for baselines, ablations, splits, and reporting."""

from __future__ import annotations

from pathlib import Path
import sys
import tempfile

import torch

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.experiments import (
    benchmark_experiments,
    generate_comparison_and_ablation_reports,
    generate_or_load_reside6k_split_manifest,
    list_experiment_configs,
    load_experiment_config,
    run_smoke_test,
    verify_split_manifest,
)
from src.models import build_model


def test_models_and_factory() -> None:
    print("\n--- 1. Model Factory & Forward/Backward Tests ---")
    configs = list_experiment_configs()
    assert len(configs) == 8, f"Expected 8 experiment configs, found {len(configs)}"

    # Invalid model factory checks
    for bad_name in ("", "unknown_net"):
        try:
            build_model(bad_name)
            raise AssertionError(f"Expected ValueError for '{bad_name}'")
        except ValueError:
            pass

    for cfg_path in configs:
        cfg = load_experiment_config(cfg_path)
        model = build_model(cfg["model"]["name"], cfg["model"])
        model.train()

        for shape in ((1, 3, 256, 256), (2, 3, 255, 257)):
            x = torch.rand(*shape)
            out = model(x)
            assert out.shape == x.shape, f"{cfg['experiment_name']} shape mismatch: {out.shape} vs {x.shape}"
            assert torch.isfinite(out).all(), f"{cfg['experiment_name']} non-finite output"

        # Backward check
        model.zero_grad()
        x_b = torch.rand(2, 3, 64, 65)
        y_b = torch.rand(2, 3, 64, 65)
        loss = torch.nn.functional.l1_loss(model(x_b), y_b)
        loss.backward()
        grads = [p.grad for p in model.parameters() if p.grad is not None]
        assert len(grads) > 0 and all(torch.isfinite(g).all() for g in grads)
        print(f"[PASS] {cfg['experiment_name']:28s} | shapes (1,3,256,256) & (2,3,255,257) + backward OK")


def test_split_manifest() -> None:
    print("\n--- 2. Deterministic Split Manifest & Leakage Check ---")
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)
        m1_path = tmp / "split1.json"
        m2_path = tmp / "split2.json"
        m1 = generate_or_load_reside6k_split_manifest("RESIDE-6K", m1_path, val_ratio=0.1, seed=42)
        m2 = generate_or_load_reside6k_split_manifest("RESIDE-6K", m2_path, val_ratio=0.1, seed=42)
        assert m1["train_ids"] == m2["train_ids"] and m1["val_ids"] == m2["val_ids"], "Split not reproducible!"
        check = verify_split_manifest(m1_path, "RESIDE-6K")
        assert check["train_count"] == 5400 and check["val_count"] == 600 and check["test_count"] == 1000
        assert check["train_val_overlap"] == 0 and check["train_test_overlap"] == 0 and check["val_test_overlap"] == 0
        print(f"[PASS] Split manifest verified: {check}")


def test_smoke_all_experiments() -> None:
    print("\n--- 3. Synthetic 1-Epoch Smoke Tests + Checkpoint Reload + 2-Step Grad Flow ---")
    for cfg_path in list_experiment_configs():
        cfg = load_experiment_config(cfg_path)
        res = run_smoke_test(cfg)
        assert res["checkpoint_reloaded"]
        assert res["step2_all_params_receiving_grad"]
        print(
            f"[PASS] {res['experiment_name']:28s} | params={res['trainable_params']:>7,} | "
            f"train_loss={res['smoke_train_loss']:.5f} | val_psnr={res['smoke_val_psnr']:.2f} dB"
        )


def test_benchmark_and_reporting_in_temp() -> None:
    print("\n--- 4. Complexity Benchmarking, CSV & Markdown Reports (Temp Dir) ---")
    configs = list_experiment_configs()
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)
        rows = benchmark_experiments(configs, output_dir=tmp, device_pref="cpu", warmup_runs=1, timed_runs=2)
        assert (tmp / "model_complexity_comparison.csv").is_file()
        paths = generate_comparison_and_ablation_reports(configs, output_dir=tmp, complexity_rows=rows)
        for p in paths.values():
            assert p.is_file(), f"Missing generated report file: {p}"
        print(f"[PASS] Generated complexity CSV, comparison CSVs, and Markdown reports in temp dir.")


def main() -> None:
    test_models_and_factory()
    test_split_manifest()
    test_smoke_all_experiments()
    test_benchmark_and_reporting_in_temp()
    print("\nALL EXPERIMENT FRAMEWORK TESTS PASSED.")


if __name__ == "__main__":
    main()
