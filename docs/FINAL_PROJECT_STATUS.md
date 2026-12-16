# Final Project Status — DeLTA Image Dehazing

**Environment**: Windows 11, Python 3.11.9 (`C:\Users\user\AppData\Local\Programs\Python\Python311\python.exe`), PyTorch `2.12.0+cpu` (CPU-only).

## Subsystem Status Matrix

| Subsystem | Key Modules / Files | Status | Notes |
| :--- | :--- | :--- | :--- |
| **Dataset Pipeline & Registry** | `src/datasets/dehazing_dataset.py`, `dataset_registry.py`, `scripts/check_datasets.py`, `scripts/audit_all_datasets.py` | **IMPLEMENTED AND VERIFIED** | `RESIDE-6K` (`6000` train / `1000` test), `Haze1k` (`thin`/`moderate`/`thick`) verified; `NH-HAZE` absent and detected cleanly. |
| **Paired Augmentations** | `src/datasets/augmentations/paired_augmentations.py`, `configs/augmentation/default.json` | **IMPLEMENTED AND VERIFIED** | Synchronized geometric/photometric transforms + hazy-only noise/blur; deterministic seed tested. |
| **Models & Ablations** | `src/models/mcga_net.py`, `unet.py`, `ca_unet.py`, `blocks.py`, `model_factory.py` | **IMPLEMENTED AND VERIFIED** | Default `MCGA_Net` (`427,088` params), `UNet` (`963,795`), `CA_UNet` (`970,197`), and 5 ablations verified on even & odd shapes. |
| **Loss Functions** | `src/losses/dehazing_losses.py`, `src/losses/advanced_losses.py` | **IMPLEMENTED AND VERIFIED** | Charbonnier, L1, L2, SSIM, MS-SSIM, Sobel Edge, Gradient, Color, Frequency, Presets A–E verified. `PerceptualLoss` requires local weights. |
| **Training Engine & Checkpoints** | `src/training/trainer.py`, `checkpoint.py`, `scheduler.py`, `optimizer.py`, `logger.py`, `callbacks.py` | **IMPLEMENTED AND VERIFIED** | Synthetic 1-epoch/resume/grad-accum/warmup+cosine/PSNR+SSIM checkpoints verified. Full 100-epoch GPU training not run. |
| **Image & Complexity Metrics** | `src/metrics/image_metrics.py`, `model_complexity.py` | **IMPLEMENTED AND VERIFIED** | Pure-PyTorch MSE, MAE, PSNR, SSIM, MS-SSIM, GradMagDiff, EdgePreservation, hook MACs/FLOPs. CIEDE2000/LPIPS unavailable (`skimage`/`lpips` missing). |
| **Evaluation & Qualitative** | `src/evaluation/evaluator.py`, `visualization.py`, `qualitative.py`, `report_generator.py` | **IMPLEMENTED AND VERIFIED** | Per-image CSV, 3-column comparisons, 6-panel error/heatmap/edge figures, text reports verified on synthetic data. |
| **Robustness Suite** | `src/robustness/corruptions.py`, `runner.py`, `scripts/evaluate_robustness.py` | **IMPLEMENTED AND VERIFIED** | 10 corruption conditions (hazy-only) + CSV/graphs/report verified on synthetic tensors. |
| **Inference Engine** | `src/inference/predictor.py`, `scripts/dehaze_image.py`, `scripts/dehaze_directory.py` | **IMPLEMENTED AND VERIFIED** | Single, directory, original-res, and Hann-blended tiled inference verified. |
| **Model Export** | `scripts/export_model.py` | **PARTIALLY IMPLEMENTED / VERIFIED** | `state_dict` and `TorchScript` verified (`max_diff < 1e-5`); `ONNX` is **BLOCKED BY DEPENDENCY** (`onnx` not installed). |
| **Streamlit Application** | `app/streamlit_app.py`, `app/app_utils.py` | **PARTIALLY IMPLEMENTED / BLOCKED BY DEPENDENCY** | `app_utils` and module imports verified; live UI launch is **BLOCKED BY DEPENDENCY** (`streamlit` not installed). |
| **Interpretability** | `src/interpretability/mcga_internals.py`, `scripts/visualize_mcga_internals.py` | **IMPLEMENTED AND VERIFIED** | Extracts 15 internal maps (cues, encoder, global context, skip gates, residual) with clean hook removal. |
| **Statistics & Experiment Registry** | `src/experiments/statistics.py`, `experiment_registry.py`, `comparison.py`, `experiment_runner.py` | **IMPLEMENTED AND VERIFIED** | Bootstrap CI, paired t-test, Wilcoxon (`scipy`), `PersistentExperimentRegistry`, and `reside6k_split_seed42.json` verified. |
