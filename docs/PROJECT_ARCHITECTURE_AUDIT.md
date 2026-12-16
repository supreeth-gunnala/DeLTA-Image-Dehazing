# Project Architecture Audit — DeLTA Image Dehazing

## 1. Existing Modules & Responsibilities
- `src/datasets/dehazing_dataset.py`: Paired RGB image dataset (`PairedDehazingDataset`), synchronized `PairedRandomTransform`, `RESIDE-6K` and `Haze1k` (`val`/`valid`) pair collection, deterministic splitting.
- `src/models/`:
  - `blocks.py`: `HazeCueExtractor`, `CueEncoder`, `CueGuidedModulation`, `ECABlock`, `MultiScaleResidualBlock`, `StandardResidualBlock`, `GlobalContextBlock`, `GatedDecoderBlock`.
  - `mcga_net.py`: `MCGA_Net` (`427,088` params) with 5 configurable ablation flags.
  - `unet.py` & `ca_unet.py`: Fair 5-level `UNet` (`963,795` params) and `CA_UNet` (`970,197` params) baselines.
  - `model_factory.py`: Unified `build_model(model_name, model_config)` factory.
- `src/losses/dehazing_losses.py`: `CharbonnierLoss`, `SSIMLoss`, `EdgePreservationLoss`, `CombinedDehazingLoss`.
- `src/metrics/`: `image_metrics.py` (MSE, MAE, PSNR, SSIM) and `model_complexity.py` (params, MiB, hook-based MACs/FLOPs, latency, CUDA peak memory).
- `src/training/`: `Trainer`, `build_optimizer` (`AdamW`), `build_scheduler` (`ReduceLROnPlateau`), `save_checkpoint`/`load_checkpoint`, `TrainingLogger` (CSV + Matplotlib), `EarlyStopping`/`BestModelTracker`.
- `src/evaluation/`: `Evaluator`, `save_comparison_image`, `generate_evaluation_report`.
- `src/experiments/`: `experiment_config.py`, `experiment_registry.py`, `ablation.py`, `experiment_runner.py`, `comparison.py`.

## 2. Dependencies Between Modules
`scripts/*` -> `src/experiments` -> (`src/models`, `src/datasets`, `src/losses`, `src/training`, `src/evaluation`, `src/metrics`). No circular imports.

## 3. Missing Functionality (Addressed in This Milestone)
1. Advanced paired augmentation pipeline (`src/datasets/augmentations/`).
2. Extended loss study suite (L1, L2, MS-SSIM, gradient consistency, color consistency, frequency FFT loss, optional perceptual loss).
3. Training enhancements (gradient accumulation, warmup, cosine annealing, SSIM/periodic checkpointing, strict architecture compatibility validation on checkpoint load).
4. Unified dataset registry & audit (`src/datasets/dataset_registry.py`, `scripts/audit_all_datasets.py`).
5. Extended metrics (MS-SSIM, gradient magnitude difference, edge preservation score, optional LPIPS/CIEDE2000).
6. Robustness degradation suite (`src/robustness/`), qualitative error/heatmap grids (`src/evaluation/qualitative.py`), inference engine with tiled blending (`src/inference/`), model export (`scripts/export_model.py`), Streamlit UI (`app/streamlit_app.py`), MCGA-Net internals visualization (`src/interpretability/`), and paired statistical analysis (`src/experiments/statistics.py`).

## 4. Technical Debt & Potential Issues
- `.venv` is empty; system Python `3.11.9` (`torch 2.12.0+cpu`) is the active working interpreter.
- `data/raw/RESIDE-6K` is incomplete (`test/hazy` only, 167 files), whereas project-root `RESIDE-6K/` has the complete `6,000` train + `1,000` test pairs.
- Optional packages (`streamlit`, `onnx`, `skimage`, `lpips`) are not installed; modules using them must degrade gracefully without faking outputs.
