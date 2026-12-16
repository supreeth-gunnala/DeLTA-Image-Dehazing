# System Design — DeLTA Image Dehazing

DeLTA is organized into decoupled packages under `src/`:
- `datasets/`: Paired loading (`PairedDehazingDataset`), synchronized augmentations (`PairedAugmentationPipeline`), and multi-dataset registry (`DatasetRegistry`).
- `models/`: `UNet`, `CA_UNet`, `MCGA_Net` (with 5 ablation switches), and `build_model` factory.
- `losses/`: `CombinedDehazingLoss` + experimental presets A–E (`ConfigurableDehazingLoss`).
- `metrics/`: Pure-PyTorch image metrics (`PSNR`, `SSIM`, `MS-SSIM`, `MAE`, `MSE`, `GradMagDiff`, `EdgePreservation`) and hook-based `profile_model`.
- `training/`: `Trainer` with gradient accumulation, clipping, CUDA AMP, warmup/cosine/`ReduceLROnPlateau`, SSIM/PSNR/periodic checkpointing, and compatibility validation.
- `evaluation/`: `Evaluator`, 3-column & 6-panel qualitative figures, and text/Markdown reports.
- `robustness/`, `inference/`, `interpretability/`, `experiments/`, and `app/`.
