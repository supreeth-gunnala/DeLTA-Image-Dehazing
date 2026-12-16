# Training Protocol — DeLTA Image Dehazing

- **Optimizer**: `AdamW` (`lr=1e-4`, `weight_decay=1e-5`).
- **Schedulers**: `ReduceLROnPlateau` (default, monitoring `val_psnr`), `CosineAnnealingLR`, and optional linear warmup (`WarmupSchedulerWrapper`).
- **Stability**: Gradient clipping (`max_norm=1.0`), optional gradient accumulation, NaN/Inf loss checks, deterministic mode option, CUDA-only AMP.
- **Checkpointing**: Saves `latest_checkpoint.pth`, `best_model.pth` (PSNR), `best_model_ssim.pth` (SSIM), and optional periodic checkpoints with full architecture/ablation metadata for compatibility validation on load.
