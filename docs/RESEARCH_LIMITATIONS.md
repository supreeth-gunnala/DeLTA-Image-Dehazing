# Research Limitations — DeLTA Image Dehazing

1. **No Full Training Yet**: Local hardware has CPU-only PyTorch (`2.12.0+cpu`), so 100-epoch training on `5,400` RESIDE-6K pairs has not been run. All performance tables mark untrained models as `NOT TRAINED`.
2. **No Multi-Seed Variance**: Statistical comparisons currently reflect per-image variability; training-seed variability requires multiple GPU runs.
3. **Optional Dependencies**: `streamlit`, `onnx`, `skimage` (CIEDE2000), and `lpips` are not installed in the current environment; their features degrade gracefully without fabricating results.
4. **Haze1k Anomaly**: `data/raw/Haze1k/Haze1k_moderate/train` has `320` input images and `318` target images (`265.png`, `271.png` unmatched).
5. **No Unsupported Claims**: No superiority over `UNet`, `CA_UNet`, or `AMGN-RUNet` is claimed prior to full trained-model evaluation.
