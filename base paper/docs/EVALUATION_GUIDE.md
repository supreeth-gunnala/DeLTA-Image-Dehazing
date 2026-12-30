# Evaluation & Inference Guide

## Metric Definitions

All metrics in `src/base_paper/metrics.py` are computed on **RGB tensors in `[0, 1]`** with `data_range = 1.0` (never mixed with Y-channel/luminance-only metrics):
- **PSNR (dB):** Per-image Mean Squared Error over RGB channels `MSE = mean((I_pred - I_gt)^2)`, `PSNR = 10 * log10(1.0 / MSE)`, averaged across images.
- **SSIM:** 11×11 Gaussian-windowed Structural Similarity (`sigma = 1.5`, `data_range = 1.0`, `C1 = 0.01^2`, `C2 = 0.03^2`) averaged over RGB channels and spatial dimensions.
- **MAE:** Mean Absolute Error (`L1`) on `[0, 1]` RGB.
- **MSE:** Mean Squared Error (`L2`) on `[0, 1]` RGB.

Per-image metrics in `results/metrics/per_image_metrics.csv` and aggregate means in `results/metrics/summary.json` are computed from the exact same `[0, 1]` clamped RGB predictions (`mean_psnr`, `mean_ssim`, `mean_mae`, `mean_mse`). SOTS is kept strictly separate from training and validation.

## Evaluating on Paired Test Sets (e.g., SOTS)

```bash
python scripts/evaluate.py \
  --config configs/amgn_runet_reside6k.json \
  --checkpoint checkpoints/best_psnr.pt
```

You can also override test paths directly:

```bash
python scripts/evaluate.py \
  --checkpoint checkpoints/best_psnr.pt \
  --hazy-dir data/RESIDE-6K/SOTS/hazy \
  --clear-dir data/RESIDE-6K/SOTS/clear \
  --output-dir results
```

Arbitrary image dimensions (including odd heights/widths) are handled automatically via reflect padding and output cropping.

### Generated Outputs
- `results/metrics/per_image_metrics.csv`
- `results/metrics/summary.json`
- `results/images/<pair_id>_dehazed.png`
- `results/visualizations/<pair_id>_comparison.png` (4-panel contact sheet)

## Running Inference Without Ground Truth

```bash
# Single image
python scripts/inference.py \
  --checkpoint checkpoints/best_psnr.pt \
  --input path/to/hazy.png \
  --output-dir results/images \
  --save-attention

# Entire folder
python scripts/inference.py \
  --checkpoint checkpoints/best_psnr.pt \
  --input path/to/hazy_folder \
  --output-dir results/images \
  --save-attention
```
