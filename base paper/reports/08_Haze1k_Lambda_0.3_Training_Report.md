# Haze1k Lambda 0.3 — Training Report

## Experiment configuration
- Dataset: Haze1k
- Protocol: `shared_split`
- Attention-mask loss weight: `lambda = 0.3`
- Completed epochs: 300/300
- Source: supplied `lambda_0.3.jsonl` training log

## Best validation metrics
| Metric | Value | Epoch |
|---|---:|---:|
| PSNR | 25.539146 dB | 251 |
| SSIM | 0.953855 | 168 |

The best PSNR and SSIM occurred at different epochs.

### Metrics at selected epochs
- Best-PSNR epoch 251: PSNR 25.539146 dB, SSIM 0.953797.
- Best-SSIM epoch 168: SSIM 0.953855, PSNR 25.431039 dB.
- Final epoch 300: PSNR 25.343326 dB, SSIM 0.952650, training total loss 0.025212.
- Approximate summed runtime: 4.02 hours.

## Verified base-paper comparison (uploaded paper PDF)

**Source:** Jin et al., *AMGN-RUNet: A multi-scale attention guided U-Net for non-homogeneous image dehazing*, Journal of Visual Communication and Image Representation 119 (2026), article 104889, DOI: [10.1016/j.jvcir.2026.104889](https://doi.org/10.1016/j.jvcir.2026.104889).

| Comparison | Published paper | Our experiment |
|---|---|---|
| SateHaze1k lambda ablation | λ = 0.3: 27.61 dB PSNR / 0.975 SSIM (Table 3, p. 8). | Best validation PSNR 25.539146 dB (epoch 251); best SSIM 0.953855 (epoch 168); validation only. |

**Protocol note:** This is the lambda=0.3 ablation against the paper's default 0.2. Your custom Haze1k shared_split validation differs from the paper's SateHaze1k 45-image test set.

**Published lambda reference (Table 3):** λ0.0 = 26.68 / 0.972; λ0.1 = 27.27 / 0.971; λ0.2 = 28.70 / 0.976; λ0.3 = 27.61 / 0.975; λ0.5 = 27.52 / 0.972. These are SateHaze1k paper results, not Haze1k custom validation results.

## Limitations
- The JSONL contains validation metrics only; no test-set metrics are recorded.
- The published SateHaze1k reference values are included above; custom-split differences are disclosed.
