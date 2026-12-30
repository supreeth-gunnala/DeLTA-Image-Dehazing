# Haze1k Lambda 0.2 — Training Report

## Experiment configuration
- Dataset: Haze1k
- Protocol: `shared_split`
- Attention-mask loss weight: `lambda = 0.2` (paper default)
- Completed epochs: 300/300
- Source: supplied `lambda_0.2.jsonl` training log

## Best validation metrics
| Metric | Value | Epoch |
|---|---:|---:|
| PSNR | 25.551164 dB | 293 |
| SSIM | 0.954103 | 224 |

The best PSNR and SSIM occurred at different epochs.

### Metrics at selected epochs
- Best-PSNR epoch 293: PSNR 25.551164 dB, SSIM 0.953965.
- Best-SSIM epoch 224: SSIM 0.954103, PSNR 25.387517 dB.
- Final epoch 300: PSNR 25.413160 dB, SSIM 0.953230, training total loss 0.024962.
- Approximate summed runtime: 4.08 hours.

## Base-paper vs. reproduction comparison
The paper specifies `lambda = 0.2` in its total-loss equation (L1 reconstruction + 0.2 × SmoothL1 attention-mask loss). This experiment uses the same stated loss weight, but that alone does not establish an exact reproduction: model implementation details, dataset preprocessing, training split, and evaluation protocol must also match.

| Comparison item | Published paper | This reproduction |
|---|---|---|
| Loss weight | 0.2 | 0.2 |
| Haze1k PSNR / SSIM | Exact Haze1k table value not yet verified | Best validation: 25.551164 dB / 0.954103 |
| Evaluation split | Must be verified from paper table | shared_split validation |

**Interpretation:** The reported result is our Haze1k validation result. It is not yet a like-for-like numerical comparison with the published paper because the paper's Haze1k table value and exact split have not been verified. The paper's RESIDE-6K reference (31.08 dB / 0.977 SSIM, recorded in the project README) is a different dataset/protocol and must not be used as the comparator here.

## Limitations
- The JSONL contains validation metrics only; no test-set metrics are recorded.
- Matching `lambda` does not prove matching implementation or protocol.
- Paper Haze1k benchmark value remains to be checked against the full paper table.

## Verified base-paper comparison (uploaded paper PDF)

**Source:** Jin et al., *AMGN-RUNet: A multi-scale attention guided U-Net for non-homogeneous image dehazing*, Journal of Visual Communication and Image Representation 119 (2026), article 104889, DOI: [10.1016/j.jvcir.2026.104889](https://doi.org/10.1016/j.jvcir.2026.104889).

| Comparison | Published paper | Our experiment |
|---|---|---|
| SateHaze1k lambda ablation | λ = 0.2: 28.70 dB PSNR / 0.976 SSIM (Table 3, p. 8). | Best validation PSNR 25.551164 dB (epoch 293); best SSIM 0.954103 (epoch 224); validation only. |

**Protocol note:** This uses the paper's default lambda=0.2. Matching the loss weight does not make the custom Haze1k shared_split validation directly comparable with the paper's SateHaze1k 45-image test set.

**Published lambda reference (Table 3):** λ0.0 = 26.68 / 0.972; λ0.1 = 27.27 / 0.971; λ0.2 = 28.70 / 0.976; λ0.3 = 27.61 / 0.975; λ0.5 = 27.52 / 0.972. These are SateHaze1k paper results, not Haze1k custom validation results.

