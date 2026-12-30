# Haze1k Lambda 0.1 — Training Report

## Experiment configuration
- Dataset: Haze1k
- Protocol: `shared_split`
- Attention-mask loss weight: `lambda = 0.1`
- Completed epochs: 300/300
- Source: supplied `lambda_0.1.jsonl` training log

## Best validation metrics
| Metric | Value | Epoch |
|---|---:|---:|
| PSNR | 25.564315 dB | 251 |
| SSIM | 0.954115 | 224 |

The best PSNR and SSIM occurred at different epochs.

### Metrics at selected epochs
- Best-PSNR epoch 251: PSNR 25.564315 dB, SSIM 0.953705.
- Best-SSIM epoch 224: SSIM 0.954115, PSNR 25.413626 dB.
- Final epoch 300: PSNR 25.332063 dB, SSIM 0.952521, training total loss 0.024595.
- Approximate summed runtime: 4.19 hours.

## Base-paper vs. reproduction comparison
The AMGN-RUNet paper specifies `lambda = 0.2` in its total-loss equation (L1 reconstruction + 0.2 × SmoothL1 attention-mask loss). This experiment deliberately tests `lambda = 0.1`, so it is a hyperparameter ablation rather than a direct reproduction of the paper's default setting.

| Comparison item | Published paper | This experiment |
|---|---|---|
| Loss weight | 0.2 | 0.1 |
| Haze1k PSNR / SSIM | Not stated in the currently verified paper summary | Best validation: 25.564315 dB / 0.954115 |
| Evaluation split | Paper's reported protocol must be checked against the full paper table | shared_split validation |

**Interpretation:** This run's validation metrics cannot be claimed as outperforming the paper. A numerical paper-vs-run comparison requires the paper's Haze1k table value and an identical evaluation split. The paper's RESIDE-6K reference (31.08 dB / 0.977 SSIM, as recorded in the project README) is a different dataset/protocol and is not a valid direct comparator for this Haze1k result.

## Limitations
- The JSONL contains validation metrics only; no test-set metrics are recorded.
- The paper's exact Haze1k benchmark value has not yet been verified from its results table.
- Do not compare this Haze1k validation result directly with RESIDE-6K/SOTS paper metrics.
