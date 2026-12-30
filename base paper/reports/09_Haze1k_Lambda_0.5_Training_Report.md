# Haze1k Lambda 0.5 — Training Report

## Experiment configuration
- Dataset: Haze1k
- Protocol: `shared_split`
- Attention-mask loss weight: `lambda = 0.5`
- Completed epochs: 300/300
- Source: supplied `lambda_0.5.jsonl` training log

## Best validation metrics
| Metric | Value | Epoch |
|---|---:|---:|
| PSNR | 25.515920 dB | 160 |
| SSIM | 0.953367 | 160 |

### Metrics at selected epochs
- Best-PSNR / best-SSIM epoch 160: PSNR 25.515920 dB, SSIM 0.953367.
- Final epoch 300: PSNR 25.216577 dB, SSIM 0.952341, training total loss 0.025849.
- Approximate summed runtime: 4.13 hours.

## Base-paper vs. reproduction comparison
The paper specifies `lambda = 0.2` in its total-loss equation (L1 reconstruction + 0.2 × SmoothL1 attention-mask loss). This experiment tests a larger attention-mask loss weight of `0.5`.

| Comparison item | Published paper | This experiment |
|---|---|---|
| Loss weight | 0.2 | 0.5 |
| Haze1k PSNR / SSIM | Exact Haze1k table value not yet verified | Best validation: 25.515920 dB / 0.953367 |
| Evaluation split | Must be verified from paper table | shared_split validation |

**Interpretation:** This is a hyperparameter ablation, not a direct reproduction of the paper's default loss setting. A valid numerical comparison requires the paper's Haze1k result and an identical evaluation split. The project's RESIDE-6K reference (31.08 dB / 0.977 SSIM) is from a different dataset/protocol and is not a valid direct comparator.

## Limitations
- The JSONL contains validation metrics only; no test-set metrics are recorded.
- Paper Haze1k benchmark value and exact evaluation protocol remain to be verified.
