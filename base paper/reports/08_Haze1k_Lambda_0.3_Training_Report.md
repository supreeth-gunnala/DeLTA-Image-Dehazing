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

## Base-paper vs. reproduction comparison
The paper specifies `lambda = 0.2` in its total-loss equation (L1 reconstruction + 0.2 × SmoothL1 attention-mask loss). This run uses `lambda = 0.3` to test a higher attention-mask loss weight.

| Comparison item | Published paper | This experiment |
|---|---|---|
| Loss weight | 0.2 | 0.3 |
| Haze1k PSNR / SSIM | Exact Haze1k table value not yet verified | Best validation: 25.539146 dB / 0.953855 |
| Evaluation split | Must be verified from paper table | shared_split validation |

**Interpretation:** This is an ablation against the paper's stated default loss weight, not a direct reproduction of its default configuration. A numerical paper-vs-run comparison requires the paper's Haze1k benchmark and an identical evaluation split. The project README records 31.08 dB / 0.977 SSIM for RESIDE-6K; those figures are not comparable to Haze1k validation.

## Limitations
- The JSONL contains validation metrics only; no test-set metrics are recorded.
- Paper Haze1k benchmark value and exact evaluation protocol remain to be verified.
