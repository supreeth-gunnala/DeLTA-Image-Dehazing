# Haze1k Lambda 0.5 — Training Report

## Experiment configuration
- Dataset: Haze1k (from experiment context; log protocol: `shared_split`)
- Loss weight (lambda): 0.5
- Completed epochs: 300/300
- Training log: `lambda_0.5.jsonl` (provided separately; not embedded in this report)

## Best validation metrics
| Metric | Value | Epoch |
|---|---:|---:|
| PSNR | 25.515920 dB | 160 |
| SSIM | 0.953367 | 160 |

The best PSNR and best SSIM were reached at different epochs; they are reported independently.

## Validation metrics at best-PSNR epoch
- PSNR: 25.515920 dB
- SSIM: 0.953367

## Validation metrics at best-SSIM epoch
- SSIM: 0.953367
- PSNR: 25.515920 dB

## Final epoch (300)
- Validation PSNR: 25.216577 dB
- Validation SSIM: 0.952341
- Training total loss: 0.025849

## Runtime
- Sum of per-epoch `elapsed_sec` values: approximately 4.13 hours.

## Notes
- Values above are extracted from the supplied JSONL training log.
- These are validation metrics. No test-set evaluation metrics are present in this log.
- The log reports the `shared_split` protocol. Additional dataset split details and hardware are not specified in this log.
