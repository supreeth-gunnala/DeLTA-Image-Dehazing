# Haze1k Lambda 0.2 — Training Report

## Experiment configuration
- Dataset: Haze1k (from experiment context; log protocol: `shared_split`)
- Loss weight (lambda): 0.2
- Completed epochs: 300/300
- Training log: `lambda_0.2.jsonl` (provided separately; not embedded in this report)

## Best validation metrics
| Metric | Value | Epoch |
|---|---:|---:|
| PSNR | 25.551164 dB | 293 |
| SSIM | 0.954103 | 224 |

The best PSNR and best SSIM were reached at different epochs; they are reported independently.

## Validation metrics at best-PSNR epoch
- PSNR: 25.551164 dB
- SSIM: 0.953965

## Validation metrics at best-SSIM epoch
- SSIM: 0.954103
- PSNR: 25.387517 dB

## Final epoch (300)
- Validation PSNR: 25.413160 dB
- Validation SSIM: 0.953230
- Training total loss: 0.024962

## Runtime
- Sum of per-epoch `elapsed_sec` values: approximately 4.08 hours.

## Notes
- Values above are extracted from the supplied JSONL training log.
- These are validation metrics. No test-set evaluation metrics are present in this log.
- The log reports the `shared_split` protocol. Additional dataset split details and hardware are not specified in this log.
