# Haze1k Full AMGN-RUNet — Training Report

## Experiment status
- Dataset: Haze1k
- Status: Latest recorded progress: epoch 245/300; training was resumed and should not be treated as complete without a newer log.

## Our reproduction results
Best validation PSNR recorded: 24.750634 dB; best validation SSIM recorded: 0.915724. Final test metrics not verified.

## Base paper vs. our reproduction
| Item | Base paper | Our reproduction |
|---|---|---|
| Dataset / experiment | Haze1k; AMGN-RUNet paper protocol/ablation | Haze1k; experiment described above |
| Published result | Exact published Haze1k full-model table values are not verified in the available project record. | Best validation PSNR recorded: 24.750634 dB; best validation SSIM recorded: 0.915724. Final test metrics not verified. |

**Comparison and interpretation:** The current values are validation metrics from our run. A direct paper comparison requires the paper's Haze1k test row and identical test protocol. Do not compare these validation values against paper test metrics.

## Reporting notes
- Published-paper values are not guessed. Where the exact paper table value is unavailable in the verified project record, this is explicitly stated.
- Validation and test metrics are kept separate.
- Any subset size, incomplete run, unresolved discrepancy, or missing artifact is disclosed above.
- A fair numerical comparison requires the same dataset split, test images, preprocessing, and metric implementation.
