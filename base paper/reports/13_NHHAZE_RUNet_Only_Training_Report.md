# NH-HAZE RUNet-only baseline — Training Report

## Experiment status
- Dataset: NH-HAZE
- Status: Training run and test evaluation recorded; test evaluation uses 5 images.

## Our reproduction results
Test mean PSNR: 17.3006 dB; SSIM: 0.5751; MAE: 0.1113; MSE: 0.02048 (n=5).

## Base paper vs. our reproduction
| Item | Base paper | Our reproduction |
|---|---|---|
| Dataset / experiment | NH-HAZE; AMGN-RUNet paper protocol/ablation | NH-HAZE; experiment described above |
| Published result | The paper includes a RUNet-only baseline on selected datasets; exact NH-HAZE row not verified in the current project record. | Test mean PSNR: 17.3006 dB; SSIM: 0.5751; MAE: 0.1113; MSE: 0.02048 (n=5). |

**Comparison and interpretation:** This is the RUNet-only component baseline, not full AMGN-RUNet. Our five-image evaluation must be matched to the paper's test protocol before numerical comparison.

## Reporting notes
- Published-paper values are not guessed. Where the exact paper table value is unavailable in the verified project record, this is explicitly stated.
- Validation and test metrics are kept separate.
- Any subset size, incomplete run, unresolved discrepancy, or missing artifact is disclosed above.
- A fair numerical comparison requires the same dataset split, test images, preprocessing, and metric implementation.
