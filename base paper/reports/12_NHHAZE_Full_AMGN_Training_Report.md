# NH-HAZE Full AMGN-RUNet — Training Report

## Experiment status
- Dataset: NH-HAZE
- Status: Training run and test evaluation recorded; test evaluation uses 5 images.

## Our reproduction results
Test mean PSNR: 17.1912 dB; SSIM: 0.5912; MAE: 0.1102; MSE: 0.02078 (n=5).

## Base paper vs. our reproduction
| Item | Base paper | Our reproduction |
|---|---|---|
| Dataset / experiment | NH-HAZE; AMGN-RUNet paper protocol/ablation | NH-HAZE; experiment described above |
| Published result | Exact published NH-HAZE AMGN-RUNet benchmark value is not verified in the current project record. | Test mean PSNR: 17.1912 dB; SSIM: 0.5912; MAE: 0.1102; MSE: 0.02078 (n=5). |

**Comparison and interpretation:** Our 5-image test subset is not automatically comparable with the paper's official NH-HAZE evaluation. Confirm identical images, preprocessing, and metric aggregation before claiming a reproduction gap.

## Reporting notes
- Published-paper values are not guessed. Where the exact paper table value is unavailable in the verified project record, this is explicitly stated.
- Validation and test metrics are kept separate.
- Any subset size, incomplete run, unresolved discrepancy, or missing artifact is disclosed above.
- A fair numerical comparison requires the same dataset split, test images, preprocessing, and metric implementation.
