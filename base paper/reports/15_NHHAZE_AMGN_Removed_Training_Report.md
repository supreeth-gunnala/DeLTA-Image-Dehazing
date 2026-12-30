# NH-HAZE AMGN-removed ablation — Training Report

## Experiment status
- Dataset: NH-HAZE
- Status: Training and test evaluation recorded; test evaluation uses 5 images.

## Our reproduction results
Test mean PSNR: 16.7027 dB; SSIM: 0.5717; MAE: 0.12272; MSE: 0.02512 (n=5).

## Base paper vs. our reproduction
| Item | Base paper | Our reproduction |
|---|---|---|
| Dataset / experiment | NH-HAZE; AMGN-RUNet paper protocol/ablation | NH-HAZE; experiment described above |
| Published result | The paper's AMGN ablation is the conceptual reference; exact NH-HAZE row not verified in the current project record. | Test mean PSNR: 16.7027 dB; SSIM: 0.5717; MAE: 0.12272; MSE: 0.02512 (n=5). |

**Comparison and interpretation:** This ablation removes the AMGN module. The five-image subset supports a local ablation comparison with the other runs evaluated on the same five images, but not an official paper benchmark claim.

## Reporting notes
- Published-paper values are not guessed. Where the exact paper table value is unavailable in the verified project record, this is explicitly stated.
- Validation and test metrics are kept separate.
- Any subset size, incomplete run, unresolved discrepancy, or missing artifact is disclosed above.
- A fair numerical comparison requires the same dataset split, test images, preprocessing, and metric implementation.
