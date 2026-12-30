# Haze1k Lambda 0.0 ablation — Training Report

## Experiment status
- Dataset: Haze1k
- Status: Training reported complete; exact epoch count/log artifact should be confirmed from the run directory.

## Our reproduction results
Best validation PSNR approximately 25.6110 dB and SSIM approximately 0.9545, per project notes. Test metrics not verified.

## Base paper vs. our reproduction
| Item | Base paper | Our reproduction |
|---|---|---|
| Dataset / experiment | Haze1k; AMGN-RUNet paper protocol/ablation | Haze1k; experiment described above |
| Published result | The paper's default loss uses lambda=0.2. It does not provide a verified lambda=0.0 value in the current project record. | Best validation PSNR approximately 25.6110 dB and SSIM approximately 0.9545, per project notes. Test metrics not verified. |

**Comparison and interpretation:** Lambda 0.0 removes the attention-mask loss contribution and is an ablation against the paper's stated lambda=0.2 default. A direct numerical benchmark needs the same Haze1k test set and paper's corresponding result.

## Reporting notes
- Published-paper values are not guessed. Where the exact paper table value is unavailable in the verified project record, this is explicitly stated.
- Validation and test metrics are kept separate.
- Any subset size, incomplete run, unresolved discrepancy, or missing artifact is disclosed above.
- A fair numerical comparison requires the same dataset split, test images, preprocessing, and metric implementation.
