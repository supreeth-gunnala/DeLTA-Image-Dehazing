# Haze1k Lambda 0.0 ablation — Training Report

## Experiment status
- Dataset: Haze1k
- Status: Training reported complete; exact epoch count/log artifact should be confirmed from the run directory.

## Our reproduction results
Best validation PSNR approximately 25.6110 dB and SSIM approximately 0.9545, per project notes. Test metrics not verified.

## Verified base-paper comparison (uploaded paper PDF)

**Source:** Jin et al., *AMGN-RUNet: A multi-scale attention guided U-Net for non-homogeneous image dehazing*, Journal of Visual Communication and Image Representation 119 (2026), article 104889, DOI: [10.1016/j.jvcir.2026.104889](https://doi.org/10.1016/j.jvcir.2026.104889).

| Comparison | Published paper | Our experiment |
|---|---|---|
| SateHaze1k lambda ablation | λ = 0.0: 26.68 dB PSNR / 0.972 SSIM (Table 3, p. 8). | Best validation PSNR approximately 25.6110 dB / SSIM approximately 0.9545; test metrics unavailable. |

**Protocol note:** This is the lambda=0.0 ablation. The paper's SateHaze1k test set has 45 pairs; your custom Haze1k shared split differs, so the values are not a like-for-like comparison.

**Published lambda reference (Table 3):** λ0.0 = 26.68 / 0.972; λ0.1 = 27.27 / 0.971; λ0.2 = 28.70 / 0.976; λ0.3 = 27.61 / 0.975; λ0.5 = 27.52 / 0.972. These are SateHaze1k paper results, not Haze1k custom validation results.

## Reporting notes
- Published-paper values are not guessed. Where the exact paper table value is unavailable in the verified project record, this is explicitly stated.
- Validation and test metrics are kept separate.
- Any subset size, incomplete run, unresolved discrepancy, or missing artifact is disclosed above.
- A fair numerical comparison requires the same dataset split, test images, preprocessing, and metric implementation.
