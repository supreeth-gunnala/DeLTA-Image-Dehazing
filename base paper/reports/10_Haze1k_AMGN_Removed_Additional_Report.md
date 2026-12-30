# Haze1k AMGN-removed — additional tracker entry — Training Report

## Experiment status
- Dataset: Haze1k
- Status: Resolved as the same completed AMGN-removed run documented in report 04; this is not a separate independent experiment.

## Our reproduction results
Same run as report 04: test PSNR 21.7657388 dB / SSIM 0.8756052 on 135 test images using checkpoint epoch 152. See report 04 for the full MAE/MSE summary.

## Verified base-paper comparison (uploaded paper PDF)

**Source:** Jin et al., *AMGN-RUNet: A multi-scale attention guided U-Net for non-homogeneous image dehazing*, Journal of Visual Communication and Image Representation 119 (2026), article 104889, DOI: [10.1016/j.jvcir.2026.104889](https://doi.org/10.1016/j.jvcir.2026.104889).

| Comparison | Published paper | Our experiment |
|---|---|---|
| Dataset / model variant | SateHaze1k — RUNet + MSConv without AMGN: 27.39 dB / 0.973 (Table 2). | Same completed run as report 04: test PSNR 21.7657388 dB / SSIM 0.8756052; 135 images; checkpoint epoch 152. |

**Protocol note:** This tracker entry is the same run as report 04, not an independent run. The 135-image custom test set differs from the paper's 45-image SateHaze1k test set, so this is not a controlled numerical comparison.

**Other published reference values:** Table 1 (p. 5): NH-HAZE 19.08 / 0.753; RESIDE-6K 31.08 / 0.977; SateHaze1k 28.70 / 0.976; ITDF 36.42 / 0.955. Table 2 (p. 8): SateHaze1k RUNet-only 26.02 / 0.970, RUNet+AMGN without MSConv 26.86 / 0.971, RUNet+MSConv without AMGN 27.39 / 0.973; NH-HAZE corresponding values 17.34 / 0.722, 17.91 / 0.738, 18.45 / 0.741. Table 3 (p. 8): lambda 0.0 = 26.68 / 0.972; 0.1 = 27.27 / 0.971; 0.2 = 28.70 / 0.976; 0.3 = 27.61 / 0.975; 0.5 = 27.52 / 0.972.

## Reporting notes
- Published-paper values are not guessed. Where the exact paper table value is unavailable in the verified project record, this is explicitly stated.
- Validation and test metrics are kept separate.
- Any subset size, incomplete run, unresolved discrepancy, or missing artifact is disclosed above.
- A fair numerical comparison requires the same dataset split, test images, preprocessing, and metric implementation.
