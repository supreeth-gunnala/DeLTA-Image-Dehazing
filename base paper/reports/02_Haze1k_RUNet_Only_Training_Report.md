# Haze1k RUNet-only baseline — Training Report

## Experiment status
- Dataset: Haze1k
- Status: 300/300 epochs completed (Ganadeep run).

## Our reproduction results
Best validation PSNR: 25.606680 dB (epoch 176). Test PSNR: 24.5113 dB and SSIM: approximately 0.9553, as recorded in project notes; confirm from the saved test summary before publication.

## Verified base-paper comparison (uploaded paper PDF)

**Source:** Jin et al., *AMGN-RUNet: A multi-scale attention guided U-Net for non-homogeneous image dehazing*, Journal of Visual Communication and Image Representation 119 (2026), article 104889, DOI: [10.1016/j.jvcir.2026.104889](https://doi.org/10.1016/j.jvcir.2026.104889).

| Comparison | Published paper | Our experiment |
|---|---|---|
| Dataset / model variant | SateHaze1k — RUNet-only (without AMGN and MSConv): 26.02 dB / 0.970 (Table 2). | Best validation PSNR 25.606680 dB (epoch 176); test PSNR 24.5113 dB / SSIM approximately 0.9553 (project record; confirm saved test summary). |

**Protocol note:** The paper calls this dataset SateHaze1k. Your Haze1k split is 958/105/135, whereas the paper describes 1,000 training and 45 test pairs. These are not like-for-like test results.

**Other published reference values from the paper:** Table 1 (p. 5): NH-HAZE 19.08 / 0.753; RESIDE-6K 31.08 / 0.977; SateHaze1k 28.70 / 0.976; ITDF 36.42 / 0.955. Table 2 (p. 8): SateHaze1k RUNet-only 26.02 / 0.970, RUNet+AMGN without MSConv 26.86 / 0.971, RUNet+MSConv without AMGN 27.39 / 0.973; NH-HAZE corresponding values 17.34 / 0.722, 17.91 / 0.738, 18.45 / 0.741. Table 3 (p. 8), SateHaze1k lambda results: 0.0 = 26.68 / 0.972; 0.1 = 27.27 / 0.971; 0.2 = 28.70 / 0.976; 0.3 = 27.61 / 0.975; 0.5 = 27.52 / 0.972.

## Reporting notes
- Published-paper values are not guessed. Where the exact paper table value is unavailable in the verified project record, this is explicitly stated.
- Validation and test metrics are kept separate.
- Any subset size, incomplete run, unresolved discrepancy, or missing artifact is disclosed above.
- A fair numerical comparison requires the same dataset split, test images, preprocessing, and metric implementation.
