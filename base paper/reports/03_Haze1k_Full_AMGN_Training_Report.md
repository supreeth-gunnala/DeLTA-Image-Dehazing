# Haze1k Full AMGN-RUNet — Training Report

## Experiment status
- Dataset: Haze1k
- Status: Training completed — 300/300 epochs (completion confirmed by the user on 2026-12-30). The newly uploaded file was a dataset image listing, not a training log.

## Our reproduction results
Best validation PSNR recorded in the available run history: 24.750634 dB; best validation SSIM: 0.915724. Training is confirmed complete at 300/300 epochs; final test metrics and final-epoch metrics are not yet verified.

## Basepaper results

**Source:** Jin et al., *AMGN-RUNet: A multi-scale attention guided U-Net for non-homogeneous image dehazing*, Journal of Visual Communication and Image Representation 119 (2026), article 104889, DOI: [10.1016/j.jvcir.2026.104889](https://doi.org/10.1016/j.jvcir.2026.104889).

| Comparison | Published paper | Our experiment |
|---|---|---|
| Dataset / model variant | SateHaze1k — Complete AMGN-RUNet: 28.70 dB / 0.976 (Table 1). | Best validation PSNR 24.750634 dB / SSIM 0.915724; training completed 300/300 epochs (user-confirmed); final test metrics unavailable. |

**Protocol note:** Your custom Haze1k split differs from the paper's SateHaze1k protocol (paper: 1,000 train / 45 test). Current validation metrics must not be subtracted from paper test metrics.

**Other published reference values from the paper:** Table 1 (p. 5): NH-HAZE 19.08 / 0.753; RESIDE-6K 31.08 / 0.977; SateHaze1k 28.70 / 0.976; ITDF 36.42 / 0.955. Table 2 (p. 8): SateHaze1k RUNet-only 26.02 / 0.970, RUNet+AMGN without MSConv 26.86 / 0.971, RUNet+MSConv without AMGN 27.39 / 0.973; NH-HAZE corresponding values 17.34 / 0.722, 17.91 / 0.738, 18.45 / 0.741. Table 3 (p. 8), SateHaze1k lambda results: 0.0 = 26.68 / 0.972; 0.1 = 27.27 / 0.971; 0.2 = 28.70 / 0.976; 0.3 = 27.61 / 0.975; 0.5 = 27.52 / 0.972.

## Reporting notes
- Published-paper values are not guessed. Where the exact paper table value is unavailable in the verified project record, this is explicitly stated.
- Validation and test metrics are kept separate.
- Any subset size, incomplete run, unresolved discrepancy, or missing artifact is disclosed above.
- A fair numerical comparison requires the same dataset split, test images, preprocessing, and metric implementation.
