# NH-HAZE StandardConv ablation — Training Report

## Experiment status
- Dataset: NH-HAZE
- Status: Training and test evaluation recorded. Test evaluation uses 5 images; best validation checkpoint recorded at epoch 180.

## Our reproduction results
Test mean PSNR: 18.2080 dB; SSIM: 0.6590; MAE: 0.09924; MSE: 0.01654 (n=5). Best validation PSNR: 16.3211 dB; SSIM: 0.5923 (epoch 180).

## Verified base-paper comparison (uploaded paper PDF)

**Source:** Jin et al., *AMGN-RUNet: A multi-scale attention guided U-Net for non-homogeneous image dehazing*, Journal of Visual Communication and Image Representation 119 (2026), article 104889, DOI: [10.1016/j.jvcir.2026.104889](https://doi.org/10.1016/j.jvcir.2026.104889).

| Comparison | Published paper | Our experiment |
|---|---|---|
| Dataset / model variant | NH-HAZE — Closest paper ablation without MSConv: RUNet + AMGN (w/o MSConv), 17.91 dB / 0.738 (Table 2). | StandardConv test mean: 18.2080 dB / 0.6590; MAE 0.09924; MSE 0.01654; n=5. Best validation PSNR 16.3211 / SSIM 0.5923 at epoch 180. |

**Protocol note:** The paper's w/o MSConv variant is not guaranteed to be identical to this StandardConv implementation. Compare architecture definitions before claiming an exact ablation match.

**Other published reference values:** Table 1 (p. 5): NH-HAZE 19.08 / 0.753; RESIDE-6K 31.08 / 0.977; SateHaze1k 28.70 / 0.976; ITDF 36.42 / 0.955. Table 2 (p. 8): SateHaze1k RUNet-only 26.02 / 0.970, RUNet+AMGN w/o MSConv 26.86 / 0.971, RUNet+MSConv w/o AMGN 27.39 / 0.973; NH-HAZE variants 17.34 / 0.722, 17.91 / 0.738, 18.45 / 0.741. Table 3 (p. 8): lambda 0.0 = 26.68 / 0.972; 0.1 = 27.27 / 0.971; 0.2 = 28.70 / 0.976; 0.3 = 27.61 / 0.975; 0.5 = 27.52 / 0.972.

## Reporting notes
- Published-paper values are not guessed. Where the exact paper table value is unavailable in the verified project record, this is explicitly stated.
- Validation and test metrics are kept separate.
- Any subset size, incomplete run, unresolved discrepancy, or missing artifact is disclosed above.
- A fair numerical comparison requires the same dataset split, test images, preprocessing, and metric implementation.
