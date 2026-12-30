# Haze1k AMGN-removed ablation — Training Report

## Experiment status
- Dataset: Haze1k
- Status: 300/300 epochs completed; test evaluation also completed (135/135 images).

## Our reproduction results
Test set (135 images, checkpoint epoch 152, CPU): PSNR 21.7657388 dB / SSIM 0.8756052 / MAE 0.0642482 / MSE 0.0077039. Saved to `results/test_best_psnr_cpu`.\n\nFinal-epoch validation: PSNR 24.6825 dB / SSIM 0.9426. Best validation PSNR: 25.068554 dB (epoch 152). Checkpoint metadata SSIM: 0.9453558; a training-log note records 0.947844, so best SSIM remains unresolved. Test evaluation completed on CPU: PSNR 21.76573879631075, SSIM 0.8756052361594306, MAE 0.06424823786925386, MSE 0.007703879223791538 over 135 images using checkpoint epoch 152. Saved under `results/test_best_psnr_cpu` (`summary.json`, `per_image_metrics.csv`).

## Verified base-paper comparison (uploaded paper PDF)

**Source:** Jin et al., *AMGN-RUNet: A multi-scale attention guided U-Net for non-homogeneous image dehazing*, Journal of Visual Communication and Image Representation 119 (2026), article 104889, DOI: [10.1016/j.jvcir.2026.104889](https://doi.org/10.1016/j.jvcir.2026.104889).

| Comparison | Published paper | Our experiment |
|---|---|---|
| Dataset / model variant | SateHaze1k — RUNet + MSConv without AMGN: 27.39 dB / 0.973 (Table 2). | Test: PSNR 21.7657388 dB / SSIM 0.8756052 / MAE 0.0642482 / MSE 0.00770388; 135 images; best-PSNR checkpoint epoch 152; CPU evaluation. |

**Protocol note:** This is your AMGN-removed ablation. The custom 135-image test split differs from the paper's 45-image SateHaze1k test split, so the numeric gap is descriptive, not a controlled reproduction gap.

**Other published reference values from the paper:** Table 1 (p. 5): NH-HAZE 19.08 / 0.753; RESIDE-6K 31.08 / 0.977; SateHaze1k 28.70 / 0.976; ITDF 36.42 / 0.955. Table 2 (p. 8): SateHaze1k RUNet-only 26.02 / 0.970, RUNet+AMGN without MSConv 26.86 / 0.971, RUNet+MSConv without AMGN 27.39 / 0.973; NH-HAZE corresponding values 17.34 / 0.722, 17.91 / 0.738, 18.45 / 0.741. Table 3 (p. 8), SateHaze1k lambda results: 0.0 = 26.68 / 0.972; 0.1 = 27.27 / 0.971; 0.2 = 28.70 / 0.976; 0.3 = 27.61 / 0.975; 0.5 = 27.52 / 0.972.

## Reporting notes
- Published-paper values are not guessed. Where the exact paper table value is unavailable in the verified project record, this is explicitly stated.
- Validation and test metrics are kept separate.
- Any subset size, incomplete run, unresolved discrepancy, or missing artifact is disclosed above.
- A fair numerical comparison requires the same dataset split, test images, preprocessing, and metric implementation.
