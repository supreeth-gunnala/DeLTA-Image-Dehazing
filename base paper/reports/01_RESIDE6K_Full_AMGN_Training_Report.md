# RESIDE-6K Full AMGN-RUNet — Training Report

## Experiment status
- Dataset: RESIDE-6K
- Status: Training is running and has reached epoch 48/300 (Colab Tesla GPU run). Epoch 48 completed all 1,500/1,500 steps. This is an intermediate checkpoint, not a completed experiment.

## Our reproduction results
Epoch 48 training log: L1 = 0.0438, total loss = 0.0457, mask loss = 0.0098. Final validation/test PSNR and SSIM are not yet available; these loss values are not benchmark metrics.

## Basepaper results

**Source:** Jin et al., *AMGN-RUNet: A multi-scale attention guided U-Net for non-homogeneous image dehazing*, Journal of Visual Communication and Image Representation 119 (2026), article 104889, DOI: [10.1016/j.jvcir.2026.104889](https://doi.org/10.1016/j.jvcir.2026.104889).

| Comparison | Published paper | Our experiment |
|---|---|---|
| Dataset / model variant | RESIDE-6K — Published full model: 31.08 dB / 0.977 (Table 1). | Training currently at epoch 48/300; final test metrics are pending. |

**Protocol note:** The paper uses 6,000 training pairs and SOTS 1,000 test pairs. Match SOTS/preprocessing before comparison.

**Other published reference values from the paper:** Table 1 (p. 5): NH-HAZE 19.08 / 0.753; RESIDE-6K 31.08 / 0.977; SateHaze1k 28.70 / 0.976; ITDF 36.42 / 0.955. Table 2 (p. 8): SateHaze1k RUNet-only 26.02 / 0.970, RUNet+AMGN without MSConv 26.86 / 0.971, RUNet+MSConv without AMGN 27.39 / 0.973; NH-HAZE corresponding values 17.34 / 0.722, 17.91 / 0.738, 18.45 / 0.741. Table 3 (p. 8), SateHaze1k lambda results: 0.0 = 26.68 / 0.972; 0.1 = 27.27 / 0.971; 0.2 = 28.70 / 0.976; 0.3 = 27.61 / 0.975; 0.5 = 27.52 / 0.972.

## Reporting notes
- Published-paper values are not guessed. Where the exact paper table value is unavailable in the verified project record, this is explicitly stated.
- Validation and test metrics are kept separate.
- Any subset size, incomplete run, unresolved discrepancy, or missing artifact is disclosed above.
- A fair numerical comparison requires the same dataset split, test images, preprocessing, and metric implementation.
