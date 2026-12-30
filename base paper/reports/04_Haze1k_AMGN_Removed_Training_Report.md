# Haze1k AMGN-removed ablation — Training Report

## Experiment status
- Dataset: Haze1k
- Status: 300/300 epochs completed.

## Our reproduction results
Final-epoch validation: PSNR 24.6825 dB / SSIM 0.9426. Best validation PSNR: 25.068554 dB (epoch 152). Checkpoint metadata SSIM: 0.9453558; a training-log note records 0.947844, so best SSIM remains unresolved. Test evaluation was being run on CPU; no completed test summary verified.

## Base paper vs. our reproduction
| Item | Base paper | Our reproduction |
|---|---|---|
| Dataset / experiment | Haze1k; AMGN-RUNet paper protocol/ablation | Haze1k; experiment described above |
| Published result | The paper reports AMGN-related ablations, but the exact Haze1k AMGN-removed row is not verified in the available record. | Final-epoch validation: PSNR 24.6825 dB / SSIM 0.9426. Best validation PSNR: 25.068554 dB (epoch 152). Checkpoint metadata SSIM: 0.9453558; a training-log note records 0.947844, so best SSIM remains unresolved. Test evaluation was being run on CPU; no completed test summary verified. |

**Comparison and interpretation:** This ablation removes AMGN and is intended to measure the contribution of the attention-guidance module. Report the PSNR/SSIM discrepancy transparently; do not select one best-SSIM value until the checkpoint/log mismatch is resolved.

## Reporting notes
- Published-paper values are not guessed. Where the exact paper table value is unavailable in the verified project record, this is explicitly stated.
- Validation and test metrics are kept separate.
- Any subset size, incomplete run, unresolved discrepancy, or missing artifact is disclosed above.
- A fair numerical comparison requires the same dataset split, test images, preprocessing, and metric implementation.
