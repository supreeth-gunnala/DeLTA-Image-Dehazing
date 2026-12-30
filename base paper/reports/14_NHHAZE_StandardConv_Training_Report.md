# NH-HAZE StandardConv ablation — Training Report

## Experiment status
- Dataset: NH-HAZE
- Status: Training and test evaluation recorded. Test evaluation uses 5 images; best validation checkpoint recorded at epoch 180.

## Our reproduction results
Test mean PSNR: 18.2080 dB; SSIM: 0.6590; MAE: 0.09924; MSE: 0.01654 (n=5). Best validation PSNR: 16.3211 dB; SSIM: 0.5923 (epoch 180).

## Base paper vs. our reproduction
| Item | Base paper | Our reproduction |
|---|---|---|
| Dataset / experiment | NH-HAZE; AMGN-RUNet paper protocol/ablation | NH-HAZE; experiment described above |
| Published result | The paper's multi-scale convolution module is the architectural reference. Exact NH-HAZE StandardConv ablation row is not verified. | Test mean PSNR: 18.2080 dB; SSIM: 0.6590; MAE: 0.09924; MSE: 0.01654 (n=5). Best validation PSNR: 16.3211 dB; SSIM: 0.5923 (epoch 180). |

**Comparison and interpretation:** This experiment replaces the paper's multi-scale convolution design with standard convolution. The five-image test result is an internal comparison only unless the paper uses the identical test subset.

## Reporting notes
- Published-paper values are not guessed. Where the exact paper table value is unavailable in the verified project record, this is explicitly stated.
- Validation and test metrics are kept separate.
- Any subset size, incomplete run, unresolved discrepancy, or missing artifact is disclosed above.
- A fair numerical comparison requires the same dataset split, test images, preprocessing, and metric implementation.
