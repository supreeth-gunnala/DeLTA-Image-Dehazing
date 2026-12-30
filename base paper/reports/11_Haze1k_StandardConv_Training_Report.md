# Haze1k StandardConv ablation — Training Report

## Experiment status
- Dataset: Haze1k
- Status: Run did not complete successfully. Training failed because a target image was missing: Haze1k_thick/dataset/train/target/150-targets.png.

## Our reproduction results
No valid final validation/test PSNR or SSIM available.

## Base paper vs. our reproduction
| Item | Base paper | Our reproduction |
|---|---|---|
| Dataset / experiment | Haze1k; AMGN-RUNet paper protocol/ablation | Haze1k; experiment described above |
| Published result | The paper's multi-scale convolution design is the reference being ablated. No exact Haze1k StandardConv paper value is verified. | No valid final validation/test PSNR or SSIM available. |

**Comparison and interpretation:** This run cannot support a performance comparison because the dataset pair was incomplete and no valid final metrics were produced. Repair the missing target image and rerun before drawing conclusions.

## Reporting notes
- Published-paper values are not guessed. Where the exact paper table value is unavailable in the verified project record, this is explicitly stated.
- Validation and test metrics are kept separate.
- Any subset size, incomplete run, unresolved discrepancy, or missing artifact is disclosed above.
- A fair numerical comparison requires the same dataset split, test images, preprocessing, and metric implementation.
