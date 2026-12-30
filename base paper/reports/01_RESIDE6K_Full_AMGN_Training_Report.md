# RESIDE-6K Full AMGN-RUNet — Training Report

## Experiment status
- Dataset: RESIDE-6K
- Status: Training was launched with the paper_full protocol. The latest recorded progress in the available project notes is epoch 4; no final completion record or final test metrics are available here.

## Our reproduction results
Final PSNR/SSIM: not verified. Do not treat an intermediate training loss as a final benchmark.

## Base paper vs. our reproduction
| Item | Base paper | Our reproduction |
|---|---|---|
| Dataset / experiment | RESIDE-6K; AMGN-RUNet paper protocol/ablation | RESIDE-6K; experiment described above |
| Published result | The project README records 31.08 dB PSNR / 0.977 SSIM as the paper's RESIDE-6K reference. Verify the exact paper table and test protocol before calculating a reproduction gap. | Final PSNR/SSIM: not verified. Do not treat an intermediate training loss as a final benchmark. |

**Comparison and interpretation:** Same dataset family, but a numerical comparison is currently premature because the reproduction's final evaluation is missing. The paper_full configuration uses 6,000 training pairs and the SOTS test set.

## Reporting notes
- Published-paper values are not guessed. Where the exact paper table value is unavailable in the verified project record, this is explicitly stated.
- Validation and test metrics are kept separate.
- Any subset size, incomplete run, unresolved discrepancy, or missing artifact is disclosed above.
- A fair numerical comparison requires the same dataset split, test images, preprocessing, and metric implementation.
