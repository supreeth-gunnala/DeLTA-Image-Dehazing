# Haze1k RUNet-only baseline — Training Report

## Experiment status
- Dataset: Haze1k
- Status: 300/300 epochs completed (Ganadeep run).

## Our reproduction results
Best validation PSNR: 25.606680 dB (epoch 176). Test PSNR: 24.5113 dB and SSIM: approximately 0.9553, as recorded in project notes; confirm from the saved test summary before publication.

## Base paper vs. our reproduction
| Item | Base paper | Our reproduction |
|---|---|---|
| Dataset / experiment | Haze1k; AMGN-RUNet paper protocol/ablation | Haze1k; experiment described above |
| Published result | The AMGN-RUNet paper includes a RUNet-only baseline on selected datasets, but the exact Haze1k table values are not verified in the current record. | Best validation PSNR: 25.606680 dB (epoch 176). Test PSNR: 24.5113 dB and SSIM: approximately 0.9553, as recorded in project notes; confirm from the saved test summary before publication. |

**Comparison and interpretation:** This is a component baseline, not the complete AMGN-RUNet model. Compare only against the paper's RUNet-only Haze1k row using the same test split and metrics. Exact paper row and test artifact should be attached before claiming a numerical gap.

## Reporting notes
- Published-paper values are not guessed. Where the exact paper table value is unavailable in the verified project record, this is explicitly stated.
- Validation and test metrics are kept separate.
- Any subset size, incomplete run, unresolved discrepancy, or missing artifact is disclosed above.
- A fair numerical comparison requires the same dataset split, test images, preprocessing, and metric implementation.
