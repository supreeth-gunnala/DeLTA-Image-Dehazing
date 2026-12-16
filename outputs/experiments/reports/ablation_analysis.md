# MCGA-Net Ablation Analysis

## Status Note
- Complexity measurements (parameters, MACs, FLOPs, model size, CPU latency) are measured directly from the instantiated PyTorch models.
- Models marked `NOT TRAINED` have not yet been trained on the full RESIDE-6K dataset; no trained-model dehazing metrics are fabricated.
- PSNR/SSIM/MAE/MSE are computed per image and averaged across the test set (`mean +/- std`) when trained checkpoints are evaluated.

| Experiment | Model | Status | Params | GMACs | GFLOPs | Size (MiB) | Latency (ms) | PSNR (dB) | SSIM | MAE | MSE |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | :--- | :--- | :--- | :--- |
| mcga_net_full | mcga_net | NOT TRAINED | 427,088 | 1.5212 | 3.0424 | 1.6292 | 262.035 | NOT TRAINED | NOT TRAINED | NOT TRAINED | NOT TRAINED |
| ablation_no_cues | mcga_net | NOT TRAINED | 418,160 | 1.2905 | 2.581 | 1.5952 | 233.762 | NOT TRAINED | NOT TRAINED | NOT TRAINED | NOT TRAINED |
| ablation_no_multiscale | mcga_net | NOT TRAINED | 1,175,603 | 4.3802 | 8.7604 | 4.4846 | 278.647 | NOT TRAINED | NOT TRAINED | NOT TRAINED | NOT TRAINED |
| ablation_no_global_context | mcga_net | NOT TRAINED | 384,304 | 1.5125 | 3.025 | 1.466 | 248.26 | NOT TRAINED | NOT TRAINED | NOT TRAINED | NOT TRAINED |
| ablation_no_gated_skips | mcga_net | NOT TRAINED | 395,888 | 1.3408 | 2.6817 | 1.5102 | 230.888 | NOT TRAINED | NOT TRAINED | NOT TRAINED | NOT TRAINED |
| ablation_no_residual_output | mcga_net | NOT TRAINED | 427,088 | 1.5212 | 3.0424 | 1.6292 | 255.067 | NOT TRAINED | NOT TRAINED | NOT TRAINED | NOT TRAINED |
