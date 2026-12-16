# Architecture Comparison

## Status Note
- Complexity measurements (parameters, MACs, FLOPs, model size, CPU latency) are measured directly from the instantiated PyTorch models.
- Models marked `NOT TRAINED` have not yet been trained on the full RESIDE-6K dataset; no trained-model dehazing metrics are fabricated.
- PSNR/SSIM/MAE/MSE are computed per image and averaged across the test set (`mean +/- std`) when trained checkpoints are evaluated.

| Experiment | Model | Status | Params | GMACs | GFLOPs | Size (MiB) | Latency (ms) | PSNR (dB) | SSIM | MAE | MSE |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | :--- | :--- | :--- | :--- |
| unet_baseline | unet | NOT TRAINED | 963,795 | 4.124 | 8.2481 | 3.6766 | 150.372 | NOT TRAINED | NOT TRAINED | NOT TRAINED | NOT TRAINED |
| ca_unet_baseline | ca_unet | NOT TRAINED | 970,197 | 4.1241 | 8.2481 | 3.701 | 162.034 | NOT TRAINED | NOT TRAINED | NOT TRAINED | NOT TRAINED |
| mcga_net_full | mcga_net | NOT TRAINED | 427,088 | 1.5212 | 3.0424 | 1.6292 | 262.035 | NOT TRAINED | NOT TRAINED | NOT TRAINED | NOT TRAINED |
