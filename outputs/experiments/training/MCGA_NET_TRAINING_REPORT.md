# MCGA-Net: 100-Epoch Training Report

## 1. Training Overview

- Model: MCGA-Net (Multi-Cue Guided Global-Context U-Net)
- Dataset: RESIDE-6K
- Training pairs: 5,400
- Validation pairs: 600
- Completed epochs: 100
- Batch size: 4
- Crop size: 256 x 256
- Optimizer: Adam
- Mixed precision: Enabled
- Recorded cumulative epoch duration: 4.14 hours

## 2. Best Validation Performance

The best validation PSNR and SSIM were both recorded at epoch 88.

| Metric | Best result |
|---|---:|
| Epoch | 88 |
| Training loss | 0.046853 |
| Validation loss | 0.050619 |
| Validation PSNR | 28.314332 dB |
| Validation SSIM | 0.920828 |
| Validation MSE | 0.002214 |

## 3. Final Epoch Performance

| Metric | Epoch 100 |
|---|---:|
| Training loss | 0.044897 |
| Validation loss | 0.052018 |
| Validation PSNR | 28.148098 dB |
| Validation SSIM | 0.917587 |
| Validation MSE | 0.002271 |

## 4. Independent RESIDE-6K Test Evaluation

The trained best checkpoint was evaluated on 1,000 RESIDE-6K test pairs.

| Metric | Test result |
|---|---:|
| PSNR | 27.2612 dB |
| SSIM | 0.9468 |
| MAE | 0.034782 |
| MSE | 0.002678 |

These are test-set results, separate from the validation results above.

## 5. Training Graphs

### Training and Validation Loss
![Training Loss](graphs/training_loss.png)

### Validation PSNR
![Validation PSNR](graphs/validation_psnr.png)

### Validation SSIM
![Validation SSIM](graphs/validation_ssim.png)

## 6. Training History

The complete epoch-wise record is available in
`mcga_net_training_history.csv`.

It includes training loss, validation loss, PSNR, SSIM, MSE,
learning rate, and epoch duration for all 100 epochs.

## 7. Conclusion

MCGA-Net completed 100 training epochs. Its best validation
performance was achieved at epoch 88.
The selected trained checkpoint was subsequently evaluated on
the independent RESIDE-6K test set.

U-Net and CA-U-Net remain untrained baselines in the current
comparison study. Their complexity measurements should not
be interpreted as trained-model accuracy results.
