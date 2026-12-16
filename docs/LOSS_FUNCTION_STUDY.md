# Loss Function Study — DeLTA Image Dehazing

## 1. Implemented Loss Terms
1. **Charbonnier Loss**: $\mathcal{L}_{\text{charb}} = \mathbb{E}\left[\sqrt{(\hat{y}-y)^2 + \epsilon^2}\right]$ ($\epsilon=10^{-3}$). Smooth, differentiable approximation to L1 that avoids zero-gradient kinks and reduces outlier sensitivity.
2. **L1 / L2 Losses**: Standard pixel-level MAE and MSE reconstruction losses.
3. **SSIM / MS-SSIM Losses**: $1 - \text{SSIM}$ (and 5-scale MS-SSIM) using an $11\times 11$ Gaussian window ($\sigma=1.5$) to preserve local luminance, contrast, and structure.
4. **Sobel Edge Preservation & Gradient Consistency Losses**: L1 distance on Sobel $x/y$ responses and finite-difference image gradients to sharpen object boundaries.
5. **Color Consistency Loss**: Combines RGB cosine-angle distance $(1 - \cos(\hat{y}, y))$ and global channel-mean L1 to prevent color cast shifts.
6. **Frequency-Domain Loss**: 2D real-FFT (`torch.fft.rfft2`) amplitude and complex-spectrum L1 difference to preserve high-frequency texture.
7. **Perceptual Loss (Optional)**: VGG16 feature L1 distance; disabled unless local pretrained weights are explicitly supplied (never downloads weights or uses random networks).

## 2. Experimental Loss Configurations (A–E)
| Preset | Terms & Weights | Purpose |
| :--- | :--- | :--- |
| `A_charbonnier` | `charbonnier=1.0` | Baseline pixel reconstruction |
| `B_charbonnier_ssim` | `charbonnier=1.0, ssim=0.2` | Structural similarity + pixel fidelity |
| `C_charbonnier_ssim_edge` | `charbonnier=1.0, ssim=0.2, edge=0.05` | Default MCGA-Net loss with edge sharpening |
| `D_charbonnier_ssim_edge_color` | `charbonnier=1.0, ssim=0.2, edge=0.05, color=0.1` | Evaluates color-cast regularization |
| `E_charbonnier_ssim_edge_freq` | `charbonnier=1.0, ssim=0.2, edge=0.05, frequency=0.05` | Evaluates spectral texture recovery |

## 3. Limitations
- Adding more loss terms increases CPU/GPU overhead (especially MS-SSIM and FFT) and does not guarantee higher PSNR/SSIM without empirical validation on RESIDE-6K.
