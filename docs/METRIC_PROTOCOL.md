# Metric Protocol — DeLTA Image Dehazing

## 1. Input Assumptions
- All image metrics expect `[B, 3, H, W]` floating-point RGB tensors normalized to `[0, 1]` (`data_range=1.0`, configurable).
- Per-image metrics are computed individually and aggregated via `mean` and `std` (`aggregate_metrics`), rather than averaging raw image tensors first.

## 2. Supported Metrics
| Metric | Range | Better Direction | Implementation |
| :--- | :--- | :--- | :--- |
| **MSE** | `[0, 1]` | Lower | Mean squared error |
| **MAE** | `[0, 1]` | Lower | Mean absolute error |
| **PSNR** | `(0, inf]` dB | Higher | `10 * log10(data_range^2 / MSE)`; returns `inf` when `MSE == 0` |
| **SSIM** | `[-1, 1]` | Higher | `11×11` Gaussian window (`sigma=1.5`), pure PyTorch |
| **MS-SSIM** | `(0, 1]` | Higher | 5-scale Gaussian MS-SSIM, pure PyTorch |
| **Grad Mag Diff** | `[0, inf)` | Lower | L1 difference of Sobel gradient magnitudes |
| **Edge Preservation** | `[0, 1]` | Higher | Cosine similarity of Sobel gradient magnitudes |
| **Runtime / Image** | `(0, inf)` ms | Lower | Wall-clock forward pass with CUDA sync on GPU |

## 3. Optional Metrics (Unavailable Without External Dependencies)
- **CIEDE2000**: Requires `scikit-image` (`skimage.color.deltaE_ciede2000`). Returns `None` when not installed.
- **LPIPS**: Requires `lpips` package and pretrained weights. Returns `None` when not installed.
