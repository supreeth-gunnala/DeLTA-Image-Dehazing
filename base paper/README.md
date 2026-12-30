# AMGN-RUNet: Paper-Based PyTorch Reproduction

A complete, runnable, independent PyTorch **paper-based reproduction** of:

> **AMGN-RUNet: A Multi-Scale Attention Guided U-Net for Non-Homogeneous Image Dehazing**  
> Shaohui Jin, Zhengguang Qin, Pengfei Zhao, Fuqiang Wang, Yang Lu, and Mingliang Xu  
> *Journal of Visual Communication and Image Representation*, Volume 119, 2026, Article 104889  
> DOI: `10.1016/j.jvcir.2026.104889`

> **Note:** This is an independent paper-based reproduction, not the authors' official source code. Details not disclosed in the paper (such as exact channel widths and some optimizer/augmentation defaults) are configurable in `configs/amgn_runet_reside6k.json` and documented in `docs/REPRODUCTION_NOTES.md`.

---

## Architecture Overview

AMGN-RUNet is a two-stage non-homogeneous image dehazing network:

1. **Stage 1 — AMGN (Attention Map Generation Network):**
   - **Channel Attention (CA):** Two 3×3 conv layers, Global Average Pooling, two 1×1 conv layers with ReLU between reduction and expansion, Sigmoid channel weights, and channel-wise multiplication.
   - **Multi-Scale Pixel Attention (MSPA):** Three parallel standard convolution branches (3×3, 5×5, 7×7), concatenation, 1×1 pointwise fusion, and Sigmoid to produce spatial attention map `M_g` in `[0, 1]`.
   - **Feature Stem:** Three 3×3 Conv + BatchNorm + PReLU blocks generating feature map `F_in`.
   - **Ground-Truth Attention Map (Eq. 2):**
     $$D = 0.299(R_h - R_c) + 0.587(G_h - G_c) + 0.114(B_h - B_c)$$
     $$M_{gt} = \frac{D - D_{\min}}{D_{\max} - D_{\min} + \epsilon}$$
   - **Attention-Guided Modulation (Eq. 3):**
     $$F_{out} = (1 - \alpha) \cdot F_{in} + \alpha \cdot (M \otimes F_{in})$$
     where $\alpha \in [0, 1]$ is a learnable scalar (`sigmoid(alpha_raw)`). Inference uses only the hazy image and `M_g`.

2. **Stage 2 — RUNet (Reconstruction U-Net):**
   - Symmetric multi-scale encoder-decoder U-Net with configurable channel widths (default `[32, 64, 128, 256]`).
   - **MSConv Block:** BatchNorm, three parallel depthwise-separable branches (3×3, 5×5, 7×7), concatenation + 1×1 fusion, separate Sigmoid gated branch, Hadamard product, 1×1 projection, **Squeeze-and-Excitation (SE)** block (Eq. 4), and residual connection.
   - **SKFusion (Eqs. 5–7):** Projects skip features `x1` via 1×1 conv, sums with decoder features `x2`, applies GAP + `PWConv-ReLU-PWConv` + Softmax to compute `[alpha1, alpha2]`, and outputs `alpha1 * x1_proj + alpha2 * x2`.
   - **Global Residual:** Adds the hazy input image to the decoder output to reconstruct the dehazed RGB image.

## Loss Functions (Section 3.4)

Only the two losses specified in the paper are used:
- **Reconstruction Loss (Eq. 8):** $\mathcal{L}_{\text{recon}} = \|I - I_c\|_1$
- **Attention-Guided Loss (Eq. 9):** $\mathcal{L}_{\text{mask}} = \text{SmoothL1}(M_g, M_{gt})$
- **Total Loss (Eq. 10):** $\mathcal{L}_{\text{total}} = \mathcal{L}_{\text{recon}} + \lambda \cdot \mathcal{L}_{\text{mask}}$, with $\lambda = 0.2$.

---

## Dataset Folder Structure (RESIDE-6K)

```text
data/RESIDE-6K/
├── train/
│   ├── hazy/    # 3,000 ITS + 3,000 OTS hazy images
│   └── clear/   # Matching clear ground-truth images
└── SOTS/
    ├── hazy/    # 500 indoor + 500 outdoor hazy test images
    └── clear/   # Matching clear test images
```

Images are paired strictly by verified filename/stem matching or an explicit CSV manifest (`scripts/create_manifest.py`), never by blind list zipping.

---

## Windows Installation & CPU Testing

```powershell
# From the project root: "c:\Users\user\Downloads\base paper"
pip install -r requirements.txt

# Run all unit tests on CPU
pytest -v

# Run a 1-batch synthetic forward/backward smoke test on CPU
python scripts/train.py --smoke-test --device cpu

# Inspect parameter count and FLOPs at 256x256
python scripts/model_summary.py --device cpu
```

## Google Colab GPU Training

Open `notebooks/AMGN_RUNet_Colab.ipynb` in Google Colab, mount Google Drive, set your dataset paths, and run the cells.

Key CLI commands:

```bash
# Train for 300 epochs (effective batch size 16 via 4 x 4 gradient accumulation)
python scripts/train.py --config configs/amgn_runet_reside6k.json

# Resume interrupted training
python scripts/train.py --config configs/amgn_runet_reside6k.json --resume checkpoints/latest.pt

# Evaluate best checkpoint
python scripts/evaluate.py --config configs/amgn_runet_reside6k.json --checkpoint checkpoints/best_psnr.pt

# Inference on a single image or folder (no clear GT required)
python scripts/inference.py --checkpoint checkpoints/best_psnr.pt --input path/to/hazy_folder --output-dir results/images --save-attention
```

## Expected Outputs

- `checkpoints/`: `latest.pt`, `best_psnr.pt`, `best_ssim.pt`, and periodic `epoch_XXX.pt`.
- `logs/`: `resolved_config.json` and `training_history.jsonl` (per-epoch train/val losses, PSNR, SSIM, LR).
- `results/metrics/`: `per_image_metrics.csv` and `summary.json`.
- `results/images/`: Dehazed PNG outputs.
- `results/visualizations/`: 4-panel comparison contact sheets (Hazy, Dehazed, Clear GT, Predicted Attention Map).

## Limitations

- The paper does not disclose all channel widths, exact stage counts, or optimizer/augmentation details; our configurable defaults may differ from the authors' private implementation.
- Exact reproduction of the paper's reported numbers (e.g., 31.08 dB / 0.977 SSIM on RESIDE-6K) depends on dataset preprocessing, training hardware, and undisclosed hyperparameters.
