# Reproduction Notes

This project is an independent **paper-based reproduction** of *AMGN-RUNet: A Multi-Scale Attention Guided U-Net for Non-Homogeneous Image Dehazing* (Jin et al., *J. Vis. Commun. Image R.*, 2026).

Below is a transparent record of what the paper specifies, what it leaves unspecified, and the implementation choices made in this codebase.

| Component / Setting | Explicitly Specified in Paper | Unspecified in Paper | Implementation Choice | Rationale |
|---|---|---|---|---|
| **CA Module** | Two 3×3 convs, GAP, two 1×1 convs, Sigmoid, channel-wise multiply (Sec. 3.2, Fig. 2) | Exact reduction ratio; Fig. 2 shows PReLU while Sec. 3.2 mentions ReLU/FC | `ca_reduction_ratio = 8`, `ca_activation = "relu"` (configurable) | Follows prompt B.1 ("ReLU between reduction and expansion") while allowing `"prelu"` via config. |
| **MSPA Module** | Three parallel standard conv branches (3×3, 5×5, 7×7), concat, 1×1 fusion, Sigmoid (Sec. 3.2, Fig. 2) | Exact intermediate channel width | Uses `amgn_channels` (default 32) | Keeps AMGN lightweight and consistent with stem feature channels. |
| **Ground-Truth Attention `M_gt`** | Eq. 2: `D = 0.299(Rh-Rc) + 0.587(Gh-Gc) + 0.114(Bh-Bc)`, min-max normalized with `epsilon` | Exact `epsilon` value; text mentions YCbCr conversion before showing RGB-weighted Eq. 2 | Implemented displayed Eq. 2 directly with `mgt_epsilon = 1e-6` | Preserves exact mathematical formula in Eq. 2 and avoids silent divergence from the paper. |
| **Attention Map Fusion (`M_g` & `M_gt`)** | Eq. 3: `F_out = (1-alpha)*F_in + alpha*(M*F_in)`; Fig. 1 shows `M_gt` entering a training-only `Fusion` block | Exact fusion formula between `M_g` and `M_gt` during training | Isolated in `select_guidance_map` (`amgn.py`); defaults to `"predicted"` (`M = M_g` in both train & inference, while `M_gt` supervises `M_g` via `L_mask`). Optional `"gt_during_training"` and `"blended"` modes exist for ablation only | The paper does not disclose an algebraic formula for `Fusion(M_g, M_gt)`. Using `M = M_g` avoids inventing an unsupported formula while ensuring inference never requires `M_gt`. |
| **RUNet Channel Widths & Levels** | Symmetric U-Net with MSConv, down/up-sampling, SKFusion, and global residual (Fig. 1) | Exact channel counts per stage and exact downsampling/upsampling ops | `runet_channels = [32, 64, 128, 256]` (4 levels, 3 downsamplings); stride-2 2×2 conv downsampling; bilinear + 1×1 conv upsampling | Standard lightweight U-Net layout; avoids checkerboard artifacts and keeps parameters/FLOPs near the paper's 1.367M / 9.506G range. |
| **MSConv SE & SKFusion Reduction** | SE (Eq. 4) and SKFusion (Eqs. 5–7) | MLP reduction ratio | `msconv_se_reduction = 8`, `skfusion_reduction = 8` (configurable) | Standard lightweight reduction ratio for 32–256 channel widths. |
| **Loss Functions** | `L_total = L_recon + 0.2 * L_mask` (L1 + SmoothL1, Eqs. 8–10) | Exact early-training dynamic schedule for `lambda` | Fixed `lambda_mask = 0.2` by default; optional linear warm-up (`mask_warmup_epochs = 0`) | Matches Eq. 10 (`lambda = 0.2`) without inventing an unverified schedule unless requested. |
| **Optimizer & Scheduler** | Adam, `lr = 1e-4`, Cosine Annealing, 300 epochs, batch size 16 | Adam `betas`, `weight_decay`, `eta_min`, gradient clipping | `betas = [0.9, 0.999]`, `weight_decay = 0.0`, `eta_min = 1e-6`, `grad_clip_norm = null` | Standard PyTorch Adam + CosineAnnealingLR defaults, all exposed in JSON config. |
| **Data Augmentations** | RESIDE-6K resized to 400×400 (Sec. 4.1) | Whether random flips/rotations were applied on RESIDE-6K | `random_horizontal_flip = false`, `random_vertical_flip = false` by default | Keeps undocumented augmentations disabled by default while making them configurable. |
| **Training Protocols** | 6,000 RESIDE-6K training pairs; 1,000 SOTS test pairs | Whether an internal validation split was carved out of the 6,000 training pairs | Two explicit modes: `"paper_full"` (`configs/amgn_runet_reside6k_paper.json`, all 6,000 train pairs, SOTS held out for final evaluation only) and `"shared_split"` (`configs/amgn_runet_reside6k.json`, 5,400 train / 600 val for fair comparison with MCGA-Net) | Prevents silently mixing paper-protocol runs with validation-split comparison runs; keeps SOTS strictly separate in both modes. |

---

## Model Complexity & FLOPs Analysis (`256 × 256` Input)

| Metric | Paper Reported | Our Reproduction | Notes |
|---|---:|---:|---|
| **Parameters** | 1.367 M | **1.3222 M** (`1,322,243`) | Stage 1 (AMGN): `0.1368 M` (`136,780`); Stage 2 (RUNet): `1.1855 M` (`1,185,463`). |
| **MACs (Conv/Linear)** | — | **14.1576 G** (`14,157,646,464`) | Stage 1 (AMGN): `8.9066 G`; Stage 2 (RUNet): `5.2510 G` (`1 MAC = 1 multiply-add`). |
| **FLOPs (PyTorch `FlopCounterMode`)** | 9.506 G | **28.3153 G** (`28,315,292,928`) | `FlopCounterMode` counts `1 MAC = 2 FLOPs`, whereas tools like `thop`/`ptflops` report MACs as "FLOPs". |

### Why our MACs/FLOPs differ from 9.506 G
1. **Counting convention:** PyTorch's `FlopCounterMode` reports `2 × MACs` (`28.3153 G` vs `14.1576 G` MACs).
2. **Full-resolution Stage 1 (`AMGN`) cost:** Because exact channel widths are undisclosed, our default `amgn_channels = 32` runs two `3×3` convs in CA, two `3×3` convs in MSPA, parallel standard `3×3`, `5×5`, `7×7` convs, and three `3×3` stem convs all at full `256×256` resolution, contributing `8.9066 G` MACs alone (62.9% of total MACs). We do not arbitrarily shrink channels to force a match; all widths remain configurable in JSON.
