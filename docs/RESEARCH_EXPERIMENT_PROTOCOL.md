# Research Experiment Protocol — DeLTA Image Dehazing

## 1. Models & Ablations Under Comparison
1. **Standard U-Net** (`configs/experiments/unet.json`)
2. **CA-U-Net** (`configs/experiments/ca_unet.json`)
3. **Full MCGA-Net** (`configs/experiments/mcga_net.json`)
4. **Ablation A1 — No Haze Cues** (`configs/experiments/ablation_no_cues.json`)
5. **Ablation A2 — No Multi-Scale Blocks** (`configs/experiments/ablation_no_multiscale.json`)
6. **Ablation A3 — No Global Context** (`configs/experiments/ablation_no_global_context.json`)
7. **Ablation A4 — No Gated Skips** (`configs/experiments/ablation_no_gated_skips.json`)
8. **Ablation A5 — No Residual Output** (`configs/experiments/ablation_no_residual_output.json`)

## 2. Controlled Variables (Identical Across All Runs)
- **Dataset split**: `outputs/experiments/splits/reside6k_split_seed42.json` (`5,400` train / `600` val, `seed=42`).
- **Input resolution**: `256 × 256` synchronized random crop + horizontal flip (`p=0.5`) during training.
- **Epochs & Optimizer**: `100` max epochs, `AdamW` (`lr=1e-4`, `weight_decay=1e-5`), `ReduceLROnPlateau` (`val_psnr`, patience `5`), `CombinedDehazingLoss` (`1.0 Charbonnier + 0.2 SSIM + 0.05 Edge`), `batch_size=4`, `seed=42`.
- **Validation & Test Isolation**: The `1,000`-pair `RESIDE-6K/test` set and all `Haze1k` splits are **never** used for training or model selection; they are evaluated only once on the selected `best_model.pth` checkpoint.

## 3. Unavoidable Architectural Differences
- Parameter counts and FLOPs differ across `UNet` (`963,795`), `CA_UNet` (`970,197`), `MCGA_Net` (`427,088`), and `ablation_no_multiscale` (`1,175,603`, dense 3×3 vs depthwise-separable).
- Direct RGB prediction (`UNet`, `CA_UNet`, `Ablation A5`) uses `Sigmoid` output, whereas residual `MCGA_Net` uses zero-initialized `x + residual` clamped to `[0, 1]`.

## 4. Reporting Rule
No model is claimed superior until all 8 experiments finish 100-epoch GPU training and pass paired statistical evaluation on `RESIDE-6K/test` and `Haze1k`.
