# MCGA-Net Ablation Study Design

## 1. Purpose
Each ablation disables one major architectural component of **MCGA-Net** while keeping channel widths `(24, 40, 64, 96, 128)`, training hyperparameters, loss weights, and the `RESIDE-6K` split (`seed=42`) identical.

## 2. Ablation Matrix

| Experiment | Config File | Haze Cues | Multi-Scale Blocks | Global Context | Gated Skips | Residual Output |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **Full MCGA-Net** | `configs/experiments/mcga_net.json` | Yes | Yes | Yes | Yes | Yes |
| **Ablation A1** | `configs/experiments/ablation_no_cues.json` | **No** | Yes | Yes | Yes | Yes |
| **Ablation A2** | `configs/experiments/ablation_no_multiscale.json` | Yes | **No** | Yes | Yes | Yes |
| **Ablation A3** | `configs/experiments/ablation_no_global_context.json` | Yes | Yes | **No** | Yes | Yes |
| **Ablation A4** | `configs/experiments/ablation_no_gated_skips.json` | Yes | Yes | Yes | **No** | Yes |
| **Ablation A5** | `configs/experiments/ablation_no_residual_output.json` | Yes | Yes | Yes | Yes | **No** |

## 3. Component Substitutions When Disabled
- **No Haze Cues (A1)**: Omits `HazeCueExtractor`, `CueEncoder`, and `CueGuidedModulation`; encoder features pass through unmodified.
- **No Multi-Scale Blocks (A2)**: Replaces `MultiScaleResidualBlock` (3×3 + dilated 3×3 depthwise + ECA) with `StandardResidualBlock` (two standard 3×3 convolutions + GroupNorm + GELU).
- **No Global Context (A3)**: Replaces `GlobalContextBlock` at the `128`-channel bottleneck with `nn.Identity()`.
- **No Gated Skips (A4)**: Disables the learnable sigmoid skip gate in `GatedDecoderBlock`, combining projected decoder and skip features via direct addition (`dec_feat + skip_feat`).
- **No Residual Output (A5)**: Removes zero-initialized residual addition (`x + residual`) and instead predicts direct RGB values via `torch.sigmoid(output_conv(d1))`.

## 4. Running the Ablation Suite
- Smoke test all 6 variants on CPU:
  `python scripts/run_ablation_suite.py --smoke-test`
- Full training (requires `--train` and GPU recommended):
  `python scripts/run_ablation_suite.py --train`
- Generate `outputs/experiments/reports/ablation_analysis.md`:
  `python scripts/compare_models.py --generate-report`
