# Architecture & Tensor Flow

This document describes each module in `src/base_paper/` and how tensors flow through AMGN-RUNet.

## High-Level Pipeline

Given a hazy RGB image `I_h` of shape `[B, 3, H, W]` in `[0, 1]`:

1. **Spatial Padding (`model.py`):**
   - `pad_to_multiple(I_h, multiple=2^(L-1))` pads `H` and `W` (using reflect padding) so they are divisible by the U-Net downsampling factor (default `8` for 4 levels `[32, 64, 128, 256]`).
2. **Stage 1 — AMGN (`amgn.py`, `attention.py`):**
   - **Attention Branch (`AttentionBlock`):**
     - `ChannelAttention`: `I_h [B, 3, H, W]` → two 3×3 Conv+BN(+PReLU) → `[B, C, H, W]` → GAP `[B, C, 1, 1]` → 1×1 Conv → ReLU → 1×1 Conv → Sigmoid → channel-wise multiply → `[B, C, H, W]`.
     - `MultiScalePixelAttention`: `[B, C, H, W]` → two 3×3 Conv+BN(+PReLU) → parallel `Conv2d(3×3)`, `Conv2d(5×5)`, `Conv2d(7×7)` → `Concat` `[B, 3C, H, W]` → 1×1 Conv + PReLU + 1×1 Conv + Sigmoid → `M_g [B, 1, H, W]` in `[0, 1]`.
   - **Feature Stem:**
     - Three `Conv2d(3×3) -> BatchNorm2d -> PReLU` layers map `I_h [B, 3, H, W]` → `F_in [B, C, H, W]`.
   - **Attention-Guided Modulation (Eq. 3):**
     - `alpha = sigmoid(alpha_raw)` (scalar in `[0, 1]`).
     - `F_out = (1 - alpha) * F_in + alpha * (M * F_in)` → `[B, C, H, W]`.
3. **Stage 2 — RUNet (`runet.py`, `msconv.py`):**
   - **Encoder:** For levels `0 .. L-2`:
     - `MSConvBlock`: `BatchNorm` → three parallel `DepthwiseSeparableConv` (3×3, 5×5, 7×7) → `Concat` → `PWConv` → multiply by `Sigmoid(PWConv(normed))` → `PWConv` → `SEBlock` → `+ x`.
     - Save skip feature `skip_i` at `[B, C_i, H/2^i, W/2^i]`.
     - Downsample via `Conv2d(C_i, C_{i+1}, kernel_size=2, stride=2)`.
   - **Bottleneck:** `MSConvBlock` at `[B, C_{L-1}, H/2^{L-1}, W/2^{L-1}]`.
   - **Decoder:** For levels `L-2 .. 0`:
     - Upsample via bilinear `Upsample(scale_factor=2)` + `Conv2d(C_{i+1}, C_i, 1×1)`.
     - Fuse skip and decoder features via `SKFusion(skip_i, dec_i)` (Eqs. 5–7).
     - Refine via `MSConvBlock(C_i)`.
   - **Output Head & Global Residual:**
     - `Conv2d(C_0, 3, kernel_size=3, padding=1)` → residual `[B, 3, H, W]`.
     - Add `I_h` (`use_global_residual=True`, matching Fig. 1).
4. **Output Cropping (`model.py`):**
   - `crop_to_size` restores the exact original `(H, W)` dimensions for `dehazed`, `attention_map`, and `guided_features`.
