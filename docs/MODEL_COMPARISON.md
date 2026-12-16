# Baseline & MCGA-Net Model Comparison

## 1. Selected Architectures
All three architectures share the same 5-level channel progression `(24, 40, 64, 96, 128)` and accept/return `[B, 3, H, W]` RGB tensors in `[0, 1]`:

1. **Standard U-Net (`unet`)**: Conventional 5-level encoder-decoder with `DoubleConv` (`3×3` conv + `GroupNorm` + `ReLU`), `MaxPool2d` downsampling, bilinear upsampling to exact skip dimensions, concatenation skips, and direct `Sigmoid` RGB output. No attention or haze cues.
2. **CA-U-Net (`ca_unet`)**: Identical 5-level encoder-decoder topology to `UNet`, augmented with Squeeze-and-Excitation (`SEBlock`, `reduction=16`) at the end of every encoder stage, bottleneck, and decoder stage. *(Note: This is a clean SE-augmented U-Net baseline, not claimed to be an exact reproduction of any specific external paper.)*
3. **MCGA-Net (`mcga_net`)**: Multi-Cue Guided Global-Context U-Net combining physics-inspired haze cue extraction/modulation (`HazeCueExtractor`, `CueEncoder`, `CueGuidedModulation`), stride-2 downsampling, `MultiScaleResidualBlock` with ECA, `GlobalContextBlock` at the bottleneck, `GatedDecoderBlock` skip fusion, and zero-initialized residual reconstruction.

## 2. Fairness & Limitations
- All models are constructed via `src/models/model_factory.py` (`build_model`) and trained with the exact same `Trainer`, loss, optimizer, scheduler, and `RESIDE-6K` split manifest (`seed=42`).
- Complexity profiling (`outputs/experiments/model_complexity_comparison.csv`) reports measured CPU/GPU metrics on `[1, 3, 256, 256]` inputs; CPU latency must not be compared directly against GPU latency.
- No superiority claims are made until full RESIDE-6K training and RESIDE-6K / Haze1k test evaluations are completed.
