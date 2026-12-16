"""CPU verification script for MCGA-Net and its individual building blocks."""

from __future__ import annotations

from pathlib import Path
import sys

import torch

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.models import (
    CueEncoder,
    CueGuidedModulation,
    GatedDecoderBlock,
    GlobalContextBlock,
    HazeCueExtractor,
    MCGA_Net,
    MultiScaleResidualBlock,
)


def count_trainable_parameters(model: torch.nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def test_individual_blocks() -> None:
    x = torch.rand(1, 3, 64, 65)

    cue_extractor = HazeCueExtractor()
    cues = cue_extractor(x)
    assert cues.shape == (1, 4, 64, 65), f"Unexpected cues shape: {cues.shape}"

    cue_encoder = CueEncoder(in_channels=4, hidden_channels=16)
    enc_cues = cue_encoder(cues)
    assert enc_cues.shape == (1, 16, 64, 65), f"Unexpected enc_cues shape: {enc_cues.shape}"

    feat = torch.randn(1, 40, 32, 33)
    mod = CueGuidedModulation(cue_channels=16, feat_channels=40)
    mod_feat = mod(feat, enc_cues)
    assert mod_feat.shape == feat.shape
    assert torch.allclose(mod_feat, feat, atol=2e-2), "Initial modulation scale should be approximately 1.0"

    msr = MultiScaleResidualBlock(40)
    msr_out = msr(feat)
    assert msr_out.shape == feat.shape

    gcb = GlobalContextBlock(128)
    bot = torch.randn(1, 128, 8, 9)
    gcb_out = gcb(bot)
    assert gcb_out.shape == bot.shape

    dec = GatedDecoderBlock(in_channels=128, skip_channels=96, out_channels=96)
    skip = torch.randn(1, 96, 15, 17)
    dec_out = dec(bot, skip)
    assert dec_out.shape == (1, 96, 15, 17)

    print("[PASS] Individual block tests passed.")


def test_mcga_net() -> None:
    torch.manual_seed(42)
    device = torch.device("cpu")
    model = MCGA_Net().to(device)
    model.train()

    trainable_params = count_trainable_parameters(model)
    total_params = sum(p.numel() for p in model.parameters())
    print(f"MCGA_Net trainable parameters: {trainable_params:,} (total: {total_params:,})")

    # 1. Standard 256x256 forward pass
    x_256 = torch.rand(1, 3, 256, 256, device=device)
    out_256 = model(x_256)
    assert out_256.shape == x_256.shape, f"Shape mismatch: {out_256.shape} vs {x_256.shape}"
    assert torch.isfinite(out_256).all(), "Non-finite values in 256x256 output."
    assert out_256.min() >= 0.0 and out_256.max() <= 1.0, "Output outside [0, 1]."
    assert torch.allclose(out_256, x_256, atol=1e-6), (
        "Zero-initialized output_conv should yield identity mapping initially."
    )
    print(f"[PASS] Forward 256x256: input={tuple(x_256.shape)} -> output={tuple(out_256.shape)}")

    # 2. Odd-sized input [1, 3, 255, 257]
    x_odd = torch.rand(1, 3, 255, 257, device=device)
    out_odd = model(x_odd)
    assert out_odd.shape == x_odd.shape, f"Odd shape mismatch: {out_odd.shape} vs {x_odd.shape}"
    assert torch.isfinite(out_odd).all(), "Non-finite values in odd-sized output."
    assert out_odd.min() >= 0.0 and out_odd.max() <= 1.0, "Odd output outside [0, 1]."
    print(f"[PASS] Forward odd-size: input={tuple(x_odd.shape)} -> output={tuple(out_odd.shape)}")

    # 3. Backward pass check
    model.zero_grad()
    target = torch.rand_like(x_256)
    out_for_grad = model(x_256)
    loss = torch.nn.functional.l1_loss(out_for_grad, target)
    loss.backward()

    assert model.output_conv.weight.grad is not None, "Missing grad on output_conv.weight."
    assert torch.isfinite(model.output_conv.weight.grad).all(), "Non-finite grad on output_conv."
    assert model.cue_encoder.net[0].weight.grad is not None, "Missing grad on cue_encoder."
    assert torch.isfinite(model.cue_encoder.net[0].weight.grad).all(), "Non-finite grad on cue_encoder."
    print(f"[PASS] Backward pass succeeded (loss={loss.item():.6f}).")


if __name__ == "__main__":
    test_individual_blocks()
    test_mcga_net()
