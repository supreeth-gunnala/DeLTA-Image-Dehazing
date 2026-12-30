"""Compute AMGN-RUNet parameter count, MACs, FLOPs at 256x256, and inference latency."""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.flop_counter import FlopCounterMode

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from base_paper.model import AMGNRUNet
from base_paper.utils import load_config, resolve_device


def count_parameters(model: nn.Module) -> tuple[int, int]:
    """Return (total_params, trainable_params)."""
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total, trainable


def compute_flops_pytorch(model: nn.Module, input_tensor: torch.Tensor) -> int:
    """Compute forward-pass FLOPs using PyTorch FlopCounterMode (1 MAC = 2 FLOPs)."""
    with FlopCounterMode(display=False) as flop_counter:
        _ = model(input_tensor)
    return int(flop_counter.get_total_flops())


def compute_conv_linear_macs(model: nn.Module, input_tensor: torch.Tensor) -> int:
    """Independent forward-hook MAC counter for Conv2d and Linear layers (1 MAC = 1 multiply-add)."""
    total_macs = 0
    handles = []

    def _conv_hook(mod: nn.Conv2d, _inp: tuple[torch.Tensor, ...], out: torch.Tensor) -> None:
        nonlocal total_macs
        batch, out_c, out_h, out_w = out.shape
        k_h, k_w = mod.kernel_size
        in_c_per_group = mod.in_channels // mod.groups
        macs_per_elem = in_c_per_group * k_h * k_w
        total_macs += batch * out_c * out_h * out_w * macs_per_elem

    def _linear_hook(mod: nn.Linear, _inp: tuple[torch.Tensor, ...], out: torch.Tensor) -> None:
        nonlocal total_macs
        total_macs += out.numel() * mod.in_features

    for m in model.modules():
        if isinstance(m, nn.Conv2d):
            handles.append(m.register_forward_hook(_conv_hook))
        elif isinstance(m, nn.Linear):
            handles.append(m.register_forward_hook(_linear_hook))

    try:
        _ = model(input_tensor)
    finally:
        for h in handles:
            h.remove()

    return total_macs


def main() -> None:
    parser = argparse.ArgumentParser(description="Summarize AMGN-RUNet parameters, MACs, and FLOPs.")
    parser.add_argument(
        "--config",
        type=Path,
        default=PROJECT_ROOT / "configs" / "amgn_runet_reside6k.json",
        help="Path to JSON configuration file.",
    )
    parser.add_argument("--height", type=int, default=256, help="Input height.")
    parser.add_argument("--width", type=int, default=256, help="Input width.")
    parser.add_argument("--device", type=str, default="cpu", help="Device ('cpu', 'cuda', 'auto').")
    parser.add_argument("--warmup", type=int, default=3, help="Warmup runs for latency measurement.")
    parser.add_argument("--runs", type=int, default=10, help="Timed runs for latency measurement.")
    args = parser.parse_args()

    config = load_config(args.config)
    device = resolve_device(args.device)
    model = AMGNRUNet.from_config(config["model"]).to(device)
    model.eval()

    total_params, trainable_params = count_parameters(model)
    amgn_params, _ = count_parameters(model.amgn)
    runet_params, _ = count_parameters(model.runet)

    dummy = torch.randn(1, 3, args.height, args.width, device=device)
    with torch.no_grad():
        total_flops = compute_flops_pytorch(model, dummy)
        conv_macs = compute_conv_linear_macs(model, dummy)
        amgn_macs = compute_conv_linear_macs(model.amgn, dummy)
        runet_macs = conv_macs - amgn_macs

        for _ in range(args.warmup):
            _ = model(dummy)
        if device.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(args.runs):
            _ = model(dummy)
        if device.type == "cuda":
            torch.cuda.synchronize()
        avg_ms = ((time.perf_counter() - t0) / args.runs) * 1000.0

    print("=== AMGN-RUNet Model Summary ===")
    print(f"Device:             {device}")
    print(f"Input shape:        (1, 3, {args.height}, {args.width})")
    print(f"Total parameters:   {total_params:,} ({total_params / 1e6:.4f} M)")
    print(f"Trainable params:   {trainable_params:,}")
    print(f"  Stage 1 (AMGN):   {amgn_params:,} ({amgn_params / 1e6:.4f} M)")
    print(f"  Stage 2 (RUNet):  {runet_params:,} ({runet_params / 1e6:.4f} M)")
    print(f"MACs (Conv/Linear): {conv_macs:,} ({conv_macs / 1e9:.4f} G) [1 MAC = 1 multiply-add]")
    print(f"  Stage 1 (AMGN):   {amgn_macs:,} ({amgn_macs / 1e9:.4f} G)")
    print(f"  Stage 2 (RUNet):  {runet_macs:,} ({runet_macs / 1e9:.4f} G)")
    print(f"FLOPs (PyTorch):    {total_flops:,} ({total_flops / 1e9:.4f} G) [FlopCounterMode: 1 MAC = 2 FLOPs]")
    print(f"Avg latency:        {avg_ms:.2f} ms")
    print("Paper reference:    1.367M params, 9.506G FLOPs, 16.78 ms (RTX 3090 @ 256x256)")


if __name__ == "__main__":
    main()
