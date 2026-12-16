"""Model complexity profiling utilities (parameters, size, MACs/FLOPs, latency, memory)."""

from __future__ import annotations

import time
from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn


def count_parameters(model: nn.Module) -> Tuple[int, int]:
    """Return `(total_parameters, trainable_parameters)`."""
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total, trainable


def estimate_model_size_mb(model: nn.Module) -> float:
    """Return total parameter and buffer storage size in megabytes (MiB)."""
    param_bytes = sum(p.numel() * p.element_size() for p in model.parameters())
    buffer_bytes = sum(b.numel() * b.element_size() for b in model.buffers())
    return float(param_bytes + buffer_bytes) / (1024.0 ** 2)


def measure_macs_and_flops(
    model: nn.Module,
    input_shape: Tuple[int, int, int, int] = (1, 3, 256, 256),
    device: Optional[torch.device] = None,
) -> Dict[str, object]:
    """Measure MACs and FLOPs via PyTorch forward hooks on Conv2d, Conv1d, and Linear layers.

    Counting convention:
        - Conv2d: `out_elements * (in_channels // groups) * kH * kW` MACs
        - Conv1d: `out_elements * (in_channels // groups) * kL` MACs
        - Linear: `batch_elements * in_features * out_features` MACs
        - FLOPs = 2 * MACs (multiply + accumulate).
        - Elementwise activations, normalizations, pooling, and interpolations are excluded.
    """
    target_device = device if device is not None else next(model.parameters()).device
    macs_total = 0
    handles = []

    def _conv2d_hook(mod: nn.Conv2d, _inp: tuple, out: torch.Tensor) -> None:
        nonlocal macs_total
        b, c_out, h_out, w_out = out.shape
        k_h, k_w = mod.kernel_size
        macs_per_elem = (mod.in_channels // mod.groups) * k_h * k_w
        macs_total += b * c_out * h_out * w_out * macs_per_elem

    def _conv1d_hook(mod: nn.Conv1d, _inp: tuple, out: torch.Tensor) -> None:
        nonlocal macs_total
        b, c_out, l_out = out.shape
        k_l = mod.kernel_size[0]
        macs_per_elem = (mod.in_channels // mod.groups) * k_l
        macs_total += b * c_out * l_out * macs_per_elem

    def _linear_hook(mod: nn.Linear, inp: tuple, _out: torch.Tensor) -> None:
        nonlocal macs_total
        x = inp[0]
        batch_elems = x.numel() // mod.in_features
        macs_total += batch_elems * mod.in_features * mod.out_features

    for m in model.modules():
        if isinstance(m, nn.Conv2d):
            handles.append(m.register_forward_hook(_conv2d_hook))
        elif isinstance(m, nn.Conv1d):
            handles.append(m.register_forward_hook(_conv1d_hook))
        elif isinstance(m, nn.Linear):
            handles.append(m.register_forward_hook(_linear_hook))

    was_training = model.training
    model.eval()
    try:
        dummy = torch.rand(input_shape, device=target_device)
        with torch.no_grad():
            _ = model(dummy)
    finally:
        for h in handles:
            h.remove()
        if was_training:
            model.train()

    flops_total = 2 * macs_total
    return {
        "macs": int(macs_total),
        "flops": int(flops_total),
        "gmacs": macs_total / 1e9,
        "gflops": flops_total / 1e9,
        "convention": "Conv2d/Conv1d/Linear multiply-accumulate ops; FLOPs = 2 * MACs",
    }


def measure_inference_latency(
    model: nn.Module,
    input_shape: Tuple[int, int, int, int] = (1, 3, 256, 256),
    device: Optional[torch.device] = None,
    warmup_runs: int = 3,
    timed_runs: int = 10,
) -> float:
    """Measure average forward-pass latency in milliseconds."""
    target_device = device if device is not None else next(model.parameters()).device
    dummy = torch.rand(input_shape, device=target_device)

    was_training = model.training
    model.eval()
    try:
        with torch.no_grad():
            for _ in range(warmup_runs):
                _ = model(dummy)
            if target_device.type == "cuda":
                torch.cuda.synchronize(target_device)

            start = time.perf_counter()
            for _ in range(timed_runs):
                _ = model(dummy)
            if target_device.type == "cuda":
                torch.cuda.synchronize(target_device)
            elapsed = time.perf_counter() - start
    finally:
        if was_training:
            model.train()

    return (elapsed / max(1, timed_runs)) * 1000.0


def measure_peak_memory_mb(
    model: nn.Module,
    input_shape: Tuple[int, int, int, int] = (1, 3, 256, 256),
    device: Optional[torch.device] = None,
) -> Optional[float]:
    """Measure peak CUDA memory allocation in MiB, or return None on CPU."""
    target_device = device if device is not None else next(model.parameters()).device
    if target_device.type != "cuda" or not torch.cuda.is_available():
        return None

    torch.cuda.reset_peak_memory_stats(target_device)
    dummy = torch.rand(input_shape, device=target_device)
    was_training = model.training
    model.eval()
    try:
        with torch.no_grad():
            _ = model(dummy)
        torch.cuda.synchronize(target_device)
        peak_bytes = torch.cuda.max_memory_allocated(target_device)
    finally:
        if was_training:
            model.train()

    return float(peak_bytes) / (1024.0 ** 2)


def profile_model(
    model: nn.Module,
    input_shape: Tuple[int, int, int, int] = (1, 3, 256, 256),
    device: Optional[torch.device] = None,
    warmup_runs: int = 3,
    timed_runs: int = 10,
) -> Dict[str, object]:
    """Return a complete complexity profile for `model`."""
    total_params, trainable_params = count_parameters(model)
    size_mb = estimate_model_size_mb(model)
    ops = measure_macs_and_flops(model, input_shape=input_shape, device=device)
    latency_ms = measure_inference_latency(
        model,
        input_shape=input_shape,
        device=device,
        warmup_runs=warmup_runs,
        timed_runs=timed_runs,
    )
    peak_mem_mb = measure_peak_memory_mb(model, input_shape=input_shape, device=device)

    return {
        "input_shape": list(input_shape),
        "total_params": total_params,
        "trainable_params": trainable_params,
        "model_size_mb": size_mb,
        "macs": ops["macs"],
        "flops": ops["flops"],
        "gmacs": ops["gmacs"],
        "gflops": ops["gflops"],
        "ops_convention": ops["convention"],
        "avg_latency_ms": latency_ms,
        "peak_memory_mb": peak_mem_mb,
    }
