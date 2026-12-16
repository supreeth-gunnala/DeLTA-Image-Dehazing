"""Internal feature and haze-cue visualization for MCGA-Net (with clean hook cleanup)."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import torch

from src.models import MCGA_Net


def _normalize_map(arr: np.ndarray) -> np.ndarray:
    mn, mx = float(arr.min()), float(arr.max())
    if mx - mn < 1e-8:
        return np.zeros_like(arr, dtype=np.float32)
    return ((arr - mn) / (mx - mn)).astype(np.float32)


@torch.no_grad()
def extract_mcga_internals(
    model: MCGA_Net,
    hazy: torch.Tensor,
    clear: Optional[torch.Tensor] = None,
) -> Dict[str, Any]:
    """Extract internal maps from `MCGA_Net` using temporary forward hooks."""
    if not isinstance(model, MCGA_Net):
        raise TypeError(f"Expected MCGA_Net instance, got {type(model).__name__}.")
    if hazy.ndim != 4 or hazy.shape[0] != 1 or hazy.shape[1] != 3:
        raise ValueError(f"Expected [1, 3, H, W] input tensor, got {tuple(hazy.shape)}.")

    was_training = model.training
    model.eval()

    captured: Dict[str, torch.Tensor] = {}
    handles: List[torch.utils.hooks.RemovableHandle] = []

    def _save_hook(name: str):
        def _fn(_mod, _inp, out):
            if isinstance(out, torch.Tensor):
                captured[name] = out.detach().cpu()
        return _fn

    try:
        if model.use_haze_cues and model.cue_extractor is not None and model.cue_encoder is not None:
            handles.append(model.cue_extractor.register_forward_hook(_save_hook("haze_cues")))
            handles.append(model.cue_encoder.register_forward_hook(_save_hook("cue_encoder")))

        if model.use_global_context:
            handles.append(model.global_context.register_forward_hook(_save_hook("global_context")))

        for dec_name in ("dec4", "dec3", "dec2", "dec1"):
            dec_mod = getattr(model, dec_name)
            handles.append(dec_mod.register_forward_hook(_save_hook(dec_name)))
            if getattr(dec_mod, "skip_gate", None) is not None:
                handles.append(dec_mod.skip_gate.register_forward_hook(_save_hook(f"{dec_name}_gate")))

        handles.append(model.output_conv.register_forward_hook(_save_hook("output_head")))

        restored = model(hazy).detach().cpu()
    finally:
        for h in handles:
            h.remove()
        if was_training:
            model.train()

    unavailable: List[str] = []
    maps: Dict[str, np.ndarray] = {}

    if "haze_cues" in captured:
        cues = captured["haze_cues"][0]
        maps["cue_luminance"] = cues[0].numpy()
        maps["cue_saturation"] = cues[1].numpy()
        maps["cue_local_contrast"] = cues[2].numpy()
        maps["cue_dark_channel"] = cues[3].numpy()
    else:
        unavailable.append("HazeCueExtractor (disabled in ablation)")

    if "cue_encoder" in captured:
        maps["cue_encoder_mean"] = _normalize_map(captured["cue_encoder"][0].abs().mean(dim=0).numpy())
    else:
        unavailable.append("CueEncoder (disabled in ablation)")

    if "global_context" in captured:
        maps["global_context_mean"] = _normalize_map(captured["global_context"][0].abs().mean(dim=0).numpy())
    else:
        unavailable.append("GlobalContextBlock (disabled in ablation)")

    for dec_name in ("dec4", "dec3", "dec2", "dec1"):
        if dec_name in captured:
            maps[f"{dec_name}_act_mean"] = _normalize_map(captured[dec_name][0].abs().mean(dim=0).numpy())
        gate_key = f"{dec_name}_gate"
        if gate_key in captured:
            maps[gate_key] = captured[gate_key][0].mean(dim=0).numpy()
        else:
            unavailable.append(f"{dec_name}.skip_gate (disabled in ablation)")

    if "output_head" in captured:
        if model.use_residual_output:
            maps["residual_map"] = _normalize_map(captured["output_head"][0].abs().mean(dim=0).numpy())
        else:
            unavailable.append("Residual map (use_residual_output=False)")

    if clear is not None:
        err = torch.abs(restored[0] - clear.detach().cpu()[0]).mean(dim=0).numpy()
        maps["error_map"] = err

    return {
        "restored": restored,
        "maps": maps,
        "unavailable": unavailable,
    }


def save_mcga_internals_figure(
    hazy: torch.Tensor,
    internals: Dict[str, Any],
    save_path: str | Path,
) -> Path:
    """Render available MCGA-Net internal maps into a multi-panel summary PNG."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out_path = Path(save_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    maps: Dict[str, np.ndarray] = internals["maps"]
    panels = [("Hazy Input", hazy[0].detach().cpu().clamp(0, 1).permute(1, 2, 0).numpy(), None)]
    panels.append(("Restored", internals["restored"][0].clamp(0, 1).permute(1, 2, 0).numpy(), None))
    for k, arr in maps.items():
        panels.append((k, arr, "viridis"))

    cols = 4
    rows = (len(panels) + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(3.5 * cols, 3.0 * rows), dpi=130)
    axes_flat = np.atleast_1d(axes).ravel()

    for ax, (title, img, cmap) in zip(axes_flat, panels):
        if cmap is None:
            ax.imshow(img)
        else:
            ax.imshow(img, cmap=cmap)
        ax.set_title(title, fontsize=9)
        ax.axis("off")

    for ax in axes_flat[len(panels) :]:
        ax.axis("off")

    fig.tight_layout()
    fig.savefig(out_path, dpi=130, bbox_inches="tight")
    plt.close(fig)
    return out_path
