"""Two-step gradient-flow verification for MCGA-Net with zero-initialized output_conv."""

from __future__ import annotations

from pathlib import Path
import sys
from typing import Dict, List, Tuple

import torch
import torch.nn as nn

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.models import MCGA_Net


def summarize_module_grads(module: nn.Module) -> Tuple[int, int, float, bool]:
    """Return (total_param_tensors, nonzero_grad_tensors, max_abs_grad, all_finite)."""
    params = [p for p in module.parameters() if p.requires_grad]
    if not params:
        return 0, 0, 0.0, True

    nonzero = 0
    max_abs = 0.0
    all_finite = True

    for p in params:
        if p.grad is None:
            continue
        if not torch.isfinite(p.grad).all():
            all_finite = False
        g_max = float(p.grad.abs().max().item())
        max_abs = max(max_abs, g_max)
        if g_max > 0.0:
            nonzero += 1

    return len(params), nonzero, max_abs, all_finite


def inspect_groups(model: MCGA_Net, step_label: str) -> Dict[str, Tuple[int, int, float, bool]]:
    """Inspect gradient status for each requested architectural group."""
    groups: List[Tuple[str, nn.Module]] = [
        ("HazeCueExtractor (non-parametric)", model.cue_extractor),
        ("CueEncoder", model.cue_encoder),
        ("Encoder E1 (stem + enc1 + mod1)", nn.ModuleList([model.stem, model.enc1, model.mod1])),
        ("Encoder E2 (down1 + enc2 + mod2)", nn.ModuleList([model.down1, model.enc2, model.mod2])),
        ("Encoder E3 (down2 + enc3 + mod3)", nn.ModuleList([model.down2, model.enc3, model.mod3])),
        ("Encoder E4 (down3 + enc4 + mod4)", nn.ModuleList([model.down3, model.enc4, model.mod4])),
        ("GlobalContextBlock (+ bottleneck)", nn.ModuleList([model.down4, model.bottleneck_res, model.mod5, model.global_context])),
        ("Decoder D4 (128 -> 96)", model.dec4),
        ("Decoder D3 (96 -> 64)", model.dec3),
        ("Decoder D2 (64 -> 40)", model.dec2),
        ("Decoder D1 (40 -> 24)", model.dec1),
        ("Final output_conv", model.output_conv),
    ]

    print(f"\n=== {step_label} ===")
    results: Dict[str, Tuple[int, int, float, bool]] = {}
    for name, mod in groups:
        total, nonzero, max_abs, finite = summarize_module_grads(mod)
        results[name] = (total, nonzero, max_abs, finite)
        if total == 0:
            print(f"{name:38s} | params=0 (no trainable weights)")
        else:
            status = "NON-ZERO" if nonzero > 0 else "ZERO"
            fin_str = "finite" if finite else "NON-FINITE!"
            print(
                f"{name:38s} | {status:8s} ({nonzero}/{total} tensors) | "
                f"max|grad|={max_abs:.6e} | {fin_str}"
            )
    return results


def main() -> None:
    torch.manual_seed(123)
    model = MCGA_Net()
    model.train()

    x = torch.rand(1, 3, 128, 128)
    target = torch.rand(1, 3, 128, 128)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

    # Step 1: First forward + backward pass (output_conv is zero-initialized)
    optimizer.zero_grad()
    out1 = model(x)
    loss1 = torch.nn.functional.l1_loss(out1, target)
    loss1.backward()
    step1 = inspect_groups(model, f"Step 1 Backward (loss={loss1.item():.6f})")

    # Perform one Adam optimizer step
    optimizer.step()

    # Step 2: Second forward + backward pass (output_conv weights are now non-zero)
    optimizer.zero_grad()
    out2 = model(x)
    loss2 = torch.nn.functional.l1_loss(out2, target)
    loss2.backward()
    step2 = inspect_groups(model, f"Step 2 Backward after Adam step (loss={loss2.item():.6f})")

    # Verify all gradients are finite in both steps, and non-zero everywhere in Step 2
    all_finite = all(v[3] for v in step1.values()) and all(v[3] for v in step2.values())
    step2_nonzero = all(v[1] > 0 for v in step2.values() if v[0] > 0)

    print("\n=== SUMMARY ===")
    print(f"All gradients finite (Step 1 & 2): {'PASS' if all_finite else 'FAIL'}")
    print(f"Step 1 output_conv grad non-zero   : {'PASS' if step1['Final output_conv'][1] > 0 else 'FAIL'}")
    print(f"Step 2 all trainable groups active : {'PASS' if step2_nonzero else 'FAIL'}")

    overall = all_finite and (step1["Final output_conv"][1] > 0) and step2_nonzero
    print(f"OVERALL GRADIENT FLOW CHECK        : {'PASS' if overall else 'FAIL'}")


if __name__ == "__main__":
    main()
