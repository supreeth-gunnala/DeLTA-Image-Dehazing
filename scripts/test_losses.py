"""Verification script for dehazing loss functions and MCGA_Net integration."""

from __future__ import annotations

from pathlib import Path
import sys
from typing import Dict, List, Tuple

import torch
import torch.nn as nn

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.losses import (
    CharbonnierLoss,
    CombinedDehazingLoss,
    EdgePreservationLoss,
    SSIMLoss,
)
from src.models import MCGA_Net


def test_individual_and_combined_losses() -> None:
    torch.manual_seed(42)
    target = torch.rand(2, 3, 64, 64)
    identical = target.clone()
    random_pred = torch.rand(2, 3, 64, 64)

    charb = CharbonnierLoss(eps=1e-3)
    ssim = SSIMLoss()
    edge = EdgePreservationLoss()
    combined = CombinedDehazingLoss()

    # 1. Identical prediction and target
    l_c_id = charb(identical, target)
    l_s_id = ssim(identical, target)
    l_e_id = edge(identical, target)
    l_tot_id, comps_id = combined(identical, target, return_components=True)

    assert torch.isclose(l_c_id, torch.tensor(1e-3), atol=1e-6), f"Unexpected Charbonnier identical: {l_c_id}"
    assert torch.isclose(l_s_id, torch.tensor(0.0), atol=1e-5), f"Unexpected SSIM identical: {l_s_id}"
    assert torch.isclose(l_e_id, torch.tensor(0.0), atol=1e-6), f"Unexpected Edge identical: {l_e_id}"
    assert torch.isfinite(l_tot_id) and set(comps_id.keys()) == {"charbonnier", "ssim", "edge", "total"}
    print(
        f"[PASS] Identical inputs: Charbonnier={l_c_id.item():.6f}, "
        f"SSIM={l_s_id.item():.6f}, Edge={l_e_id.item():.6f}, Total={l_tot_id.item():.6f}"
    )

    # 2. Random prediction and target + standalone backward pass
    for name, loss_fn in [
        ("CharbonnierLoss", charb),
        ("SSIMLoss", ssim),
        ("EdgePreservationLoss", edge),
        ("CombinedDehazingLoss", combined),
    ]:
        pred = random_pred.clone().detach().requires_grad_(True)
        loss_val = loss_fn(pred, target)
        assert torch.isfinite(loss_val) and loss_val.item() > 0.0, f"{name} invalid: {loss_val}"
        loss_val.backward()
        assert pred.grad is not None and torch.isfinite(pred.grad).all(), f"{name} non-finite grad"
        assert pred.grad.abs().max().item() > 0.0, f"{name} produced zero grad"
        print(f"[PASS] {name:22s}: loss={loss_val.item():.6f}, max|grad|={pred.grad.abs().max().item():.6e}")

    # Verify default scalar return vs component return
    scalar_total = combined(random_pred, target)
    dict_total, comps = combined(random_pred, target, return_components=True)
    assert torch.isclose(scalar_total, dict_total)
    print(
        f"[PASS] Combined components: charb={comps['charbonnier'].item():.6f}, "
        f"ssim={comps['ssim'].item():.6f}, edge={comps['edge'].item():.6f}, "
        f"total={comps['total'].item():.6f}"
    )


def _max_grad_for_module(module: nn.Module) -> Tuple[int, int, float, bool]:
    params = [p for p in module.parameters() if p.requires_grad]
    nonzero = 0
    max_abs = 0.0
    all_finite = True
    for p in params:
        if p.grad is None:
            continue
        if not torch.isfinite(p.grad).all():
            all_finite = False
        g = float(p.grad.abs().max().item())
        max_abs = max(max_abs, g)
        if g > 0.0:
            nonzero += 1
    return len(params), nonzero, max_abs, all_finite


def test_mcga_net_loss_integration() -> None:
    torch.manual_seed(7)
    model = MCGA_Net()
    model.train()
    criterion = CombinedDehazingLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

    x = torch.rand(1, 3, 128, 128)
    target = torch.rand(1, 3, 128, 128)

    groups: List[Tuple[str, nn.Module]] = [
        ("CueEncoder", model.cue_encoder),
        ("Encoder E1", nn.ModuleList([model.stem, model.enc1, model.mod1])),
        ("Encoder E2", nn.ModuleList([model.down1, model.enc2, model.mod2])),
        ("Encoder E3", nn.ModuleList([model.down2, model.enc3, model.mod3])),
        ("Encoder E4", nn.ModuleList([model.down3, model.enc4, model.mod4])),
        ("GlobalContextBlock", nn.ModuleList([model.down4, model.bottleneck_res, model.mod5, model.global_context])),
        ("Decoders D4-D1", nn.ModuleList([model.dec4, model.dec3, model.dec2, model.dec1])),
        ("Final output_conv", model.output_conv),
    ]

    # Step 1: First forward & backward pass
    optimizer.zero_grad()
    out1 = model(x)
    loss1, comps1 = criterion(out1, target, return_components=True)
    loss1.backward()

    print(
        f"\n[MCGA_Net Step 1] total={loss1.item():.6f} "
        f"(charb={comps1['charbonnier'].item():.6f}, ssim={comps1['ssim'].item():.6f}, edge={comps1['edge'].item():.6f})"
    )
    step1_stats: Dict[str, Tuple[int, int, float, bool]] = {}
    for name, mod in groups:
        total, nz, max_g, fin = _max_grad_for_module(mod)
        step1_stats[name] = (total, nz, max_g, fin)
        assert fin, f"Non-finite gradient in {name} at Step 1"
        print(f"  {name:20s}: {nz}/{total} non-zero, max|grad|={max_g:.6e}")

    assert step1_stats["Final output_conv"][1] > 0, "Expected non-zero grad on output_conv at Step 1"

    # Perform one Adam optimizer update
    optimizer.step()

    # Step 2: Second forward & backward pass
    optimizer.zero_grad()
    out2 = model(x)
    loss2, comps2 = criterion(out2, target, return_components=True)
    loss2.backward()

    print(
        f"\n[MCGA_Net Step 2] total={loss2.item():.6f} "
        f"(charb={comps2['charbonnier'].item():.6f}, ssim={comps2['ssim'].item():.6f}, edge={comps2['edge'].item():.6f})"
    )
    for name, mod in groups:
        total, nz, max_g, fin = _max_grad_for_module(mod)
        assert fin, f"Non-finite gradient in {name} at Step 2"
        assert nz > 0, f"Expected non-zero gradient in {name} at Step 2, got 0/{total}"
        print(f"  {name:20s}: {nz}/{total} non-zero, max|grad|={max_g:.6e}")

    print("\n[PASS] MCGA_Net + CombinedDehazingLoss two-step gradient flow verified.")


if __name__ == "__main__":
    test_individual_and_combined_losses()
    test_mcga_net_loss_integration()
