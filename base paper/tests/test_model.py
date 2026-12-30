from pathlib import Path

import torch

from base_paper.amgn import compute_ground_truth_attention_map
from base_paper.checkpoint import load_checkpoint, save_checkpoint
from base_paper.losses import AMGNRUNetLoss
from base_paper.model import AMGNRUNet


def _small_model() -> AMGNRUNet:
    return AMGNRUNet(
        in_channels=3,
        out_channels=3,
        amgn_channels=16,
        amgn_stem_blocks=2,
        ca_reduction_ratio=4,
        runet_channels=[16, 32, 64],
        msconv_se_reduction=4,
        skfusion_reduction=4,
    )


def test_full_model_forward_and_backprop() -> None:
    model = _small_model()
    criterion = AMGNRUNetLoss(lambda_mask=0.2)
    hazy = torch.rand(2, 3, 32, 32)
    clear = torch.rand(2, 3, 32, 32)
    m_gt = compute_ground_truth_attention_map(hazy, clear)

    out = model(hazy)
    assert out.dehazed.shape == (2, 3, 32, 32)
    assert out.attention_map.shape == (2, 1, 32, 32)

    losses = criterion(out.dehazed, clear, out.attention_map, m_gt)
    losses["total_loss"].backward()

    for name, param in model.named_parameters():
        if param.requires_grad:
            assert param.grad is not None, f"Missing gradient for {name}"
            assert torch.isfinite(param.grad).all(), f"Non-finite gradient for {name}"


def test_odd_image_dimensions_padding_and_cropping() -> None:
    model = _small_model()
    model.eval()
    hazy = torch.rand(1, 3, 37, 53)
    with torch.no_grad():
        out = model(hazy)
    assert out.dehazed.shape == (1, 3, 37, 53)
    assert out.attention_map.shape == (1, 1, 37, 53)


def test_checkpoint_save_and_resume(tmp_path: Path) -> None:
    model = _small_model()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=10)

    ckpt_path = tmp_path / "latest.pt"
    save_checkpoint(
        ckpt_path,
        model=model,
        optimizer=optimizer,
        scheduler=scheduler,
        epoch=5,
        best_metrics={"psnr": 25.5, "ssim": 0.91},
        config={"seed": 42},
    )

    restored_model = _small_model()
    restored_opt = torch.optim.Adam(restored_model.parameters(), lr=1e-4)
    restored_sched = torch.optim.lr_scheduler.CosineAnnealingLR(restored_opt, T_max=10)

    ckpt = load_checkpoint(
        ckpt_path,
        model=restored_model,
        optimizer=restored_opt,
        scheduler=restored_sched,
        restore_rng=True,
    )
    assert ckpt["epoch"] == 5
    assert ckpt["best_metrics"]["psnr"] == 25.5
    for p1, p2 in zip(model.parameters(), restored_model.parameters()):
        assert torch.allclose(p1, p2)
