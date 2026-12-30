import torch

from base_paper.losses import AMGNRUNetLoss


def test_losses_and_warmup_schedule() -> None:
    loss_fn = AMGNRUNetLoss(lambda_mask=0.2, mask_warmup_epochs=0)
    pred_img = torch.rand(2, 3, 16, 16, requires_grad=True)
    gt_img = torch.rand(2, 3, 16, 16)
    pred_mask = torch.rand(2, 1, 16, 16, requires_grad=True)
    gt_mask = torch.rand(2, 1, 16, 16)

    out = loss_fn(pred_img, gt_img, pred_mask, gt_mask, epoch=0)
    expected_total = out["recon_loss"] + 0.2 * out["mask_loss"]
    assert torch.allclose(out["total_loss"], expected_total)

    out["total_loss"].backward()
    assert pred_img.grad is not None and torch.isfinite(pred_img.grad).all()
    assert pred_mask.grad is not None and torch.isfinite(pred_mask.grad).all()

    warmup_fn = AMGNRUNetLoss(lambda_mask=0.2, mask_warmup_epochs=10, mask_warmup_start_weight=0.0)
    assert warmup_fn.get_mask_weight(0) == 0.0
    assert abs(warmup_fn.get_mask_weight(5) - 0.1) < 1e-6
    assert abs(warmup_fn.get_mask_weight(10) - 0.2) < 1e-6
