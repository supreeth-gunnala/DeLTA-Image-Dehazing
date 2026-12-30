"""Loss functions for AMGN-RUNet: L1 reconstruction loss and Smooth L1 attention-guided loss."""

from __future__ import annotations

import torch
import torch.nn as nn


class AMGNRUNetLoss(nn.Module):
    """Paper loss function (Equations 8-10):
    L_total = L_recon + lambda * L_mask
    where L_recon = L1(I_pred, I_clear) and L_mask = SmoothL1(M_pred, M_gt).
    """

    def __init__(
        self,
        lambda_mask: float = 0.2,
        mask_warmup_epochs: int = 0,
        mask_warmup_start_weight: float = 0.0,
        smooth_l1_beta: float = 1.0,
    ) -> None:
        super().__init__()
        self.lambda_mask = lambda_mask
        self.mask_warmup_epochs = mask_warmup_epochs
        self.mask_warmup_start_weight = mask_warmup_start_weight

        self.recon_loss_fn = nn.L1Loss()
        self.mask_loss_fn = nn.SmoothL1Loss(beta=smooth_l1_beta)

    def get_mask_weight(self, epoch: int = 0) -> float:
        """Compute attention-loss weight for the current epoch (fixed 0.2 by default)."""
        if self.mask_warmup_epochs <= 0 or epoch >= self.mask_warmup_epochs:
            return self.lambda_mask
        progress = float(epoch) / float(self.mask_warmup_epochs)
        return self.mask_warmup_start_weight + progress * (
            self.lambda_mask - self.mask_warmup_start_weight
        )

    def forward(
        self,
        pred_image: torch.Tensor,
        gt_image: torch.Tensor,
        pred_mask: torch.Tensor,
        gt_mask: torch.Tensor,
        epoch: int = 0,
    ) -> dict[str, torch.Tensor]:
        recon_loss = self.recon_loss_fn(pred_image, gt_image)
        mask_loss = self.mask_loss_fn(pred_mask, gt_mask)
        mask_weight = self.get_mask_weight(epoch)
        total_loss = recon_loss + mask_weight * mask_loss
        return {
            "total_loss": total_loss,
            "recon_loss": recon_loss,
            "mask_loss": mask_loss,
            "mask_weight": torch.tensor(mask_weight, device=total_loss.device, dtype=total_loss.dtype),
        }
