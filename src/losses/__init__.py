"""Loss functions and experimental loss presets for DeLTA Image Dehazing."""

from src.losses.advanced_losses import (
    LOSS_EXPERIMENTS,
    ColorConsistencyLoss,
    ConfigurableDehazingLoss,
    FrequencyDomainLoss,
    GradientConsistencyLoss,
    L1ReconstructionLoss,
    L2ReconstructionLoss,
    MSSSIMLoss,
    PerceptualLoss,
    is_perceptual_loss_available,
)
from src.losses.dehazing_losses import (
    CharbonnierLoss,
    CombinedDehazingLoss,
    EdgePreservationLoss,
    SSIMLoss,
)

__all__ = [
    "CharbonnierLoss",
    "ColorConsistencyLoss",
    "CombinedDehazingLoss",
    "ConfigurableDehazingLoss",
    "EdgePreservationLoss",
    "FrequencyDomainLoss",
    "GradientConsistencyLoss",
    "L1ReconstructionLoss",
    "L2ReconstructionLoss",
    "LOSS_EXPERIMENTS",
    "MSSSIMLoss",
    "PerceptualLoss",
    "SSIMLoss",
    "is_perceptual_loss_available",
]
