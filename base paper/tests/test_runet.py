import torch

from base_paper.runet import RUNet, SKFusion


def test_skfusion_different_input_channel_counts() -> None:
    fusion = SKFusion(skip_channels=24, dec_channels=16, reduction=4)
    x1 = torch.randn(2, 24, 16, 16)
    x2 = torch.randn(2, 16, 16, 16)
    out = fusion(x1, x2)
    assert out.shape == (2, 16, 16, 16)


def test_runet_output_dimensions() -> None:
    net = RUNet(in_channels=16, out_channels=3, channels=[16, 32, 64], se_reduction=4, skfusion_reduction=4)
    x = torch.randn(2, 16, 32, 32)
    out = net(x)
    assert out.shape == (2, 3, 32, 32)
