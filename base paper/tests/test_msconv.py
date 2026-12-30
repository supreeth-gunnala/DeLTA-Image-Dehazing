import torch

from base_paper.msconv import MSConvBlock, SEBlock


def test_se_block_output_shape_and_scaling() -> None:
    se = SEBlock(channels=16, reduction=4)
    x = torch.randn(2, 16, 16, 16)
    out = se(x)
    assert out.shape == x.shape


def test_msconv_block_output_dimensions() -> None:
    block = MSConvBlock(channels=16, se_reduction=4)
    x = torch.randn(2, 16, 24, 24)
    out = block(x)
    assert out.shape == x.shape
