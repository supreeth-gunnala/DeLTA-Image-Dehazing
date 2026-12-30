import torch

from base_paper.attention import AttentionBlock, ChannelAttention, MultiScalePixelAttention


def test_channel_attention_output_dimensions() -> None:
    ca = ChannelAttention(in_channels=3, out_channels=16, reduction_ratio=4, activation="relu")
    x = torch.randn(2, 3, 32, 32)
    out = ca(x)
    assert out.shape == (2, 16, 32, 32)


def test_mspa_output_dimensions_and_range() -> None:
    mspa = MultiScalePixelAttention(channels=16, out_channels=1, activation="prelu")
    x = torch.randn(2, 16, 32, 32)
    out = mspa(x)
    assert out.shape == (2, 1, 32, 32)
    assert float(out.min()) >= 0.0
    assert float(out.max()) <= 1.0


def test_attention_block_output_dimensions() -> None:
    block = AttentionBlock(in_channels=3, feature_channels=16, reduction_ratio=4)
    x = torch.randn(2, 3, 32, 32)
    out = block(x)
    assert out.shape == (2, 1, 32, 32)
    assert float(out.min()) >= 0.0
    assert float(out.max()) <= 1.0
