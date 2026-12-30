import torch

from base_paper.amgn import (
    AMGN,
    apply_attention_guidance,
    compute_ground_truth_attention_map,
    select_guidance_map,
)


def test_ground_truth_attention_map_calculation_and_range() -> None:
    hazy = torch.tensor(
        [[[[0.8, 0.2], [0.5, 0.5]], [[0.6, 0.2], [0.5, 0.5]], [[0.4, 0.2], [0.5, 0.5]]]]
    )
    clear = torch.full_like(hazy, 0.2)
    m_gt = compute_ground_truth_attention_map(hazy, clear, epsilon=1e-6)
    assert m_gt.shape == (1, 1, 2, 2)
    assert float(m_gt.min()) >= 0.0
    assert float(m_gt.max()) <= 1.0
    # Pixel (0, 0) has maximum luminance difference, pixel (0, 1) has zero difference
    assert float(m_gt[0, 0, 0, 0]) > 0.99
    assert float(m_gt[0, 0, 0, 1]) < 1e-4


def test_attention_guidance_equation_3() -> None:
    feat = torch.ones(1, 4, 8, 8)
    mask = torch.full((1, 1, 8, 8), 0.5)
    alpha = torch.tensor([0.4])
    out = apply_attention_guidance(feat, mask, alpha)
    expected = (1.0 - 0.4) * 1.0 + 0.4 * 0.5
    assert torch.allclose(out, torch.full_like(feat, expected))


def test_amgn_output_dimensions() -> None:
    amgn = AMGN(in_channels=3, feature_channels=16, stem_blocks=3, reduction_ratio=4)
    x = torch.rand(2, 3, 32, 32)
    att_map, guided_feat, alpha = amgn(x)
    assert att_map.shape == (2, 1, 32, 32)
    assert guided_feat.shape == (2, 16, 32, 32)
    assert 0.0 <= float(alpha.item()) <= 1.0
    assert float(att_map.detach().min()) >= 0.0
    assert float(att_map.detach().max()) <= 1.0


def test_select_guidance_map_inference_never_uses_gt() -> None:
    pred = torch.full((1, 1, 8, 8), 0.25)
    gt = torch.full((1, 1, 8, 8), 0.90)

    # Inference always uses predicted map regardless of mode
    assert torch.allclose(select_guidance_map(pred, gt, is_training=False, guidance_mode="predicted"), pred)
    assert torch.allclose(select_guidance_map(pred, gt, is_training=False, guidance_mode="gt_during_training"), pred)
    assert torch.allclose(select_guidance_map(pred, gt, is_training=False, guidance_mode="blended"), pred)

    # Training 'predicted' mode uses pred; 'gt_during_training' uses gt
    assert torch.allclose(select_guidance_map(pred, gt, is_training=True, guidance_mode="predicted"), pred)
    assert torch.allclose(select_guidance_map(pred, gt, is_training=True, guidance_mode="gt_during_training"), gt)
