from pathlib import Path

import numpy as np
import torch
from PIL import Image

from base_paper.training import (
    build_dataloaders,
    get_accumulation_group_size,
    resolve_protocol,
)


def _write_dummy_rgb(path: Path, value: int, size: tuple[int, int] = (16, 16)) -> None:
    arr = np.full((size[1], size[0], 3), value, dtype=np.uint8)
    Image.fromarray(arr).save(path)


def test_accumulation_group_size_complete_and_incomplete() -> None:
    # 10 total steps with grad_accum_steps=4 -> groups of [4, 4, 2]
    sizes = [get_accumulation_group_size(s, total_steps=10, grad_accum_steps=4) for s in range(10)]
    assert sizes == [4, 4, 4, 4, 4, 4, 4, 4, 2, 2]

    # Exact multiple: 8 total steps with grad_accum_steps=4 -> groups of [4, 4]
    exact_sizes = [get_accumulation_group_size(s, total_steps=8, grad_accum_steps=4) for s in range(8)]
    assert exact_sizes == [4, 4, 4, 4, 4, 4, 4, 4]


def test_incomplete_accumulation_gradient_matches_full_group() -> None:
    torch.manual_seed(0)
    x = torch.randn(5, 4)
    y = torch.randn(5, 2)

    # Reference: single batch of last 2 samples (mean loss over 2 samples)
    ref_layer = torch.nn.Linear(4, 2)
    ref_loss = torch.nn.functional.l1_loss(ref_layer(x[3:5]), y[3:5])
    ref_loss.backward()

    # Accumulated: 2 micro-batches of size 1 normalized by actual_group_steps=2
    acc_layer = torch.nn.Linear(4, 2)
    acc_layer.load_state_dict(ref_layer.state_dict())
    group_size = get_accumulation_group_size(step=3, total_steps=5, grad_accum_steps=3)
    assert group_size == 2
    for idx in (3, 4):
        loss = torch.nn.functional.l1_loss(acc_layer(x[idx : idx + 1]), y[idx : idx + 1]) / group_size
        loss.backward()

    assert torch.allclose(ref_layer.weight.grad, acc_layer.weight.grad, atol=1e-6)
    assert torch.allclose(ref_layer.bias.grad, acc_layer.bias.grad, atol=1e-6)


def test_training_protocols_paper_full_and_shared_split(tmp_path: Path) -> None:
    hazy_dir = tmp_path / "hazy"
    clear_dir = tmp_path / "clear"
    hazy_dir.mkdir()
    clear_dir.mkdir()
    for i in range(10):
        _write_dummy_rgb(hazy_dir / f"img_{i:02d}.png", 150 + i)
        _write_dummy_rgb(clear_dir / f"img_{i:02d}.png", 50 + i)

    base_cfg = {
        "protocol": "paper_full",
        "seed": 42,
        "data": {
            "train_hazy_dir": str(hazy_dir),
            "train_clear_dir": str(clear_dir),
            "val_split_ratio": 0.1,
            "image_size": [16, 16],
            "num_workers": 0,
            "pin_memory": False,
        },
        "training": {"micro_batch_size": 2},
    }

    assert resolve_protocol(base_cfg) == "paper_full"
    train_loader, val_loader, counts = build_dataloaders(base_cfg)
    assert val_loader is None
    assert counts["discovered_pairs"] == 10
    assert counts["train_pairs"] == 10
    assert counts["val_pairs"] == 0
    assert len(train_loader.dataset) == 10

    shared_cfg = dict(base_cfg, protocol="shared_split")
    assert resolve_protocol(shared_cfg) == "shared_split"
    train_loader_s, val_loader_s, counts_s = build_dataloaders(shared_cfg)
    assert val_loader_s is not None
    assert counts_s["train_pairs"] == 9
    assert counts_s["val_pairs"] == 1
    assert len(train_loader_s.dataset) == 9
    assert len(val_loader_s.dataset) == 1
