from pathlib import Path

import numpy as np
from PIL import Image

from base_paper.dataset import (
    PairedDehazeDataset,
    discover_pairs_from_dirs,
    load_pairs_from_manifest,
    split_pairs,
)


def _write_dummy_rgb(path: Path, value: int, size: tuple[int, int] = (24, 24)) -> None:
    arr = np.full((size[1], size[0], 3), value, dtype=np.uint8)
    Image.fromarray(arr).save(path)


def test_dataset_matching_missing_and_split(tmp_path: Path) -> None:
    hazy_dir = tmp_path / "hazy"
    clear_dir = tmp_path / "clear"
    hazy_dir.mkdir()
    clear_dir.mkdir()

    # Exact match and stem match across extensions
    _write_dummy_rgb(hazy_dir / "img_01.png", 180)
    _write_dummy_rgb(clear_dir / "img_01.png", 80)
    _write_dummy_rgb(hazy_dir / "img_02.jpg", 190)
    _write_dummy_rgb(clear_dir / "img_02.png", 90)
    _write_dummy_rgb(hazy_dir / "img_03.jpeg", 200)
    _write_dummy_rgb(clear_dir / "img_03.jpeg", 100)
    # Missing clear
    _write_dummy_rgb(hazy_dir / "unpaired_hazy.png", 150)

    report = discover_pairs_from_dirs(hazy_dir, clear_dir)
    assert len(report.pairs) == 3
    assert report.missing_clear_for_hazy == ["unpaired_hazy.png"]
    assert report.missing_hazy_for_clear == []

    train_pairs, val_pairs = split_pairs(report.pairs, val_ratio=0.33, seed=42)
    assert len(train_pairs) == 2
    assert len(val_pairs) == 1

    ds = PairedDehazeDataset(report.pairs, image_size=(16, 16))
    sample = ds[0]
    assert sample["hazy"].shape == (3, 16, 16)
    assert sample["clear"].shape == (3, 16, 16)
    assert 0.0 <= float(sample["hazy"].min()) <= float(sample["hazy"].max()) <= 1.0


def test_manifest_loading(tmp_path: Path) -> None:
    h_path = tmp_path / "h.png"
    c_path = tmp_path / "c.png"
    _write_dummy_rgb(h_path, 200)
    _write_dummy_rgb(c_path, 100)
    manifest = tmp_path / "pairs.csv"
    manifest.write_text(f"pair_id,hazy_path,clear_path\np1,{h_path},{c_path}\n", encoding="utf-8")

    pairs = load_pairs_from_manifest(manifest)
    assert len(pairs) == 1
    assert pairs[0].pair_id == "p1"
