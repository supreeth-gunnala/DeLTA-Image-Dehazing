"""Paired hazy/clear dataset loading with verified filename/stem or CSV manifest matching."""

from __future__ import annotations

import csv
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset

IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg"}


@dataclass(frozen=True)
class ImagePair:
    """A verified hazy/clear image pair."""

    hazy_path: Path
    clear_path: Path
    pair_id: str


@dataclass
class PairDiscoveryReport:
    """Summary of pair discovery including missing and duplicate matches."""

    pairs: list[ImagePair]
    missing_clear_for_hazy: list[str]
    missing_hazy_for_clear: list[str]
    duplicate_hazy_stems: list[str]
    duplicate_clear_stems: list[str]


def _list_images(directory: Path) -> list[Path]:
    if not directory.exists():
        raise FileNotFoundError(
            f"Dataset directory does not exist: {directory}. "
            "Please verify your dataset path in the configuration or CLI arguments."
        )
    if not directory.is_dir():
        raise NotADirectoryError(f"Expected a directory at {directory}.")
    return sorted(
        p for p in directory.iterdir()
        if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
    )


def discover_pairs_from_dirs(hazy_dir: str | Path, clear_dir: str | Path) -> PairDiscoveryReport:
    """Pair hazy and clear images by exact filename first, then by stem, reporting issues."""
    hazy_root = Path(hazy_dir)
    clear_root = Path(clear_dir)

    hazy_files = _list_images(hazy_root)
    clear_files = _list_images(clear_root)

    clear_by_name: dict[str, Path] = {p.name: p for p in clear_files}
    hazy_by_stem: dict[str, list[Path]] = {}
    clear_by_stem: dict[str, list[Path]] = {}

    for p in hazy_files:
        hazy_by_stem.setdefault(p.stem, []).append(p)
    for p in clear_files:
        clear_by_stem.setdefault(p.stem, []).append(p)

    duplicate_hazy = sorted(stem for stem, paths in hazy_by_stem.items() if len(paths) > 1)
    duplicate_clear = sorted(stem for stem, paths in clear_by_stem.items() if len(paths) > 1)

    pairs: list[ImagePair] = []
    missing_clear: list[str] = []
    matched_clear_paths: set[Path] = set()

    for h_path in hazy_files:
        if h_path.stem in duplicate_hazy or h_path.stem in duplicate_clear:
            # Only allow exact filename match if stem has duplicates.
            c_path = clear_by_name.get(h_path.name)
            if c_path is None:
                missing_clear.append(h_path.name)
                continue
        else:
            c_path = clear_by_name.get(h_path.name)
            if c_path is None:
                stem_matches = clear_by_stem.get(h_path.stem, [])
                if len(stem_matches) == 1:
                    c_path = stem_matches[0]
                else:
                    missing_clear.append(h_path.name)
                    continue

        matched_clear_paths.add(c_path)
        pairs.append(ImagePair(hazy_path=h_path, clear_path=c_path, pair_id=h_path.stem))

    missing_hazy = sorted(p.name for p in clear_files if p not in matched_clear_paths)

    return PairDiscoveryReport(
        pairs=pairs,
        missing_clear_for_hazy=missing_clear,
        missing_hazy_for_clear=missing_hazy,
        duplicate_hazy_stems=duplicate_hazy,
        duplicate_clear_stems=duplicate_clear,
    )


def load_pairs_from_manifest(manifest_csv: str | Path) -> list[ImagePair]:
    """Load verified hazy/clear image pairs from a CSV manifest (columns: hazy_path, clear_path)."""
    csv_path = Path(manifest_csv)
    if not csv_path.is_file():
        raise FileNotFoundError(f"Manifest CSV not found: {csv_path}")

    pairs: list[ImagePair] = []
    with csv_path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        if not reader.fieldnames or "hazy_path" not in reader.fieldnames or "clear_path" not in reader.fieldnames:
            raise ValueError(
                f"Manifest {csv_path} must contain 'hazy_path' and 'clear_path' columns."
            )
        for row in reader:
            h_path = Path(row["hazy_path"])
            c_path = Path(row["clear_path"])
            if not h_path.is_file():
                raise FileNotFoundError(f"Hazy image listed in manifest not found: {h_path}")
            if not c_path.is_file():
                raise FileNotFoundError(f"Clear image listed in manifest not found: {c_path}")
            pair_id = row.get("pair_id") or h_path.stem
            pairs.append(ImagePair(hazy_path=h_path, clear_path=c_path, pair_id=pair_id))

    if not pairs:
        raise ValueError(f"Manifest CSV contains zero pairs: {csv_path}")
    return pairs


def split_pairs(
    pairs: list[ImagePair],
    val_ratio: float = 0.1,
    seed: int = 42,
) -> tuple[list[ImagePair], list[ImagePair]]:
    """Reproducibly split pairs into training and validation lists."""
    if not 0.0 < val_ratio < 1.0:
        raise ValueError(f"val_ratio must be in (0, 1), got {val_ratio}.")
    if len(pairs) < 2:
        raise ValueError("Need at least 2 pairs to create a train/validation split.")

    indices = list(range(len(pairs)))
    rng = random.Random(seed)
    rng.shuffle(indices)

    val_count = max(1, int(round(len(pairs) * val_ratio)))
    val_idx = set(indices[:val_count])
    train_pairs = [pairs[i] for i in range(len(pairs)) if i not in val_idx]
    val_pairs = [pairs[i] for i in range(len(pairs)) if i in val_idx]
    return train_pairs, val_pairs


def _pil_to_tensor(image: Image.Image) -> torch.Tensor:
    """Convert an RGB PIL image to a float32 tensor [3, H, W] in [0, 1]."""
    arr = np.asarray(image.convert("RGB"), dtype=np.float32) / 255.0
    return torch.from_numpy(arr).permute(2, 0, 1).contiguous()


class PairedDehazeDataset(Dataset):
    """Dataset of paired hazy and clear RGB images normalized to [0, 1]."""

    def __init__(
        self,
        pairs: list[ImagePair],
        image_size: tuple[int, int] | list[int] | None = (400, 400),
        random_horizontal_flip: bool = False,
        random_vertical_flip: bool = False,
    ) -> None:
        if not pairs:
            raise ValueError("PairedDehazeDataset received an empty list of image pairs.")
        self.pairs = pairs
        self.image_size = tuple(image_size) if image_size is not None else None
        self.random_horizontal_flip = random_horizontal_flip
        self.random_vertical_flip = random_vertical_flip

    def __len__(self) -> int:
        return len(self.pairs)

    def __getitem__(self, index: int) -> dict[str, Any]:
        pair = self.pairs[index]
        hazy_img = Image.open(pair.hazy_path).convert("RGB")
        clear_img = Image.open(pair.clear_path).convert("RGB")

        if self.image_size is not None:
            target_w, target_h = self.image_size[1], self.image_size[0]
            if hazy_img.size != (target_w, target_h):
                hazy_img = hazy_img.resize((target_w, target_h), Image.BICUBIC)
            if clear_img.size != (target_w, target_h):
                clear_img = clear_img.resize((target_w, target_h), Image.BICUBIC)

        if self.random_horizontal_flip and random.random() < 0.5:
            hazy_img = hazy_img.transpose(Image.FLIP_LEFT_RIGHT)
            clear_img = clear_img.transpose(Image.FLIP_LEFT_RIGHT)

        if self.random_vertical_flip and random.random() < 0.5:
            hazy_img = hazy_img.transpose(Image.FLIP_TOP_BOTTOM)
            clear_img = clear_img.transpose(Image.FLIP_TOP_BOTTOM)

        return {
            "hazy": _pil_to_tensor(hazy_img),
            "clear": _pil_to_tensor(clear_img),
            "pair_id": pair.pair_id,
            "hazy_path": str(pair.hazy_path),
            "clear_path": str(pair.clear_path),
        }
