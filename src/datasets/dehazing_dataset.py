"""Paired-image dataset and collection utilities for DeLTA Image Dehazing.

Supports RESIDE-6K and Haze1k (thin, moderate, thick) as separate datasets,
with deterministic train/validation splitting, strict image verification,
and synchronized paired spatial augmentations.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import random
from typing import Callable, Iterable, List, Optional, Sequence, Tuple

from PIL import Image, UnidentifiedImageError
import torch
from torch.utils.data import Dataset
from torchvision.transforms import functional as TF

SUPPORTED_EXTENSIONS = {".jpg", ".jpeg", ".png"}


@dataclass(frozen=True)
class ImagePair:
    """Represents a matched hazy/clear image pair."""

    hazy_path: Path
    clear_path: Path
    pair_id: str


@dataclass(frozen=True)
class PairCollectionResult:
    """Result of scanning a dataset split for hazy/clear image pairs."""

    pairs: List[ImagePair]
    hazy_files: List[Path]
    clear_files: List[Path]
    missing_clear: List[Path]
    missing_hazy: List[Path]


class PairedRandomTransform:
    """Applies identical random crops and flips to a hazy/clear PIL image pair.

    Args:
        crop_size: Optional `(height, width)` or single `int` square crop size.
            If `None`, no random crop is applied.
        horizontal_flip_prob: Probability of applying a horizontal flip.
        vertical_flip_prob: Probability of applying a vertical flip.
        pad_if_needed: Whether to pad images smaller than `crop_size` using
            reflection padding before cropping.
    """

    def __init__(
        self,
        crop_size: Optional[int | Tuple[int, int]] = None,
        horizontal_flip_prob: float = 0.5,
        vertical_flip_prob: float = 0.0,
        pad_if_needed: bool = True,
    ) -> None:
        if isinstance(crop_size, int):
            if crop_size <= 0:
                raise ValueError(f"crop_size must be positive, got {crop_size}")
            self.crop_size: Optional[Tuple[int, int]] = (crop_size, crop_size)
        elif crop_size is not None:
            if len(crop_size) != 2 or crop_size[0] <= 0 or crop_size[1] <= 0:
                raise ValueError(f"crop_size must be positive (h, w), got {crop_size}")
            self.crop_size = (int(crop_size[0]), int(crop_size[1]))
        else:
            self.crop_size = None

        self.horizontal_flip_prob = horizontal_flip_prob
        self.vertical_flip_prob = vertical_flip_prob
        self.pad_if_needed = pad_if_needed

    def __call__(
        self,
        hazy_img: Image.Image,
        clear_img: Image.Image,
    ) -> Tuple[Image.Image, Image.Image]:
        """Apply identical spatial transforms to both PIL images."""
        if hazy_img.size != clear_img.size:
            raise ValueError(
                f"Hazy image size {hazy_img.size} does not match clear image size "
                f"{clear_img.size}."
            )

        if self.crop_size is not None:
            crop_h, crop_w = self.crop_size
            img_w, img_h = hazy_img.size

            if self.pad_if_needed and (img_w < crop_w or img_h < crop_h):
                pad_w = max(0, crop_w - img_w)
                pad_h = max(0, crop_h - img_h)
                padding = (0, 0, pad_w, pad_h)
                hazy_img = TF.pad(hazy_img, padding, padding_mode="reflect")
                clear_img = TF.pad(clear_img, padding, padding_mode="reflect")
                img_w, img_h = hazy_img.size

            if img_w < crop_w or img_h < crop_h:
                raise ValueError(
                    f"Image size {(img_h, img_w)} is smaller than crop_size "
                    f"{self.crop_size} and pad_if_needed=False."
                )

            top = random.randint(0, img_h - crop_h)
            left = random.randint(0, img_w - crop_w)
            hazy_img = TF.crop(hazy_img, top, left, crop_h, crop_w)
            clear_img = TF.crop(clear_img, top, left, crop_h, crop_w)

        if self.horizontal_flip_prob > 0.0 and random.random() < self.horizontal_flip_prob:
            hazy_img = TF.hflip(hazy_img)
            clear_img = TF.hflip(clear_img)

        if self.vertical_flip_prob > 0.0 and random.random() < self.vertical_flip_prob:
            hazy_img = TF.vflip(hazy_img)
            clear_img = TF.vflip(clear_img)

        return hazy_img, clear_img


def _list_image_files(directory: Path) -> List[Path]:
    """Return sorted image files in `directory` with supported extensions."""
    if not directory.exists():
        raise FileNotFoundError(f"Image directory does not exist: {directory}")
    if not directory.is_dir():
        raise NotADirectoryError(f"Expected a directory, got: {directory}")

    return sorted(
        path
        for path in directory.iterdir()
        if path.is_file() and path.suffix.lower() in SUPPORTED_EXTENSIONS
    )


def _match_by_key(
    hazy_files: Sequence[Path],
    clear_files: Sequence[Path],
    hazy_key_fn: Callable[[Path], str],
    clear_key_fn: Callable[[Path], str],
) -> PairCollectionResult:
    """Pair hazy and clear files deterministically using key extraction functions."""
    hazy_by_key = {}
    for path in hazy_files:
        key = hazy_key_fn(path)
        if key in hazy_by_key:
            raise ValueError(
                f"Duplicate hazy key '{key}' for files '{hazy_by_key[key]}' and '{path}'."
            )
        hazy_by_key[key] = path

    clear_by_key = {}
    for path in clear_files:
        key = clear_key_fn(path)
        if key in clear_by_key:
            raise ValueError(
                f"Duplicate clear key '{key}' for files '{clear_by_key[key]}' and '{path}'."
            )
        clear_by_key[key] = path

    matched_keys = sorted(set(hazy_by_key.keys()) & set(clear_by_key.keys()))
    missing_clear = [hazy_by_key[k] for k in sorted(set(hazy_by_key.keys()) - set(clear_by_key.keys()))]
    missing_hazy = [clear_by_key[k] for k in sorted(set(clear_by_key.keys()) - set(hazy_by_key.keys()))]

    pairs = [
        ImagePair(
            hazy_path=hazy_by_key[k],
            clear_path=clear_by_key[k],
            pair_id=k,
        )
        for k in matched_keys
    ]

    return PairCollectionResult(
        pairs=pairs,
        hazy_files=list(hazy_files),
        clear_files=list(clear_files),
        missing_clear=missing_clear,
        missing_hazy=missing_hazy,
    )


def _exact_filename_key(path: Path) -> str:
    """Return exact filename (case-preserving stem + lowercase extension)."""
    return f"{path.stem}{path.suffix.lower()}"


def _haze1k_key(path: Path, role: str) -> str:
    """Normalize Haze1k filenames, supporting both exact names and -inputs/-targets."""
    stem = path.stem
    suffix = path.suffix.lower()
    expected_tag = "-inputs" if role == "hazy" else "-targets"
    if stem.endswith(expected_tag):
        stem = stem[: -len(expected_tag)]
    return f"{stem}{suffix}"


def collect_reside6k_pairs(
    root_dir: str | Path = Path("data/raw/RESIDE-6K"),
    split: str = "train",
) -> PairCollectionResult:
    """Collect paired hazy/GT images for a RESIDE-6K split (`train` or `test`).

    Expected layout:
        `<root_dir>/<split>/hazy/`
        `<root_dir>/<split>/GT/`
    """
    if split not in {"train", "test"}:
        raise ValueError(f"RESIDE-6K split must be 'train' or 'test', got '{split}'.")

    split_dir = Path(root_dir) / split
    hazy_dir = split_dir / "hazy"
    clear_dir = split_dir / "GT"

    hazy_files = _list_image_files(hazy_dir)
    clear_files = _list_image_files(clear_dir)

    return _match_by_key(
        hazy_files=hazy_files,
        clear_files=clear_files,
        hazy_key_fn=_exact_filename_key,
        clear_key_fn=_exact_filename_key,
    )


def resolve_haze1k_split_dir(dataset_dir: str | Path, split: str) -> Path:
    """Resolve a Haze1k split directory, supporting both `val` and `valid`."""
    base = Path(dataset_dir)
    if split in {"val", "valid"}:
        for candidate in ("val", "valid"):
            candidate_dir = base / candidate
            if candidate_dir.is_dir():
                return candidate_dir
        raise FileNotFoundError(
            f"Neither 'val' nor 'valid' folder found under Haze1k dataset dir: {base}"
        )

    if split not in {"train", "test"}:
        raise ValueError(
            f"Haze1k split must be 'train', 'val', 'valid', or 'test', got '{split}'."
        )

    split_dir = base / split
    if not split_dir.is_dir():
        raise FileNotFoundError(f"Haze1k split directory does not exist: {split_dir}")
    return split_dir


def collect_haze1k_pairs(
    root_dir: str | Path = Path("data/raw/Haze1k"),
    subset: str = "Haze1k_thin",
    split: str = "train",
) -> PairCollectionResult:
    """Collect paired input/target images for a Haze1k subset and split.

    Args:
        root_dir: Root directory containing `Haze1k_thin`, `Haze1k_moderate`, `Haze1k_thick`.
        subset: One of `Haze1k_thin`, `Haze1k_moderate`, `Haze1k_thick`.
        split: One of `train`, `val`, `valid`, `test`.
    """
    valid_subsets = {"Haze1k_thin", "Haze1k_moderate", "Haze1k_thick"}
    if subset not in valid_subsets:
        raise ValueError(f"Haze1k subset must be one of {sorted(valid_subsets)}, got '{subset}'.")

    dataset_dir = Path(root_dir) / subset / "dataset"
    split_dir = resolve_haze1k_split_dir(dataset_dir, split)

    hazy_dir = split_dir / "input"
    clear_dir = split_dir / "target"

    hazy_files = _list_image_files(hazy_dir)
    clear_files = _list_image_files(clear_dir)

    return _match_by_key(
        hazy_files=hazy_files,
        clear_files=clear_files,
        hazy_key_fn=lambda p: _haze1k_key(p, role="hazy"),
        clear_key_fn=lambda p: _haze1k_key(p, role="clear"),
    )


def split_pairs_deterministically(
    pairs: Sequence[ImagePair],
    val_ratio: float = 0.1,
    seed: int = 42,
) -> Tuple[List[ImagePair], List[ImagePair]]:
    """Split pairs into deterministic `(train_pairs, val_pairs)` with a fixed seed."""
    if not 0.0 < val_ratio < 1.0:
        raise ValueError(f"val_ratio must be strictly between 0 and 1, got {val_ratio}.")
    if len(pairs) < 2:
        raise ValueError(f"Need at least 2 pairs to split, got {len(pairs)}.")

    ordered = sorted(pairs, key=lambda item: (item.pair_id, str(item.hazy_path)))
    rng = random.Random(seed)
    rng.shuffle(ordered)

    val_count = max(1, int(round(len(ordered) * val_ratio)))
    if val_count >= len(ordered):
        val_count = len(ordered) - 1

    val_pairs = ordered[:val_count]
    train_pairs = ordered[val_count:]
    return train_pairs, val_pairs


def load_rgb_image(path: Path) -> Image.Image:
    """Load an image from disk as RGB with clear error reporting."""
    if not path.exists():
        raise FileNotFoundError(f"Image file does not exist: {path}")
    if not path.is_file():
        raise IsADirectoryError(f"Expected an image file, got directory: {path}")

    try:
        with Image.open(path) as img:
            img.load()
            return img.convert("RGB")
    except (UnidentifiedImageError, OSError, ValueError) as exc:
        raise RuntimeError(f"Failed to load corrupted or invalid image '{path}': {exc}") from exc


class PairedDehazingDataset(Dataset):
    """PyTorch Dataset returning `(hazy_tensor, clear_tensor, metadata)` triples."""

    def __init__(
        self,
        pairs: Iterable[ImagePair],
        paired_transform: Optional[Callable[[Image.Image, Image.Image], Tuple[Image.Image, Image.Image]]] = None,
    ) -> None:
        self.pairs: List[ImagePair] = list(pairs)
        if not self.pairs:
            raise ValueError("PairedDehazingDataset requires at least one ImagePair.")
        self.paired_transform = paired_transform

    def __len__(self) -> int:
        return len(self.pairs)

    def __getitem__(self, index: int) -> Tuple[torch.Tensor, torch.Tensor, dict]:
        pair = self.pairs[index]
        hazy_img = load_rgb_image(pair.hazy_path)
        clear_img = load_rgb_image(pair.clear_path)

        if self.paired_transform is not None:
            hazy_img, clear_img = self.paired_transform(hazy_img, clear_img)

        hazy_tensor = TF.to_tensor(hazy_img)
        clear_tensor = TF.to_tensor(clear_img)

        metadata = {
            "pair_id": pair.pair_id,
            "hazy_path": str(pair.hazy_path),
            "clear_path": str(pair.clear_path),
        }
        return hazy_tensor, clear_tensor, metadata
