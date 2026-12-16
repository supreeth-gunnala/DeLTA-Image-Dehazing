"""Unified dataset registry for RESIDE-6K, Haze1k, and optional NH-HAZE."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional

from src.datasets.dehazing_dataset import (
    PairCollectionResult,
    _exact_filename_key,
    _list_image_files,
    _match_by_key,
    collect_haze1k_pairs,
    collect_reside6k_pairs,
)


@dataclass(frozen=True)
class DatasetSpec:
    name: str
    role: str  # 'primary_train_val_test' or 'external_eval'
    root_dir: Path
    available: bool
    splits: List[str]


def detect_nh_haze(root_dir: str | Path = Path("data/raw/NH-HAZE")) -> Optional[Path]:
    """Detect NH-HAZE dataset availability without assuming it exists."""
    for candidate in (Path(root_dir), Path("NH-HAZE"), Path("data/NH-HAZE")):
        if candidate.is_dir():
            return candidate
    return None


def collect_nh_haze_pairs(root_dir: str | Path) -> PairCollectionResult:
    """Collect NH-HAZE pairs if structured with hazy/GT or input/target subfolders."""
    root = Path(root_dir)
    for hazy_sub, clear_sub in (("hazy", "GT"), ("input", "target"), ("hazy", "clear")):
        h_dir = root / hazy_sub
        c_dir = root / clear_sub
        if h_dir.is_dir() and c_dir.is_dir():
            return _match_by_key(
                hazy_files=_list_image_files(h_dir),
                clear_files=_list_image_files(c_dir),
                hazy_key_fn=_exact_filename_key,
                clear_key_fn=_exact_filename_key,
            )
    raise FileNotFoundError(
        f"Could not find supported hazy/GT or input/target subfolders in NH-HAZE at {root}."
    )


class DatasetRegistry:
    """Common interface for registered dehazing datasets (kept strictly separate)."""

    def __init__(
        self,
        reside_root: str | Path = Path("RESIDE-6K"),
        haze1k_root: str | Path = Path("data/raw/Haze1k"),
        nh_haze_root: str | Path = Path("data/raw/NH-HAZE"),
    ) -> None:
        self.reside_root = Path(reside_root)
        self.haze1k_root = Path(haze1k_root)
        self.nh_haze_root = detect_nh_haze(nh_haze_root)

    def list_datasets(self) -> Dict[str, DatasetSpec]:
        specs: Dict[str, DatasetSpec] = {
            "reside6k": DatasetSpec(
                name="RESIDE-6K",
                role="primary_train_val_test",
                root_dir=self.reside_root,
                available=self.reside_root.is_dir(),
                splits=["train", "test"],
            ),
            "haze1k_thin": DatasetSpec(
                name="Haze1k_thin",
                role="external_eval",
                root_dir=self.haze1k_root / "Haze1k_thin",
                available=(self.haze1k_root / "Haze1k_thin").is_dir(),
                splits=["train", "val", "test"],
            ),
            "haze1k_moderate": DatasetSpec(
                name="Haze1k_moderate",
                role="external_eval",
                root_dir=self.haze1k_root / "Haze1k_moderate",
                available=(self.haze1k_root / "Haze1k_moderate").is_dir(),
                splits=["train", "val", "test"],
            ),
            "haze1k_thick": DatasetSpec(
                name="Haze1k_thick",
                role="external_eval",
                root_dir=self.haze1k_root / "Haze1k_thick",
                available=(self.haze1k_root / "Haze1k_thick").is_dir(),
                splits=["train", "val", "test"],
            ),
            "nh_haze": DatasetSpec(
                name="NH-HAZE",
                role="external_eval",
                root_dir=self.nh_haze_root if self.nh_haze_root is not None else Path("data/raw/NH-HAZE"),
                available=self.nh_haze_root is not None,
                splits=["all"] if self.nh_haze_root is not None else [],
            ),
        }
        return specs

    def collect_pairs(self, dataset_key: str, split: str) -> PairCollectionResult:
        key = dataset_key.lower()
        if key == "reside6k":
            return collect_reside6k_pairs(root_dir=self.reside_root, split=split)
        if key in {"haze1k_thin", "haze1k_moderate", "haze1k_thick"}:
            subset_map = {
                "haze1k_thin": "Haze1k_thin",
                "haze1k_moderate": "Haze1k_moderate",
                "haze1k_thick": "Haze1k_thick",
            }
            return collect_haze1k_pairs(
                root_dir=self.haze1k_root, subset=subset_map[key], split=split
            )
        if key == "nh_haze":
            if self.nh_haze_root is None:
                raise FileNotFoundError("NH-HAZE dataset is not available on disk.")
            return collect_nh_haze_pairs(self.nh_haze_root)
        raise ValueError(f"Unknown dataset key '{dataset_key}'.")
