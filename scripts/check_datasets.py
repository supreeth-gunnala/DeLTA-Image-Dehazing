"""Dataset validation script for DeLTA Image Dehazing.

Validates RESIDE-6K and Haze1k (thin, moderate, thick) independently without
modifying any dataset files or merging datasets. Reports counts, matched pairs,
missing counterparts, image dimensions, dimension mismatches, and loading errors.
"""

from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path
import sys
from typing import Dict, List, Tuple

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.datasets.dehazing_dataset import (
    PairCollectionResult,
    PairedDehazingDataset,
    PairedRandomTransform,
    collect_haze1k_pairs,
    collect_reside6k_pairs,
    load_rgb_image,
    split_pairs_deterministically,
)


def inspect_collection(label: str, result: PairCollectionResult) -> Dict[str, object]:
    """Validate all images in a PairCollectionResult and print a summary."""
    hazy_sizes: Counter[Tuple[int, int]] = Counter()
    clear_sizes: Counter[Tuple[int, int]] = Counter()
    size_mismatches: List[str] = []
    load_errors: List[str] = []

    for pair in result.pairs:
        h_size = None
        c_size = None
        try:
            h_img = load_rgb_image(pair.hazy_path)
            h_size = h_img.size
            hazy_sizes[h_size] += 1
        except Exception as exc:
            load_errors.append(f"Hazy image error ({pair.hazy_path}): {exc}")

        try:
            c_img = load_rgb_image(pair.clear_path)
            c_size = c_img.size
            clear_sizes[c_size] += 1
        except Exception as exc:
            load_errors.append(f"Clear image error ({pair.clear_path}): {exc}")

        if h_size is not None and c_size is not None and h_size != c_size:
            size_mismatches.append(
                f"{pair.pair_id}: hazy={h_size} vs clear={c_size}"
            )

    for path in result.missing_clear:
        try:
            img = load_rgb_image(path)
            hazy_sizes[img.size] += 1
        except Exception as exc:
            load_errors.append(f"Unmatched hazy image error ({path}): {exc}")

    for path in result.missing_hazy:
        try:
            img = load_rgb_image(path)
            clear_sizes[img.size] += 1
        except Exception as exc:
            load_errors.append(f"Unmatched clear image error ({path}): {exc}")

    print(f"\n=== {label} ===")
    print(f"Hazy images found : {len(result.hazy_files)}")
    print(f"Clear images found: {len(result.clear_files)}")
    print(f"Matched pairs     : {len(result.pairs)}")
    print(f"Missing clear     : {len(result.missing_clear)}")
    if result.missing_clear:
        print(f"  -> Unmatched hazy files : {[p.name for p in result.missing_clear]}")
    print(f"Missing hazy      : {len(result.missing_hazy)}")
    if result.missing_hazy:
        print(f"  -> Unmatched clear files: {[p.name for p in result.missing_hazy]}")

    print(f"Hazy dimensions (W x H) : {dict(hazy_sizes)}")
    print(f"Clear dimensions (W x H): {dict(clear_sizes)}")
    print(f"Pair size mismatches    : {len(size_mismatches)}")
    if size_mismatches:
        for msg in size_mismatches[:10]:
            print(f"  -> {msg}")
    print(f"Image loading errors    : {len(load_errors)}")
    if load_errors:
        for err in load_errors[:10]:
            print(f"  -> {err}")

    return {
        "pairs": len(result.pairs),
        "missing_clear": len(result.missing_clear),
        "missing_hazy": len(result.missing_hazy),
        "size_mismatches": len(size_mismatches),
        "load_errors": len(load_errors),
    }


def smoke_test_dataset(label: str, result: PairCollectionResult) -> None:
    """Verify PairedDehazingDataset, paired transforms, and deterministic split."""
    if len(result.pairs) < 2:
        print(f"[SmokeTest] Skipped {label}: fewer than 2 matched pairs.")
        return

    train_a, val_a = split_pairs_deterministically(result.pairs, val_ratio=0.1, seed=42)
    train_b, val_b = split_pairs_deterministically(result.pairs, val_ratio=0.1, seed=42)
    assert train_a == train_b and val_a == val_b, "Split was not deterministic!"

    transform = PairedRandomTransform(crop_size=128, horizontal_flip_prob=0.5)
    ds = PairedDehazingDataset(train_a, paired_transform=transform)
    hazy_t, clear_t, meta = ds[0]
    assert hazy_t.shape == (3, 128, 128), f"Unexpected hazy tensor shape: {hazy_t.shape}"
    assert clear_t.shape == (3, 128, 128), f"Unexpected clear tensor shape: {clear_t.shape}"
    print(
        f"[SmokeTest] {label}: deterministic split "
        f"(train={len(train_a)}, val={len(val_a)}), sample tensor={tuple(hazy_t.shape)}, "
        f"pair_id={meta['pair_id']}"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Validate RESIDE-6K and Haze1k datasets.")
    parser.add_argument(
        "--reside-root",
        type=Path,
        default=Path("data/raw/RESIDE-6K"),
        help="Path to RESIDE-6K root directory.",
    )
    parser.add_argument(
        "--haze1k-root",
        type=Path,
        default=Path("data/raw/Haze1k"),
        help="Path to Haze1k root directory.",
    )
    args = parser.parse_args()

    print("========================================")
    print("DeLTA Image Dehazing - Dataset Check")
    print("========================================")

    # 1. RESIDE-6K
    reside_roots: List[Tuple[str, Path]] = [("RESIDE-6K (configured)", args.reside_root)]
    fallback_reside = Path("RESIDE-6K")
    if args.reside_root != fallback_reside and fallback_reside.is_dir():
        reside_roots.append(("RESIDE-6K (project root)", fallback_reside))

    for root_label, r_root in reside_roots:
        for split in ("train", "test"):
            label = f"{root_label} / {split}"
            try:
                res = collect_reside6k_pairs(root_dir=r_root, split=split)
                inspect_collection(label, res)
                if split == "train":
                    smoke_test_dataset(label, res)
            except Exception as exc:
                print(f"\n=== {label} ===")
                print(f"ERROR: {exc}")

    # 2. Haze1k (kept separate from RESIDE-6K)
    for subset in ("Haze1k_thin", "Haze1k_moderate", "Haze1k_thick"):
        for split in ("train", "val", "test"):
            label = f"Haze1k / {subset} / {split}"
            try:
                res = collect_haze1k_pairs(
                    root_dir=args.haze1k_root,
                    subset=subset,
                    split=split,
                )
                inspect_collection(label, res)
                if split == "train":
                    smoke_test_dataset(label, res)
            except Exception as exc:
                print(f"\n=== {label} ===")
                print(f"ERROR: {exc}")


if __name__ == "__main__":
    main()
