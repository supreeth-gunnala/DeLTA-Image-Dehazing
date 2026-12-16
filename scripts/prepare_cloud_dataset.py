"""Cloud dataset discovery, verification, and manifest generation (Colab / Kaggle / Local)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Any, Dict

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.datasets import collect_haze1k_pairs, collect_reside6k_pairs
from src.experiments import generate_or_load_reside6k_split_manifest, verify_split_manifest
from src.utils import resolve_dataset_root

COLAB_KAGGLE_RESIDE_CANDIDATES = (
    "RESIDE-6K",
    "data/raw/RESIDE-6K",
    "/content/drive/MyDrive/DeLTA/RESIDE-6K",
    "/content/RESIDE-6K",
    "/kaggle/input/reside-6k/RESIDE-6K",
    "/kaggle/input/reside-6k",
)

COLAB_KAGGLE_HAZE1K_CANDIDATES = (
    "data/raw/Haze1k",
    "Haze1k",
    "/content/drive/MyDrive/DeLTA/Haze1k",
    "/content/Haze1k",
    "/kaggle/input/haze1k/Haze1k",
    "/kaggle/input/haze1k",
)


def main() -> None:
    parser = argparse.ArgumentParser(description="Verify RESIDE-6K and Haze1k for cloud training.")
    parser.add_argument("--reside-root", type=Path, default=None, help="Optional RESIDE-6K root override.")
    parser.add_argument("--haze1k-root", type=Path, default=None, help="Optional Haze1k root override.")
    parser.add_argument(
        "--split-manifest",
        type=Path,
        default=Path("outputs/experiments/splits/reside6k_split_seed42.json"),
    )
    parser.add_argument(
        "--output-manifest",
        type=Path,
        default=Path("outputs/dataset_audit/cloud_dataset_manifest.json"),
    )
    args = parser.parse_args()

    reside_root = resolve_dataset_root(
        args.reside_root, env_var="DELTA_RESIDE_ROOT", cloud_candidates=COLAB_KAGGLE_RESIDE_CANDIDATES
    )
    haze1k_root = resolve_dataset_root(
        args.haze1k_root, env_var="DELTA_HAZE1K_ROOT", cloud_candidates=COLAB_KAGGLE_HAZE1K_CANDIDATES
    )

    report: Dict[str, Any] = {
        "reside_root": str(reside_root),
        "haze1k_root": str(haze1k_root),
        "reside6k": {},
        "haze1k": {},
    }

    # Verify RESIDE-6K
    for split in ("train", "test"):
        try:
            col = collect_reside6k_pairs(reside_root, split=split)
            report["reside6k"][split] = {
                "hazy": len(col.hazy_files),
                "clear": len(col.clear_files),
                "matched": len(col.pairs),
                "missing_clear": len(col.missing_clear),
                "missing_hazy": len(col.missing_hazy),
            }
        except Exception as exc:
            report["reside6k"][split] = {"error": str(exc)}

    if "matched" in report["reside6k"].get("train", {}) and "matched" in report["reside6k"].get("test", {}):
        generate_or_load_reside6k_split_manifest(
            reside_root=reside_root,
            manifest_path=args.split_manifest,
            val_ratio=0.1,
            seed=42,
        )
        report["reside6k"]["split_verification"] = verify_split_manifest(args.split_manifest, reside_root)

    # Verify Haze1k (kept separate for external evaluation)
    for subset in ("Haze1k_thin", "Haze1k_moderate", "Haze1k_thick"):
        report["haze1k"][subset] = {}
        for split in ("train", "val", "test"):
            try:
                col = collect_haze1k_pairs(haze1k_root, subset=subset, split=split)
                report["haze1k"][subset][split] = {
                    "hazy": len(col.hazy_files),
                    "clear": len(col.clear_files),
                    "matched": len(col.pairs),
                    "missing_clear": [p.name for p in col.missing_clear],
                    "missing_hazy": [p.name for p in col.missing_hazy],
                }
            except Exception as exc:
                report["haze1k"][subset][split] = {"error": str(exc)}

    args.output_manifest.parent.mkdir(parents=True, exist_ok=True)
    with args.output_manifest.open("w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    print(json.dumps(report, indent=2))
    print(f"\nCloud dataset manifest saved to {args.output_manifest}")


if __name__ == "__main__":
    main()
