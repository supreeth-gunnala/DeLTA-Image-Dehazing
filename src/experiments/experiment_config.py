"""Experiment configuration validation and deterministic RESIDE-6K split manifest."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Tuple

from src.datasets.dehazing_dataset import (
    ImagePair,
    collect_reside6k_pairs,
    split_pairs_deterministically,
)

REQUIRED_TOP_LEVEL_KEYS = (
    "experiment_name",
    "seed",
    "data",
    "model",
    "loss",
    "optimizer",
    "scheduler",
    "training",
    "evaluation",
    "paths",
)


def load_experiment_config(config_path: str | Path) -> Dict[str, Any]:
    """Load and validate an experiment JSON configuration."""
    path = Path(config_path)
    if not path.is_file():
        raise FileNotFoundError(f"Experiment config not found: {path}")
    with path.open("r", encoding="utf-8") as f:
        config = json.load(f)
    validate_experiment_config(config)
    return config


def validate_experiment_config(config: Dict[str, Any]) -> None:
    """Validate that an experiment config defines all required sections."""
    if not isinstance(config, dict):
        raise TypeError(f"Config must be a dict, got {type(config).__name__}.")
    missing = [k for k in REQUIRED_TOP_LEVEL_KEYS if k not in config]
    if missing:
        raise ValueError(f"Experiment config missing required keys: {missing}")
    if "name" not in config["model"]:
        raise ValueError("Experiment config 'model' section must define 'name'.")
    if "reside_root" not in config["data"]:
        raise ValueError("Experiment config 'data' section must define 'reside_root'.")


def generate_or_load_reside6k_split_manifest(
    reside_root: str | Path = Path("RESIDE-6K"),
    manifest_path: str | Path = Path("outputs/experiments/splits/reside6k_split_seed42.json"),
    val_ratio: float = 0.1,
    seed: int = 42,
) -> Dict[str, Any]:
    """Generate (or load if existing) the deterministic RESIDE-6K split manifest."""
    m_path = Path(manifest_path)
    if m_path.is_file():
        with m_path.open("r", encoding="utf-8") as f:
            return json.load(f)

    root = Path(reside_root)
    train_col = collect_reside6k_pairs(root_dir=root, split="train")
    test_col = collect_reside6k_pairs(root_dir=root, split="test")

    train_pairs, val_pairs = split_pairs_deterministically(
        train_col.pairs, val_ratio=val_ratio, seed=seed
    )

    manifest = {
        "dataset": "RESIDE-6K",
        "reside_root": str(root),
        "seed": int(seed),
        "val_ratio": float(val_ratio),
        "counts": {
            "train": len(train_pairs),
            "val": len(val_pairs),
            "test": len(test_col.pairs),
        },
        "train_ids": [p.pair_id for p in train_pairs],
        "val_ids": [p.pair_id for p in val_pairs],
        "test_ids": [p.pair_id for p in test_col.pairs],
    }

    m_path.parent.mkdir(parents=True, exist_ok=True)
    with m_path.open("w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)
    return manifest


def load_pairs_from_manifest(
    manifest_path: str | Path,
    reside_root: str | Path,
) -> Tuple[List[ImagePair], List[ImagePair], List[ImagePair]]:
    """Reconstruct `(train_pairs, val_pairs, test_pairs)` from a saved split manifest."""
    with Path(manifest_path).open("r", encoding="utf-8") as f:
        manifest = json.load(f)

    root = Path(reside_root)
    train_col = collect_reside6k_pairs(root_dir=root, split="train")
    test_col = collect_reside6k_pairs(root_dir=root, split="test")

    train_map = {p.pair_id: p for p in train_col.pairs}
    test_map = {p.pair_id: p for p in test_col.pairs}

    train_pairs = [train_map[pid] for pid in manifest["train_ids"]]
    val_pairs = [train_map[pid] for pid in manifest["val_ids"]]
    test_pairs = [test_map[pid] for pid in manifest["test_ids"]]
    return train_pairs, val_pairs, test_pairs


def verify_split_manifest(
    manifest_path: str | Path,
    reside_root: str | Path,
) -> Dict[str, Any]:
    """Verify zero train/val/test leakage and full file existence on disk."""
    with Path(manifest_path).open("r", encoding="utf-8") as f:
        manifest = json.load(f)

    train_set = set(manifest["train_ids"])
    val_set = set(manifest["val_ids"])
    test_set = set(manifest["test_ids"])

    # Note: RESIDE-6K train uses filenames like 1.jpg while test uses 0001_0.8_0.2.jpg,
    # and we also verify physical file paths have zero overlap.
    train_pairs, val_pairs, test_pairs = load_pairs_from_manifest(manifest_path, reside_root)
    train_paths = {p.hazy_path.resolve() for p in train_pairs}
    val_paths = {p.hazy_path.resolve() for p in val_pairs}
    test_paths = {p.hazy_path.resolve() for p in test_pairs}

    if len(train_set) != len(manifest["train_ids"]):
        raise AssertionError("Duplicate IDs found in train split.")
    if len(val_set) != len(manifest["val_ids"]):
        raise AssertionError("Duplicate IDs found in val split.")
    if train_set & val_set:
        raise AssertionError(f"Train/val overlap detected: {len(train_set & val_set)} items.")
    if train_paths & test_paths:
        raise AssertionError("Train/test path overlap detected.")
    if val_paths & test_paths:
        raise AssertionError("Val/test path overlap detected.")

    for p in (*train_pairs, *val_pairs, *test_pairs):
        if not p.hazy_path.is_file():
            raise FileNotFoundError(f"Missing hazy file: {p.hazy_path}")
        if not p.clear_path.is_file():
            raise FileNotFoundError(f"Missing clear GT file: {p.clear_path}")

    return {
        "train_count": len(train_pairs),
        "val_count": len(val_pairs),
        "test_count": len(test_pairs),
        "train_val_overlap": 0,
        "train_test_overlap": 0,
        "val_test_overlap": 0,
        "all_files_verified": True,
    }
