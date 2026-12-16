"""Centralized reproducibility and cloud dataset path resolution utilities."""

from __future__ import annotations

import os
from pathlib import Path
import random
from typing import Iterable, Optional

import numpy as np
import torch


def seed_everything(seed: int = 42, deterministic: bool = False) -> None:
    """Seed Python, NumPy, and PyTorch (CPU & CUDA).

    Note: Bit-for-bit reproducibility is not guaranteed across different hardware
    or CUDA/PyTorch versions, even with deterministic algorithms enabled.
    """
    seed = int(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)

    if deterministic:
        torch.use_deterministic_algorithms(True, warn_only=True)
        if torch.cuda.is_available():
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False


def seed_worker(worker_id: int) -> None:
    """Initialize NumPy and Python RNGs deterministically for each DataLoader worker."""
    del worker_id
    worker_seed = torch.initial_seed() % (2**32)
    np.random.seed(worker_seed)
    random.seed(worker_seed)


def make_dataloader_generator(seed: int = 42) -> torch.Generator:
    """Create a seeded `torch.Generator` for reproducible DataLoader shuffling."""
    gen = torch.Generator()
    gen.manual_seed(int(seed))
    return gen


def resolve_dataset_root(
    configured_path: Optional[str | Path],
    env_var: str,
    cloud_candidates: Iterable[str | Path] = (),
) -> Path:
    """Resolve dataset root from env var, configured path, or Colab/Kaggle candidates."""
    env_val = os.environ.get(env_var)
    if env_val:
        p = Path(env_val)
        if p.exists():
            return p

    if configured_path is not None:
        p = Path(configured_path)
        if p.exists():
            return p

    for cand in cloud_candidates:
        p = Path(cand)
        if p.exists():
            return p

    return Path(configured_path) if configured_path is not None else Path(".")
