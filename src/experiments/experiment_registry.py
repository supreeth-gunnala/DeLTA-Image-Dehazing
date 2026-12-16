"""Registry of baseline and ablation experiment configurations with state tracking."""

from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Any, Dict, List, Optional

DEFAULT_EXPERIMENTS_DIR = Path("configs/experiments")

ORDERED_EXPERIMENT_FILES = [
    "unet.json",
    "ca_unet.json",
    "mcga_net.json",
    "ablation_no_cues.json",
    "ablation_no_multiscale.json",
    "ablation_no_global_context.json",
    "ablation_no_gated_skips.json",
    "ablation_no_residual_output.json",
]


def list_experiment_configs(experiments_dir: str | Path = DEFAULT_EXPERIMENTS_DIR) -> List[Path]:
    """Return ordered list of existing experiment config paths."""
    base = Path(experiments_dir)
    if not base.is_dir():
        return []

    found: List[Path] = []
    seen = set()
    for fname in ORDERED_EXPERIMENT_FILES:
        p = base / fname
        if p.is_file():
            found.append(p)
            seen.add(p.name)

    for p in sorted(base.glob("*.json")):
        if p.name not in seen:
            found.append(p)
    return found


def get_experiment_registry(experiments_dir: str | Path = DEFAULT_EXPERIMENTS_DIR) -> Dict[str, Path]:
    """Map config stem (experiment key) to config file path."""
    return {p.stem: p for p in list_experiment_configs(experiments_dir)}


class PersistentExperimentRegistry:
    """JSON-backed experiment registry preventing accidental overwrite of completed runs."""

    def __init__(self, registry_path: str | Path = Path("outputs/experiments/registry.json")) -> None:
        self.registry_path = Path(registry_path)
        self.entries: Dict[str, Dict[str, Any]] = {}
        if self.registry_path.is_file():
            with self.registry_path.open("r", encoding="utf-8") as f:
                self.entries = json.load(f)

    def save(self) -> None:
        self.registry_path.parent.mkdir(parents=True, exist_ok=True)
        with self.registry_path.open("w", encoding="utf-8") as f:
            json.dump(self.entries, f, indent=2)

    def register_run(
        self,
        experiment_id: str,
        config_path: str | Path,
        status: str = "registered",
        checkpoint_path: Optional[str | Path] = None,
        eval_status: str = "pending",
        seed: int = 42,
        trainable_params: Optional[int] = None,
        hardware: Optional[str] = None,
        metrics: Optional[Dict[str, Any]] = None,
        error: Optional[str] = None,
        force: bool = False,
    ) -> Dict[str, Any]:
        existing = self.entries.get(experiment_id)
        if existing and existing.get("status") == "completed" and not force:
            raise RuntimeError(
                f"Experiment '{experiment_id}' is already marked 'completed'. "
                "Pass force=True to overwrite."
            )

        now_iso = datetime.now(timezone.utc).isoformat()
        start_time = existing.get("start_time", now_iso) if existing and status != "running" else now_iso
        end_time = now_iso if status in {"completed", "failed"} else None

        entry = {
            "experiment_id": experiment_id,
            "config_path": str(config_path),
            "status": status,
            "start_time": start_time,
            "end_time": end_time,
            "checkpoint_path": str(checkpoint_path) if checkpoint_path else None,
            "eval_status": eval_status,
            "seed": int(seed),
            "trainable_params": trainable_params,
            "hardware": hardware,
            "metrics": metrics or {},
            "error": error,
        }
        self.entries[experiment_id] = entry
        self.save()
        return entry
