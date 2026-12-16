"""CLI to list, dry-run, smoke-test, or train any registered experiment."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.experiments import (
    dry_run_experiment,
    list_experiment_configs,
    load_experiment_config,
    run_full_training,
    run_smoke_test,
)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run or inspect a DeLTA dehazing experiment.")
    parser.add_argument("--list", action="store_true", help="List all available experiment configs.")
    parser.add_argument("--config", type=Path, help="Path to an experiment JSON config.")
    parser.add_argument("--dry-run", action="store_true", help="Validate config, model, and split manifest only.")
    parser.add_argument("--smoke-test", action="store_true", help="Run a 1-epoch synthetic CPU smoke test.")
    parser.add_argument("--train", action="store_true", help="Run full RESIDE-6K training (explicit flag required).")
    parser.add_argument("--resume", type=Path, default=None, help="Optional checkpoint path to resume full training.")
    args = parser.parse_args()

    if args.list:
        print("Available experiments:")
        for p in list_experiment_configs():
            cfg = load_experiment_config(p)
            print(f"  - {cfg['experiment_name']:28s} ({cfg['model']['name']}) -> {p}")
        return

    if args.config is None:
        parser.error("Provide --list or --config <path>.")

    selected_modes = sum([bool(args.dry_run), bool(args.smoke_test), bool(args.train)])
    if selected_modes != 1:
        parser.error("Specify exactly one mode: --dry-run, --smoke-test, or --train.")

    config = load_experiment_config(args.config)

    if args.dry_run:
        res = dry_run_experiment(config)
        print("Dry-run summary:", res)
        return

    if args.smoke_test:
        res = run_smoke_test(config)
        print("Smoke-test summary:", res)
        return

    if args.train:
        summary = run_full_training(config, resume_path=args.resume)
        print("Training completed:", summary)


if __name__ == "__main__":
    main()
