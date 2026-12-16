"""CLI to run dry-runs, smoke tests, or training across the MCGA-Net ablation suite."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.experiments import (
    dry_run_experiment,
    get_ablation_config_paths,
    load_experiment_config,
    run_full_training,
    run_smoke_test,
)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the MCGA-Net ablation suite.")
    parser.add_argument("--dry-run", action="store_true", help="Validate all ablation configs and models.")
    parser.add_argument("--smoke-test", action="store_true", help="Run synthetic 1-epoch smoke test for all ablations.")
    parser.add_argument("--train", action="store_true", help="Run full training for all ablations (explicit flag required).")
    args = parser.parse_args()

    selected = sum([bool(args.dry_run), bool(args.smoke_test), bool(args.train)])
    if selected != 1:
        parser.error("Specify exactly one mode: --dry-run, --smoke-test, or --train.")

    for cfg_path in get_ablation_config_paths():
        cfg = load_experiment_config(cfg_path)
        if args.dry_run:
            res = dry_run_experiment(cfg)
            print(f"[DRY-RUN] {res['experiment_name']:28s} | params={res['trainable_params']:,}")
        elif args.smoke_test:
            res = run_smoke_test(cfg)
            print(
                f"[SMOKE-PASS] {res['experiment_name']:28s} | params={res['trainable_params']:,} | "
                f"loss={res['smoke_train_loss']:.5f} | grad_step2={res['step2_all_params_receiving_grad']}"
            )
        elif args.train:
            print(f"[TRAIN] Starting {cfg['experiment_name']}...")
            run_full_training(cfg)


if __name__ == "__main__":
    main()
