# Experiment Management — DeLTA Image Dehazing

- **Configs**: `configs/experiments/*.json` (3 architectures + 5 MCGA-Net ablations).
- **Split Manifest**: `outputs/experiments/splits/reside6k_split_seed42.json`.
- **Registry**: `PersistentExperimentRegistry` (`outputs/experiments/registry.json`) prevents accidental overwriting of completed runs.
- **CLI**: `scripts/run_experiment.py` (`--list`, `--dry-run`, `--smoke-test`, `--train`), `scripts/run_ablation_suite.py`, `scripts/compare_models.py`.
