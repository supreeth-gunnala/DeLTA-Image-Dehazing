"""Reproducible experiment management, ablation suite, and model comparison."""

from src.experiments.ablation import ABLATION_VARIANTS, get_ablation_config_paths
from src.experiments.comparison import (
    benchmark_experiments,
    generate_comparison_and_ablation_reports,
)
from src.experiments.experiment_config import (
    generate_or_load_reside6k_split_manifest,
    load_experiment_config,
    load_pairs_from_manifest,
    validate_experiment_config,
    verify_split_manifest,
)
from src.experiments.experiment_registry import (
    PersistentExperimentRegistry,
    get_experiment_registry,
    list_experiment_configs,
)
from src.experiments.experiment_runner import (
    dry_run_experiment,
    run_full_training,
    run_smoke_test,
)
from src.experiments.statistics import (
    bootstrap_confidence_interval,
    generate_statistical_report,
    paired_metric_comparison,
    summarize_metric_distribution,
)

__all__ = [
    "ABLATION_VARIANTS",
    "benchmark_experiments",
    "PersistentExperimentRegistry",
    "bootstrap_confidence_interval",
    "dry_run_experiment",
    "generate_comparison_and_ablation_reports",
    "generate_or_load_reside6k_split_manifest",
    "generate_statistical_report",
    "get_ablation_config_paths",
    "get_experiment_registry",
    "list_experiment_configs",
    "load_experiment_config",
    "load_pairs_from_manifest",
    "paired_metric_comparison",
    "run_full_training",
    "run_smoke_test",
    "summarize_metric_distribution",
    "validate_experiment_config",
    "verify_split_manifest",
]
