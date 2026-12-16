"""Statistical analysis utilities for paired image-level model comparisons."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Sequence

import numpy as np
from scipy import stats


def summarize_metric_distribution(values: Sequence[float]) -> Dict[str, float]:
    """Compute mean, std, median, min, max, and 95% bootstrap CI over per-image values."""
    arr = np.asarray(values, dtype=np.float64)
    if arr.size == 0:
        raise ValueError("Cannot summarize an empty sequence of metric values.")
    ci_low, ci_high = bootstrap_confidence_interval(arr)
    return {
        "n": int(arr.size),
        "mean": float(np.mean(arr)),
        "std": float(np.std(arr, ddof=1)) if arr.size > 1 else 0.0,
        "median": float(np.median(arr)),
        "min": float(np.min(arr)),
        "max": float(np.max(arr)),
        "ci95_low": ci_low,
        "ci95_high": ci_high,
    }


def bootstrap_confidence_interval(
    values: Sequence[float],
    n_bootstrap: int = 1000,
    confidence: float = 0.95,
    seed: int = 42,
) -> tuple[float, float]:
    """Compute percentile bootstrap confidence interval for the mean."""
    arr = np.asarray(values, dtype=np.float64)
    if arr.size == 0:
        raise ValueError("Cannot compute bootstrap CI on empty values.")
    if arr.size == 1:
        v = float(arr[0])
        return v, v

    rng = np.random.default_rng(seed)
    idx = rng.integers(0, arr.size, size=(n_bootstrap, arr.size))
    means = arr[idx].mean(axis=1)
    alpha = (1.0 - confidence) / 2.0
    return float(np.quantile(means, alpha)), float(np.quantile(means, 1.0 - alpha))


def paired_metric_comparison(
    model_a_values: Sequence[float],
    model_b_values: Sequence[float],
) -> Dict[str, Any]:
    """Compare two models evaluated on the exact same ordered test images."""
    a = np.asarray(model_a_values, dtype=np.float64)
    b = np.asarray(model_b_values, dtype=np.float64)
    if a.shape != b.shape or a.ndim != 1:
        raise ValueError(f"Paired arrays must be 1D with identical length, got {a.shape} vs {b.shape}.")
    if a.size < 2:
        raise ValueError("Need at least 2 paired samples for statistical comparison.")

    diff = b - a
    diff_summary = summarize_metric_distribution(diff)

    if np.allclose(diff, 0.0):
        t_stat, t_p = 0.0, 1.0
        w_stat, w_p = 0.0, 1.0
    else:
        t_res = stats.ttest_rel(b, a)
        t_stat = float(t_res.statistic)
        t_p = float(t_res.pvalue)
        try:
            w_res = stats.wilcoxon(b, a)
            w_stat = float(w_res.statistic)
            w_p = float(w_res.pvalue)
        except ValueError:
            w_stat, w_p = float("nan"), float("nan")

    return {
        "n_pairs": int(a.size),
        "mean_diff_b_minus_a": diff_summary["mean"],
        "std_diff": diff_summary["std"],
        "ci95_low": diff_summary["ci95_low"],
        "ci95_high": diff_summary["ci95_high"],
        "paired_t_stat": t_stat,
        "paired_t_pvalue": t_p,
        "wilcoxon_stat": w_stat,
        "wilcoxon_pvalue": w_p,
    }


def generate_statistical_report(
    comparisons: Sequence[Dict[str, Any]],
    output_path: str | Path = Path("outputs/experiments/reports/statistical_analysis.md"),
    num_training_seeds: int = 1,
) -> Path:
    """Write statistical comparison report clearly separating image-level vs seed variability."""
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    lines = [
        "# Statistical Analysis Report",
        "",
        "## Methodological Notes",
        "- **Image-level variability**: Confidence intervals and paired tests are computed across identical test images.",
        f"- **Training-seed variability**: Currently `{num_training_seeds}` training seed(s) evaluated. "
        + ("Multi-seed variance across independent trainings is NOT yet available." if num_training_seeds < 2 else "Multi-seed variance included."),
        "- **Statistical uncertainty**: Paired t-test assumes approximately normal per-image differences; Wilcoxon signed-rank is non-parametric.",
        "",
        "| Comparison (B vs A) | Metric | N | Mean Diff (B - A) | 95% Bootstrap CI | Paired t p-val | Wilcoxon p-val |",
        "| :--- | :--- | ---: | ---: | :--- | ---: | ---: |",
    ]
    for c in comparisons:
        lines.append(
            f"| {c['label']} | {c['metric']} | {c['n_pairs']} | "
            f"{c['mean_diff_b_minus_a']:+.4f} | [{c['ci95_low']:+.4f}, {c['ci95_high']:+.4f}] | "
            f"{c['paired_t_pvalue']:.4e} | {c['wilcoxon_pvalue']:.4e} |"
        )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path
