"""Audit all registered datasets and generate JSON, CSV, and Markdown reports."""

from __future__ import annotations

from collections import Counter
import csv
import json
from pathlib import Path
import sys
from typing import Any, Dict, List

from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.datasets.dataset_registry import DatasetRegistry


def _quick_image_audit(paths: List[Path]) -> Dict[str, Any]:
    sizes = Counter()
    modes = Counter()
    errors: List[str] = []
    for p in paths:
        try:
            with Image.open(p) as img:
                sizes[f"{img.size[0]}x{img.size[1]}"] += 1
                modes[img.mode] += 1
        except Exception as exc:
            errors.append(f"{p.name}: {exc}")
    return {
        "top_sizes": dict(sizes.most_common(5)),
        "modes": dict(modes),
        "errors": errors,
    }


def main() -> None:
    out_dir = Path("outputs/dataset_audit")
    out_dir.mkdir(parents=True, exist_ok=True)

    registry = DatasetRegistry()
    specs = registry.list_datasets()

    summary_rows: List[Dict[str, Any]] = []
    for key, spec in specs.items():
        if not spec.available:
            summary_rows.append(
                {
                    "dataset": spec.name,
                    "role": spec.role,
                    "split": "N/A",
                    "available": False,
                    "hazy_count": 0,
                    "clear_count": 0,
                    "matched_pairs": 0,
                    "missing_clear": 0,
                    "missing_hazy": 0,
                    "load_errors": 0,
                    "notes": f"Not found at {spec.root_dir}",
                }
            )
            continue

        for split in spec.splits:
            col = registry.collect_pairs(key, split)
            h_audit = _quick_image_audit([p.hazy_path for p in col.pairs])
            c_audit = _quick_image_audit([p.clear_path for p in col.pairs])
            err_count = len(h_audit["errors"]) + len(c_audit["errors"])

            notes = []
            if col.missing_clear:
                notes.append(f"unmatched_hazy={[p.name for p in col.missing_clear]}")
            if col.missing_hazy:
                notes.append(f"unmatched_clear={[p.name for p in col.missing_hazy]}")
            notes.append(f"hazy_modes={h_audit['modes']}")
            notes.append(f"top_sizes={h_audit['top_sizes']}")

            summary_rows.append(
                {
                    "dataset": spec.name,
                    "role": spec.role,
                    "split": split,
                    "available": True,
                    "hazy_count": len(col.hazy_files),
                    "clear_count": len(col.clear_files),
                    "matched_pairs": len(col.pairs),
                    "missing_clear": len(col.missing_clear),
                    "missing_hazy": len(col.missing_hazy),
                    "load_errors": err_count,
                    "notes": "; ".join(notes),
                }
            )

    json_path = out_dir / "dataset_summary.json"
    csv_path = out_dir / "dataset_summary.csv"
    md_path = out_dir / "dataset_audit_report.md"

    with json_path.open("w", encoding="utf-8") as f:
        json.dump(summary_rows, f, indent=2)

    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(summary_rows[0].keys()))
        writer.writeheader()
        writer.writerows(summary_rows)

    md_lines = [
        "# Multi-Dataset Audit Report",
        "",
        "| Dataset | Role | Split | Available | Hazy | Clear | Matched | Missing Clear | Missing Hazy | Errors | Notes |",
        "| :--- | :--- | :--- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |",
    ]
    for r in summary_rows:
        md_lines.append(
            f"| {r['dataset']} | {r['role']} | {r['split']} | {r['available']} | "
            f"{r['hazy_count']} | {r['clear_count']} | {r['matched_pairs']} | "
            f"{r['missing_clear']} | {r['missing_hazy']} | {r['load_errors']} | {r['notes']} |"
        )
    md_path.write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    print(f"Dataset audit written to {out_dir}")


if __name__ == "__main__":
    main()
