"""Create a verified CSV pair manifest from hazy and clear image directories."""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from base_paper.dataset import discover_pairs_from_dirs
from base_paper.utils import ensure_dir


def main() -> None:
    parser = argparse.ArgumentParser(description="Create verified hazy/clear CSV manifest.")
    parser.add_argument("--hazy-dir", type=Path, required=True, help="Directory of hazy images.")
    parser.add_argument("--clear-dir", type=Path, required=True, help="Directory of clear images.")
    parser.add_argument("--output", type=Path, required=True, help="Output CSV manifest path.")
    args = parser.parse_args()

    report = discover_pairs_from_dirs(args.hazy_dir, args.clear_dir)
    ensure_dir(args.output.parent)

    with args.output.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["pair_id", "hazy_path", "clear_path"])
        writer.writeheader()
        for pair in report.pairs:
            writer.writerow(
                {
                    "pair_id": pair.pair_id,
                    "hazy_path": str(pair.hazy_path),
                    "clear_path": str(pair.clear_path),
                }
            )

    print(f"Matched pairs:            {len(report.pairs)}")
    print(f"Missing clear for hazy:   {len(report.missing_clear_for_hazy)}")
    print(f"Missing hazy for clear:   {len(report.missing_hazy_for_clear)}")
    print(f"Duplicate hazy stems:     {len(report.duplicate_hazy_stems)}")
    print(f"Duplicate clear stems:    {len(report.duplicate_clear_stems)}")
    print(f"Manifest written to:      {args.output}")


if __name__ == "__main__":
    main()
