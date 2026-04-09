#!/usr/bin/env python3
"""Generate weak-scaling summary CSV from Laghos output files.

Scans {results_dir}/{N}gpu/*.out for timing results and produces a CSV with
Major kernels time (wall_time_s) and solver time (solver_time_s = H1+L2+Forces+UQD).

Usage:
  python3 scripts/generate-summary-csv.py [results_dir]
  python3 scripts/generate-summary-csv.py weak-scaling-highorder-results
  python3 scripts/generate-summary-csv.py weak-scaling-results --output custom.csv
"""

from __future__ import annotations

import argparse
import csv
import re
from collections import Counter
from pathlib import Path

PHASE_PATTERNS = [
    (r"CG \(H1\) total time:\s+([\d.]+)", "phase_CG (H1)_s"),
    (r"CG \(L2\) total time:\s+([\d.]+)", "phase_CG (L2)_s"),
    (r"Forces total time:\s+([\d.]+)", "phase_Forces_s"),
    (r"UpdateQuadData total time:\s+([\d.]+)", "phase_UpdateQuadData_s"),
]

COLUMNS = [
    "gpus", "config", "label", "wall_time_s", "solver_time_s",
    "phase_CG (H1)_s", "phase_CG (L2)_s", "phase_Forces_s", "phase_UpdateQuadData_s",
]


def parse_output(out_file: Path) -> dict | None:
    """Parse a single Laghos output file. Returns None if no valid timing found."""
    text = out_file.read_text()

    m = re.search(r"Major kernels total time \(seconds\):\s+([\d.]+)", text)
    if not m:
        return None
    wall_time = float(m.group(1))

    phases = {}
    for pat, key in PHASE_PATTERNS:
        pm = re.search(pat, text)
        phases[key] = float(pm.group(1)) if pm else 0.0

    label = out_file.stem
    config = re.sub(r"-r\d+$", "", label)
    gpus = int(out_file.parent.name.removesuffix("gpu"))

    return {
        "gpus": gpus,
        "config": config,
        "label": label,
        "wall_time_s": wall_time,
        "solver_time_s": sum(phases.values()),
        **phases,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate weak-scaling summary CSV.")
    parser.add_argument(
        "results_dir",
        nargs="?",
        default="weak-scaling-highorder-results",
        help="Directory containing {N}gpu/ subdirectories (default: weak-scaling-highorder-results)",
    )
    parser.add_argument(
        "--output", "-o",
        default=None,
        help="Output CSV path (default: {results_dir}/weak-scaling-highorder-summary.csv)",
    )
    args = parser.parse_args()

    results_dir = Path(args.results_dir)
    output = Path(args.output) if args.output else results_dir / "weak-scaling-highorder-summary.csv"

    rows = []
    for scale_dir in sorted(results_dir.glob("*gpu")):
        if not scale_dir.is_dir():
            continue
        gpus_str = scale_dir.name.removesuffix("gpu")
        if not gpus_str.isdigit():
            continue
        for out_file in sorted(scale_dir.glob("*.out")):
            row = parse_output(out_file)
            if row is not None:
                rows.append(row)

    rows.sort(key=lambda r: (r["gpus"], r["config"], r["label"]))

    with open(output, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=COLUMNS)
        w.writeheader()
        w.writerows(rows)

    counts = Counter((r["gpus"], r["config"]) for r in rows)
    print(f"Wrote {len(rows)} rows to {output}")
    for (gpus, config), n in sorted(counts.items()):
        marker = "" if n >= 5 else f"  ({n}/5)"
        print(f"  {gpus:>3d} GPU  {config:25s}  {n} trial(s){marker}")


if __name__ == "__main__":
    main()
