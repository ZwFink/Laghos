#!/usr/bin/env python3
"""Plot weak-scaling cold-cache compilations per rank for Laghos.

This mirrors the CloverLeaf weak-scale compilations-per-rank figure but reads
the raw per-rank trace JSON files directly. For each rank, we use the
``Total CompilationTask::compile`` count when present and fall back to counting
``CompilationTask::compile`` events otherwise.

Usage:
  python3 scripts/plot-weak-scale-compilations-per-rank.py \
      --input weak-scaling-results \
      --output weak-scaling-results/weak-scale-compilations-per-rank
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import pandas as pd
from matplotlib import rcParams, use as mpl_use

mpl_use("Agg")
rcParams["pdf.fonttype"] = 42
rcParams["ps.fonttype"] = 42
rcParams["pdf.use14corefonts"] = False

from plotnine import (
    aes,
    element_blank,
    element_text,
    geom_boxplot,
    ggplot,
    labs,
    scale_fill_manual,
    theme,
    theme_seaborn,
)

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent
DEFAULT_INPUT = PROJECT_ROOT / "weak-scaling-results"


COLORS = {
    "Isolated": "#0072B2",
    "Hybrid": "#E69F00",
    "Remote": "#009E73",
}

CONFIG_LABELS = {
    "storage-cold": "Isolated",
    "mpi-local-cold": "Hybrid",
    "mpi-remote-cold": "Remote",
}

GPU_ORDER = None  # auto-detect from data directory
RUN_RE = re.compile(r"^(?P<config>.+)-r(?P<trial>\d+)-traces$")


def parse_compile_count(json_path: Path) -> int:
    """Extract the true compilation count for one rank from a trace JSON."""
    with open(json_path) as handle:
        data = json.load(handle)

    fallback_count = 0
    for event in data.get("traceEvents", []):
        name = event.get("name", "")
        if name == "Total CompilationTask::compile":
            count = event.get("args", {}).get("count")
            if count is not None:
                return int(count)
        if name == "CompilationTask::compile":
            fallback_count += 1
    return fallback_count


def load_data(results_dir: str) -> pd.DataFrame:
    """Load per-rank compilation counts from raw weak-scaling trace JSONs."""
    rows = []
    base_dir = Path(results_dir)

    # Auto-detect GPU scales from directory names
    gpu_order = sorted(
        [
            scale_dir.name.removesuffix("gpu")
            for scale_dir in base_dir.glob("*gpu")
            if scale_dir.is_dir() and scale_dir.name.removesuffix("gpu").isdigit()
        ],
        key=int,
    )

    for scale_dir in sorted(base_dir.glob("*gpu")):
        if not scale_dir.is_dir():
            continue
        gpus = scale_dir.name.removesuffix("gpu")
        if gpus not in gpu_order:
            continue

        for trace_dir in sorted(scale_dir.glob("*-traces")):
            if not trace_dir.is_dir():
                continue
            match = RUN_RE.match(trace_dir.name)
            if not match:
                continue
            config = match.group("config")
            if config not in CONFIG_LABELS:
                continue
            trial = int(match.group("trial"))
            label = CONFIG_LABELS[config]

            for json_path in sorted(trace_dir.glob("trace-rank-*.json")):
                rank_match = re.match(r"trace-rank-(\d+)\.json$", json_path.name)
                if rank_match is None:
                    continue
                rows.append(
                    {
                        "Cache": label,
                        "GPUs": gpus,
                        "trial": trial,
                        "rank": int(rank_match.group(1)),
                        "compilations": parse_compile_count(json_path),
                    }
                )

    if not rows:
        raise ValueError(f"No cold-cache trace JSONs found under {results_dir}")

    df = pd.DataFrame(rows)
    df["Cache"] = pd.Categorical(
        df["Cache"],
        categories=["Isolated", "Hybrid", "Remote"],
        ordered=True,
    )
    df["GPUs"] = pd.Categorical(df["GPUs"], categories=gpu_order, ordered=True)
    return df


def default_output_path(input_path: str) -> str:
    """Write in the input directory, or beside it when the input is runs/."""
    input_dir = Path(input_path)
    output_dir = input_dir.parent if input_dir.name == "runs" else input_dir
    return str(output_dir / "weak-scale-compilations-per-rank")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--input",
        default=str(DEFAULT_INPUT),
        help="Path to the weak-scaling results directory",
    )
    parser.add_argument(
        "--output",
        default=None,
        help="Output file stem (produces .png and .pdf). Defaults beside the input directory.",
    )
    args = parser.parse_args()

    if args.output is None:
        args.output = default_output_path(args.input)
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)

    df = load_data(args.input)

    plot = (
        ggplot(df, aes(x="GPUs", y="compilations", fill="Cache"))
        + geom_boxplot(outlier_size=1, outlier_alpha=0.4, position="dodge")
        + scale_fill_manual(values=COLORS)
        + labs(x="GPUs", y="Compilations per Rank")
        + theme_seaborn(style="whitegrid")
        + theme(
            axis_text_x=element_text(size=8),
            axis_text_y=element_text(size=8),
            axis_title_x=element_text(size=9, margin={"t": 8}),
            axis_title_y=element_text(size=9, margin={"r": 8}),
            axis_ticks_major_x=element_blank(),
            axis_ticks_major_y=element_blank(),
            axis_ticks_minor_x=element_blank(),
            axis_ticks_minor_y=element_blank(),
            panel_grid_major_x=element_blank(),
            panel_grid_minor_x=element_blank(),
            panel_grid_major_y=element_blank(),
            panel_grid_minor_y=element_blank(),
            legend_position=(0.04, 0.18),
            legend_justification=("left", "bottom"),
            legend_direction="vertical",
            legend_title=element_blank(),
            legend_text=element_text(size=7),
            legend_background=element_blank(),
            figure_size=(3.5, 2.8),
        )
    )

    plot.save(f"{args.output}.png", dpi=300, bbox_inches="tight")
    plot.save(f"{args.output}.pdf", bbox_inches="tight")
    print(f"Saved {args.output}.png and {args.output}.pdf")


if __name__ == "__main__":
    main()
