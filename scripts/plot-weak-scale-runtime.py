#!/usr/bin/env python3
"""
Plot weak-scaling runtime (AoT vs warm-cache JIT strategies) for Laghos.

Reads the per-run weak-scaling summary CSV produced by analyze-weak-scaling.py.

Usage:
  python3 scripts/plot-weak-scale-runtime.py \
      --input weak-scaling-results/weak-scaling-summary.csv \
      --output weak-scaling-results/weak-scale-runtime
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib import rcParams
from matplotlib import use as mpl_use

mpl_use("Agg")
rcParams["pdf.fonttype"] = 42
rcParams["ps.fonttype"] = 42
rcParams["pdf.use14corefonts"] = False

from plotnine import (
    aes,
    element_blank,
    element_text,
    geom_col,
    geom_errorbar,
    ggplot,
    labs,
    position_dodge,
    scale_fill_manual,
    scale_y_continuous,
    theme,
    theme_seaborn,
)

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent
DEFAULT_INPUT = PROJECT_ROOT / "weak-scaling-results" / "weak-scaling-summary.csv"

COLORS = {
    "AoT": "#EE6677",
    "Isolated": "#0072B2",
    "Hybrid": "#E69F00",
    "Remote": "#009E73",
    "Mem. Only": "#D55E00",
}

CONFIG_TO_LABEL = {
    "disabled": "AoT",
    "storage-warm": "Isolated",
    "mpi-local-warm": "Hybrid",
    "mpi-remote-warm": "Remote",
    "no-cache": "Mem. Only",
}

LABEL_ORDER = ["AoT", "Isolated", "Hybrid", "Remote", "Mem. Only"]
MIN_PLOTTED_GPUS = 2
N_BOOT = 10_000
RNG_SEED = 42


def load_summary(path: str) -> pd.DataFrame:
    """Load and validate the weak-scaling summary CSV."""
    df = pd.read_csv(path)
    required = {"gpus", "config"}
    missing = required - set(df.columns)
    if missing:
        missing_str = ", ".join(sorted(missing))
        raise ValueError(f"Missing required columns in {path}: {missing_str}")

    # Prefer solver_time_s (end-to-end solver: H1+L2+Forces+UQD) over wall_time_s (Major kernels)
    if "solver_time_s" in df.columns:
        time_col = "solver_time_s"
    elif "wall_time_s" in df.columns:
        time_col = "wall_time_s"
    else:
        raise ValueError(f"Need 'solver_time_s' or 'wall_time_s' column in {path}")

    df = df[df["config"].isin(CONFIG_TO_LABEL)].copy()
    df["gpus"] = pd.to_numeric(df["gpus"], errors="coerce")
    df[time_col] = pd.to_numeric(df[time_col], errors="coerce")
    df = df.dropna(subset=["gpus", time_col])
    df.rename(columns={time_col: "time_s"}, inplace=True)
    df["gpus"] = df["gpus"].astype(int)
    df = df[df["gpus"] >= MIN_PLOTTED_GPUS].copy()

    if df.empty:
        raise ValueError(
            f"No matching weak-scaling rows with at least {MIN_PLOTTED_GPUS} GPUs found in {path}"
        )

    counts = df.groupby(["config", "gpus"]).size()
    too_small = counts[counts < 3]
    if not too_small.empty:
        details = "; ".join(
            f"{config} @ {gpus} GPU(s): {count} run(s)"
            for (config, gpus), count in too_small.items()
        )
        print(
            f"WARNING: Some config/GPU groups have fewer than 3 runs (bootstrap CIs may be unreliable): {details}"
        )

    return df


def bootstrap_mean_ci(
    values: np.ndarray, n_boot: int = N_BOOT, ci: float = 0.95
) -> tuple[float, float, float]:
    """Bootstrap the mean and return (mean, ci_lo, ci_hi)."""
    rng = np.random.default_rng(RNG_SEED)
    boot = rng.choice(values, size=(n_boot, len(values)), replace=True)
    means = boot.mean(axis=1)
    alpha = (1.0 - ci) / 2.0
    ci_lo, ci_hi = np.quantile(means, [alpha, 1.0 - alpha])
    return float(values.mean()), float(ci_lo), float(ci_hi)


def compute_runtimes(df: pd.DataFrame) -> pd.DataFrame:
    """Compute mean runtime and bootstrap CI for each plotted config."""
    rows = []
    for (config, gpus), grp in df.groupby(["config", "gpus"], sort=True):
        mean, ci_lo, ci_hi = bootstrap_mean_ci(grp["time_s"].to_numpy())
        rows.append(
            {
                "config": config,
                "label": CONFIG_TO_LABEL[config],
                "gpus": gpus,
                "runtime": mean,
                "ymin": ci_lo,
                "ymax": ci_hi,
            }
        )

    result = pd.DataFrame(rows)
    result["label"] = pd.Categorical(
        result["label"], categories=LABEL_ORDER, ordered=True
    )
    result["gpu_label"] = pd.Categorical(
        result["gpus"].astype(str),
        categories=[str(g) for g in sorted(result["gpus"].unique())],
        ordered=True,
    )
    return result.sort_values(["gpus", "label"]).reset_index(drop=True)


def runtime_axis(ymax: float) -> tuple[int, list[int]]:
    """Choose runtime axis limits similar to the CloverLeaf plot."""
    padded = ymax * 1.04
    if padded <= 60:
        step = 10
    elif padded <= 120:
        step = 20
    elif padded <= 160:
        step = 25
    else:
        step = 50
    upper = int(math.ceil(padded / step) * step)
    breaks = list(range(0, upper + step, step))
    return upper, breaks


def make_plot(data: pd.DataFrame):
    """Create the runtime grouped-bar plot."""
    upper, breaks = runtime_axis(float(data["ymax"].max()))
    dodge = position_dodge(width=0.8)

    return (
        ggplot(data, aes(x="gpu_label", y="runtime", fill="label"))
        + geom_col(stat="identity", position=dodge, width=0.75)
        + geom_errorbar(
            aes(ymin="ymin", ymax="ymax"), position=dodge, width=0.25, size=0.6
        )
        + scale_fill_manual(values=COLORS)
        + scale_y_continuous(limits=(0, upper), breaks=breaks, expand=(0, 0, 0.02, 0))
        + labs(x="Number of GPUs", y="Runtime (s)")
        + theme_seaborn(style="whitegrid")
        + theme(
            axis_text_x=element_text(size=18),
            axis_text_y=element_text(size=18),
            axis_title_x=element_text(size=22),
            axis_title_y=element_text(size=25),
            axis_ticks_major_x=element_blank(),
            axis_ticks_major_y=element_blank(),
            axis_ticks_minor_x=element_blank(),
            axis_ticks_minor_y=element_blank(),
            panel_grid_major_x=element_blank(),
            panel_grid_minor_x=element_blank(),
            panel_grid_major_y=element_blank(),
            panel_grid_minor_y=element_blank(),
            legend_position="top",
            legend_direction="horizontal",
            legend_title=element_blank(),
            legend_text=element_text(size=16),
            legend_background=element_blank(),
            figure_size=(12, 6),
        )
    )


def default_output_path(input_path: str) -> str:
    """Write beside the input CSV, or beside a parent runs/ directory."""
    input_file = Path(input_path)
    output_dir = input_file.parent.parent if input_file.parent.name == "runs" else input_file.parent
    return str(output_dir / "weak-scale-runtime")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Plot weak-scaling runtime (AoT vs warm-cache JIT) for Laghos."
    )
    parser.add_argument(
        "--input",
        default=str(DEFAULT_INPUT),
        help="Path to weak-scaling-summary.csv",
    )
    parser.add_argument(
        "--output",
        default=None,
        help="Output file stem (produces .png and .pdf). Defaults beside the input CSV.",
    )
    args = parser.parse_args()

    if args.output is None:
        args.output = default_output_path(args.input)
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)

    df = load_summary(args.input)
    data = compute_runtimes(df)

    print(f"Loaded {len(df)} rows from {args.input}")
    print("Runtime summary (95% CI via bootstrap):")
    for _, row in data.iterrows():
        print(
            f"  {row['label']:20s}  {int(row['gpus']):>3d} GPUs  "
            f"runtime = {row['runtime']:.2f}s  [{row['ymin']:.2f}, {row['ymax']:.2f}]"
        )

    plot = make_plot(data)
    plot.save(f"{args.output}.png", dpi=300, bbox_inches="tight")
    plot.save(f"{args.output}.pdf", bbox_inches="tight")
    print(f"\nSaved: {args.output}.png, {args.output}.pdf")


if __name__ == "__main__":
    main()
