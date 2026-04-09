#!/usr/bin/env python3
"""
Plot weak-scaling JIT speedup over AoT (warm + cold cache overlay) for Laghos.

Reads the per-run weak-scaling summary CSV produced by analyze-weak-scaling.py.

Usage:
  python3 scripts/plot-weak-scale-speedup.py \
      --input weak-scaling-results/weak-scaling-summary.csv \
      --output weak-scaling-results/weak-scale-speedup
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path

import matplotlib.patches as mpatches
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
    coord_cartesian,
    element_blank,
    element_text,
    geom_col,
    geom_errorbar,
    geom_hline,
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
    "Isolated": "#0072B2",
    "Hybrid": "#E69F00",
    "Remote": "#009E73",
    "Mem. Only": "#D55E00",
}

WARM_CONFIGS = {
    "storage-warm": "Isolated",
    "mpi-local-warm": "Hybrid",
    "mpi-remote-warm": "Remote",
    "no-cache": "Mem. Only",
}

COLD_CONFIGS = {
    "storage-cold": "Isolated",
    "mpi-local-cold": "Hybrid",
    "mpi-remote-cold": "Remote",
}

LABEL_ORDER = ["Isolated", "Hybrid", "Remote", "Mem. Only"]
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

    relevant = {"disabled", *WARM_CONFIGS, *COLD_CONFIGS}
    df = df[df["config"].isin(relevant)].copy()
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


def bootstrap_speedup_ci(
    baseline: np.ndarray,
    variant: np.ndarray,
    n_boot: int = N_BOOT,
    ci: float = 0.95,
) -> tuple[float, float, float]:
    """Bootstrap the mean-ratio speedup and return (mean, ci_lo, ci_hi)."""
    rng = np.random.default_rng(RNG_SEED)
    baseline_boot = rng.choice(baseline, size=(n_boot, len(baseline)), replace=True)
    variant_boot = rng.choice(variant, size=(n_boot, len(variant)), replace=True)
    ratios = baseline_boot.mean(axis=1) / variant_boot.mean(axis=1)
    alpha = (1.0 - ci) / 2.0
    ci_lo, ci_hi = np.quantile(ratios, [alpha, 1.0 - alpha])
    return float(ratios.mean()), float(ci_lo), float(ci_hi)


def compute_speedups(df: pd.DataFrame) -> pd.DataFrame:
    """Compute bootstrap speedups over the disabled/AoT baseline."""
    baseline = df[df["config"] == "disabled"]
    rows = []

    for config_map, cache_type in ((WARM_CONFIGS, "warm"), (COLD_CONFIGS, "cold")):
        for config, label in config_map.items():
            config_df = df[df["config"] == config]
            for gpus, grp in config_df.groupby("gpus", sort=True):
                baseline_vals = baseline[baseline["gpus"] == gpus]["time_s"].to_numpy()
                variant_vals = grp["time_s"].to_numpy()
                if len(baseline_vals) == 0 or len(variant_vals) == 0:
                    continue
                speedup, ci_lo, ci_hi = bootstrap_speedup_ci(
                    baseline_vals, variant_vals
                )
                rows.append(
                    {
                        "config": config,
                        "cache": cache_type,
                        "label": label,
                        "gpus": gpus,
                        "speedup": speedup,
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
    return result.sort_values(["cache", "gpus", "label"]).reset_index(drop=True)


def speedup_axis(data: pd.DataFrame) -> tuple[float, float]:
    """Choose tight speedup limits while keeping the AoT baseline visible."""
    lower = min(0.995, math.floor((float(data["ymin"].min()) - 0.002) / 0.005) * 0.005)
    upper = max(1.10, math.ceil((float(data["ymax"].max()) + 0.003) / 0.005) * 0.005) + 0.03
    return lower, upper


def make_plot(data: pd.DataFrame):
    """Create the warm-bar plus cold-overlay speedup plot."""
    warm = data[data["cache"] == "warm"].copy()
    cold = data[data["cache"] == "cold"].copy()
    lower, upper = speedup_axis(data)
    dodge = position_dodge(width=0.8)

    plot = (
        ggplot(warm, aes(x="gpu_label", y="speedup", fill="label"))
        + geom_hline(yintercept=1.0, linetype="dashed", color="#888888", size=0.8)
        + geom_col(position=dodge, width=0.75)
        + geom_errorbar(
            aes(ymin="ymin", ymax="ymax"), position=dodge, width=0.25, size=0.6
        )
        + scale_fill_manual(values=COLORS)
        + scale_y_continuous(
            breaks=[1.0, 1.05, 1.10],
            labels=["1.0", "1.05", "1.10"],
        )
        + coord_cartesian(ylim=(lower, upper))
        + labs(x="Number of GPUs", y="Speedup over AoT")
        + theme_seaborn(style="whitegrid")
        + theme(
            axis_text_x=element_text(size=18),
            axis_text_y=element_text(size=18),
            axis_title_x=element_text(size=22),
            axis_title_y=element_text(size=13),
            axis_ticks_major_x=element_blank(),
            axis_ticks_major_y=element_blank(),
            axis_ticks_minor_x=element_blank(),
            axis_ticks_minor_y=element_blank(),
            panel_grid_major_x=element_blank(),
            panel_grid_minor_x=element_blank(),
            panel_grid_major_y=element_blank(),
            panel_grid_minor_y=element_blank(),
            legend_position="none",
            figure_size=(13.5, 3),
        )
    )

    fig = plot.draw()
    ax = fig.axes[0]

    from matplotlib.collections import PolyCollection

    polycol = next(
        (child for child in ax.get_children() if isinstance(child, PolyCollection)),
        None,
    )
    if polycol is None:
        return fig

    polycol.set_edgecolors("#111111")
    polycol.set_linewidths(1.05)

    bar_info = []
    for path, facecolor in zip(polycol.get_paths(), polycol.get_facecolors()):
        verts = path.vertices
        x_min = verts[:, 0].min()
        x_max = verts[:, 0].max()
        bar_info.append(((x_min + x_max) / 2.0, x_max - x_min, facecolor))

    bar_info.sort(key=lambda entry: entry[0])
    warm_sorted = warm.sort_values(["gpu_label", "label"]).reset_index(drop=True)
    cold_map = {
        (int(row["gpus"]), str(row["label"])): float(row["speedup"])
        for _, row in cold.iterrows()
    }

    for index, (x_center, width, facecolor) in enumerate(bar_info):
        if index >= len(warm_sorted):
            break
        row = warm_sorted.iloc[index]
        cold_speedup = cold_map.get((int(row["gpus"]), str(row["label"])))
        if cold_speedup is None:
            continue
        ax.bar(
            x_center,
            cold_speedup,
            width=width,
            color=facecolor,
            edgecolor="#111111",
            linewidth=1.05,
            hatch="////",
            zorder=3,
        )

    color_handles = [
        mpatches.Patch(facecolor=COLORS[label], edgecolor="#111111")
        for label in LABEL_ORDER
    ]
    cache_handles = [
        mpatches.Patch(facecolor="#CFCFCF", edgecolor="#111111", hatch="////"),
        mpatches.Patch(facecolor="#CFCFCF", edgecolor="#111111"),
    ]
    all_handles = color_handles + cache_handles
    all_labels = list(LABEL_ORDER) + ["Cold cache", "Warm cache"]
    ax.legend(
        all_handles,
        all_labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.98),
        ncol=len(all_handles),
        fontsize=14,
        frameon=False,
    )

    return fig


def default_output_path(input_path: str) -> str:
    """Write beside the input CSV, or beside a parent runs/ directory."""
    input_file = Path(input_path)
    output_dir = input_file.parent.parent if input_file.parent.name == "runs" else input_file.parent
    return str(output_dir / "weak-scale-speedup")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Plot weak-scaling JIT speedup over AoT for Laghos."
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
    data = compute_speedups(df)

    print(f"Loaded {len(df)} rows from {args.input}")
    print("Speedup summary (95% CI via bootstrap):")
    for cache_type in ("warm", "cold"):
        subset = data[data["cache"] == cache_type]
        if subset.empty:
            continue
        print(f"\n  {cache_type.capitalize()} cache:")
        for _, row in subset.iterrows():
            print(
                f"    {row['label']:20s}  {int(row['gpus']):>3d} GPUs  "
                f"speedup = {row['speedup']:.3f}  [{row['ymin']:.3f}, {row['ymax']:.3f}]"
            )

    fig = make_plot(data)
    fig.savefig(f"{args.output}.png", dpi=300, bbox_inches="tight")
    fig.savefig(f"{args.output}.pdf", bbox_inches="tight")
    print(f"\nSaved: {args.output}.png, {args.output}.pdf")


if __name__ == "__main__":
    main()
