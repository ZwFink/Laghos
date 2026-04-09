#!/usr/bin/env python3
"""
Plot weak-scaling JIT speedup over AoT as horizontal stacked bars for Laghos.

Reads the per-run weak-scaling summary CSV produced by analyze-weak-scaling.py.

Usage:
  python3 scripts/plot-weak-scale-speedup-horizontal-stacked.py \
      --input runs/weak-scaling-highorder-summary.csv \
      --output runs/weak-scale-speedup-horizontal-stacked
"""

from __future__ import annotations

import argparse
import hashlib
import os
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent
CACHE_ROOT = PROJECT_ROOT / ".cache"
MPL_CONFIG_DIR = CACHE_ROOT / "matplotlib"
FONTCONFIG_CACHE_DIR = CACHE_ROOT / "fontconfig"

MPL_CONFIG_DIR.mkdir(parents=True, exist_ok=True)
FONTCONFIG_CACHE_DIR.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("MPLCONFIGDIR", str(MPL_CONFIG_DIR))
os.environ.setdefault("XDG_CACHE_HOME", str(CACHE_ROOT))
os.environ.setdefault("FONTCONFIG_PATH", "/opt/homebrew/etc/fonts")
os.environ.setdefault("FONTCONFIG_FILE", "/opt/homebrew/etc/fonts/fonts.conf")

import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import rcParams
from matplotlib import use as mpl_use

mpl_use("Agg")
rcParams["pdf.fonttype"] = 42
rcParams["ps.fonttype"] = 42
rcParams["pdf.use14corefonts"] = False

DEFAULT_INPUT = PROJECT_ROOT / "weak-scaling-highorder-results" / "weak-scaling-highorder-summary.csv"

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
PANEL_WIDTH = 2.4
FIGURE_HEIGHT = 3.6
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


def default_cache_path(input_path: str) -> str:
    input_file = Path(input_path)
    return str(input_file.parent / ".plot-weak-scale-speedup-horizontal-stacked-cache.pkl")


def build_cache_metadata(input_path: str) -> dict[str, object]:
    input_file = Path(input_path)
    stat = input_file.stat()
    digest = hashlib.sha256()
    digest.update(input_file.name.encode("utf-8"))
    digest.update(str(stat.st_mtime_ns).encode("utf-8"))
    digest.update(str(stat.st_size).encode("utf-8"))
    return {
        "version": 1,
        "signature": digest.hexdigest(),
        "input_name": input_file.name,
    }


def load_cached_summary(cache_path: str, metadata: dict[str, object]) -> pd.DataFrame | None:
    cache_file = Path(cache_path)
    if not cache_file.exists():
        return None

    try:
        payload = pd.read_pickle(cache_file)
    except Exception as exc:
        print(f"WARNING: failed to read cache {cache_path}: {exc}")
        return None

    if payload.get("metadata") != metadata:
        return None

    df = payload.get("data")
    if not isinstance(df, pd.DataFrame):
        return None
    return df


def save_cached_summary(
    cache_path: str, metadata: dict[str, object], df: pd.DataFrame
) -> None:
    cache_file = Path(cache_path)
    cache_file.parent.mkdir(parents=True, exist_ok=True)
    pd.to_pickle({"metadata": metadata, "data": df}, cache_file)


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
    return result.sort_values(["cache", "gpus", "label"]).reset_index(drop=True)


def make_plot(
    data: pd.DataFrame, show_legend: bool = True, show_x_label: bool = True
):
    gpu_values = sorted(int(g) for g in data["gpus"].unique())
    n_panels = len(gpu_values)
    fig, axes = plt.subplots(
        1,
        n_panels,
        figsize=(PANEL_WIDTH * n_panels, FIGURE_HEIGHT),
        sharey=True,
        sharex=True,
    )
    if n_panels == 1:
        axes = [axes]

    warm_map = {
        (int(row["gpus"]), str(row["label"])): row
        for _, row in data[data["cache"] == "warm"].iterrows()
    }
    cold_map = {
        (int(row["gpus"]), str(row["label"])): row
        for _, row in data[data["cache"] == "cold"].iterrows()
    }

    y_positions = np.arange(len(LABEL_ORDER), dtype=float)[::-1]
    y_map = {label: y for label, y in zip(LABEL_ORDER, y_positions)}

    x_min = min(float(data["ymin"].min()), 0.95)
    x_max = max(float(data["ymax"].max()), 1.05)
    x_pad = max(0.03, 0.06 * (x_max - x_min))
    x_lo = max(0.0, x_min - x_pad)
    x_hi = x_max + x_pad

    for ax, gpus in zip(axes, gpu_values):
        ax.axvline(1.0, linestyle="dashed", color="#999999", linewidth=1.6, zorder=1)

        for label in LABEL_ORDER:
            y = y_map[label]
            warm_row = warm_map.get((gpus, label))
            cold_row = cold_map.get((gpus, label))
            color = COLORS[label]

            if cold_row is not None:
                cold_speedup = float(cold_row["speedup"])
            elif warm_row is not None:
                cold_speedup = float(warm_row["speedup"])
            else:
                cold_speedup = 0.0

            warm_speedup = float(warm_row["speedup"]) if warm_row is not None else None
            warm_delta = (
                max(0.0, warm_speedup - cold_speedup)
                if warm_row is not None and cold_row is not None
                else 0.0
            )

            if cold_speedup > 0:
                ax.barh(
                    y,
                    cold_speedup,
                    height=0.62,
                    color=color,
                    edgecolor="#111111",
                    linewidth=1.05,
                    zorder=2,
                )

            if warm_delta > 0:
                ax.barh(
                    y,
                    warm_delta,
                    left=cold_speedup,
                    height=0.62,
                    color=color,
                    edgecolor="#111111",
                    linewidth=1.05,
                    hatch="////",
                    zorder=3,
                )

            if warm_row is not None:
                ax.errorbar(
                    warm_speedup,
                    y,
                    xerr=np.array(
                        [
                            [warm_speedup - float(warm_row["ymin"])],
                            [float(warm_row["ymax"]) - warm_speedup],
                        ]
                    ),
                    fmt="none",
                    ecolor="#111111",
                    elinewidth=1.2,
                    capsize=4,
                    zorder=4,
                )

        ax.set_title(f"{gpus} GPUs", fontsize=18, pad=10)
        ax.set_xlim(x_lo, x_hi)
        ax.set_ylim(-0.6, len(LABEL_ORDER) - 0.4)
        ax.grid(axis="x", color="#E6E6E6", linewidth=0.8)
        ax.grid(axis="y", visible=False)
        ax.tick_params(axis="x", labelsize=16)
        ax.tick_params(axis="y", length=0, labelsize=18)
        ax.set_facecolor("white")
        for spine in ax.spines.values():
            spine.set_color("#DDDDDD")

    axes[0].set_yticks(y_positions)
    axes[0].set_yticklabels(LABEL_ORDER, fontsize=18)
    for ax in axes[1:]:
        ax.tick_params(labelleft=False)

    if show_x_label:
        fig.supxlabel("Speedup over AoT", fontsize=22, y=0.06)

    if show_legend:
        strategy_handles = [
            mpatches.Patch(facecolor=COLORS[label], edgecolor="#111111")
            for label in LABEL_ORDER
        ]
        cache_handles = [
            mpatches.Patch(facecolor="#CFCFCF", edgecolor="#111111"),
            mpatches.Patch(facecolor="#CFCFCF", edgecolor="#111111", hatch="////"),
        ]
        strategy_legend = fig.legend(
            strategy_handles,
            list(LABEL_ORDER),
            title="Strategy",
            loc="upper center",
            bbox_to_anchor=(0.34, 1.05),
            ncol=len(strategy_handles),
            fontsize=13,
            title_fontsize=13,
            frameon=False,
        )
        cache_legend = fig.legend(
            cache_handles,
            ["Cold cache", "Warm cache"],
            title="Cache state",
            loc="upper center",
            bbox_to_anchor=(0.82, 1.05),
            ncol=len(cache_handles),
            fontsize=13,
            title_fontsize=13,
            frameon=False,
        )
        fig.add_artist(strategy_legend)
        fig.add_artist(cache_legend)

    fig.patch.set_facecolor("white")
    if show_legend:
        fig.subplots_adjust(left=0.14, right=0.995, bottom=0.20, top=0.76, wspace=0.14)
    else:
        bottom = 0.24 if show_x_label else 0.18
        fig.subplots_adjust(left=0.14, right=0.995, bottom=bottom, top=0.86, wspace=0.14)
    return fig


def default_output_path(input_path: str) -> str:
    """Write beside the input CSV, or beside a parent runs/ directory."""
    input_file = Path(input_path)
    output_dir = input_file.parent.parent if input_file.parent.name == "runs" else input_file.parent
    return str(output_dir / "weak-scale-speedup-horizontal-stacked")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Plot weak-scaling JIT speedup over AoT as horizontal stacked bars for Laghos."
    )
    parser.add_argument(
        "--input",
        default=str(DEFAULT_INPUT),
        help="Path to weak-scaling-highorder-summary.csv",
    )
    parser.add_argument(
        "--output",
        default=None,
        help="Output file stem (produces .png and .pdf). Defaults beside the input CSV.",
    )
    parser.add_argument(
        "--no-legend",
        action="store_true",
        default=False,
        help="Disable the legend on the plot",
    )
    parser.add_argument(
        "--no-x-label",
        action="store_true",
        default=False,
        help="Hide the x-axis label",
    )
    parser.add_argument(
        "--cache-path",
        default=None,
        help="Path to parsed-data cache pickle (default: <input-dir>/.plot-weak-scale-speedup-horizontal-stacked-cache.pkl)",
    )
    parser.add_argument(
        "--no-parse-cache",
        action="store_true",
        help="Disable parsed-data cache and always reparse the input summary",
    )
    args = parser.parse_args()

    if args.output is None:
        args.output = default_output_path(args.input)
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)

    cache_path = args.cache_path or default_cache_path(args.input)
    cache_metadata = build_cache_metadata(args.input)
    df = None if args.no_parse_cache else load_cached_summary(cache_path, cache_metadata)
    if df is None:
        df = load_summary(args.input)
        if not args.no_parse_cache:
            save_cached_summary(cache_path, cache_metadata, df)
            print(f"Saved parsed-data cache to {cache_path}")
    else:
        print(f"Loaded parsed-data cache from {cache_path}")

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

    fig = make_plot(
        data,
        show_legend=not args.no_legend,
        show_x_label=not args.no_x_label,
    )
    fig.savefig(f"{args.output}.png", dpi=300, bbox_inches="tight")
    fig.savefig(f"{args.output}.pdf", bbox_inches="tight")
    print(f"\nSaved: {args.output}.png, {args.output}.pdf")


if __name__ == "__main__":
    main()
