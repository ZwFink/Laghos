#!/usr/bin/env python3
"""
Plot weak-scaling JIT overhead as faceted stacked bars by cache strategy for Laghos.

Each subplot corresponds to one strategy, with GPU count on the x-axis and
stacked segments for Compilation, Cache, and Other. The data comes directly
from the raw per-rank trace JSON files.

Usage:
  python3 scripts/plot-weak-scale-jit-overhead-faceted.py \
      --input runs \
      --output runs/weak-scale-jit-overhead-faceted
"""

from __future__ import annotations

import argparse
import json
import os
import re
from collections import defaultdict
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent
CACHE_ROOT = PROJECT_ROOT / ".cache"
MPL_CONFIG_DIR = CACHE_ROOT / "matplotlib"

MPL_CONFIG_DIR.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("MPLCONFIGDIR", str(MPL_CONFIG_DIR))
os.environ.setdefault("XDG_CACHE_HOME", str(CACHE_ROOT))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Patch

matplotlib.rcParams["pdf.fonttype"] = 42
matplotlib.rcParams["ps.fonttype"] = 42
matplotlib.rcParams["pdf.use14corefonts"] = False

DEFAULT_INPUT = PROJECT_ROOT / "weak-scaling-results"

SEGMENT_ORDER = ["Compilation", "Cache", "Other"]
SEGMENT_COLORS = {
    "Compilation": "#D55E00",
    "Cache": "#0072B2",
    "Other": "#999999",
}

IEEE_COLUMN_WIDTH_IN = 3.45
COLD_FIGURE_HEIGHT_IN = 2.95
WARM_FIGURE_HEIGHT_IN = 1.75
TITLE_FONT_SIZE = 8
AXIS_LABEL_FONT_SIZE = 8
TICK_FONT_SIZE = 6
LEGEND_FONT_SIZE = 6.5

COLD_CONFIGS = {
    "storage-cold": "Isolated",
    "mpi-local-cold": "Hybrid",
    "mpi-remote-cold": "Remote",
    "no-cache": "Mem. Only",
}

WARM_CONFIGS = {
    "storage-warm": "Isolated",
    "mpi-local-warm": "Hybrid",
    "mpi-remote-warm": "Remote",
}

STRATEGY_ORDER = ["Mem. Only", "Isolated", "Hybrid", "Remote"]
WARM_STRATEGY_ORDER = ["Isolated", "Hybrid", "Remote"]

TOTAL_EVENTS = {
    "jit_total": "Total __jit_launch_kernel",
    "jit_optIR": "Total proteus::optimizeIR",
    "jit_codegen": "Total proteus::codegenObjectHIP",
    "jit_store": "Total ObjectCacheChain::store",
    "jit_lookup": "Total ObjectCacheChain::lookup",
}

RUN_RE = re.compile(r"^(?P<config>.+)-r(?P<trial>\d+)-traces$")
N_BOOT = 10_000
RNG_SEED = 42


def parse_totals(trace_dir: Path) -> dict[str, float]:
    """Return mean Total-event durations across ranks, in seconds."""
    totals_s: dict[str, list[float]] = defaultdict(list)
    json_files = sorted(trace_dir.glob("trace-rank-*.json"))
    if not json_files:
        return {key: 0.0 for key in TOTAL_EVENTS}

    for json_path in json_files:
        with open(json_path) as handle:
            data = json.load(handle)
        for event in data.get("traceEvents", []):
            name = event.get("name", "")
            for key, event_name in TOTAL_EVENTS.items():
                if name == event_name:
                    totals_s[key].append(float(event.get("dur", 0)) / 1e6)

    result = {}
    for key in TOTAL_EVENTS:
        vals = totals_s.get(key, [])
        result[key] = float(np.mean(vals)) if vals else 0.0
    return result


def parse_runs(results_dir: str, cache_type: str, scales: list[int] | None) -> pd.DataFrame:
    """Parse raw trace JSON directories into per-run JIT timing records."""
    config_map = COLD_CONFIGS if cache_type == "cold" else WARM_CONFIGS
    rows = []
    base_dir = Path(results_dir)

    if scales is None:
        scales = sorted(
            int(d.name.removesuffix("gpu"))
            for d in base_dir.iterdir()
            if d.is_dir() and d.name.endswith("gpu") and d.name.removesuffix("gpu").isdigit()
        )

    for gpus in scales:
        scale_dir = base_dir / f"{gpus}gpu"
        if not scale_dir.is_dir():
            continue
        for trace_dir in sorted(scale_dir.glob("*-traces")):
            if not trace_dir.is_dir():
                continue
            match = RUN_RE.match(trace_dir.name)
            if not match:
                continue
            config = match.group("config")
            if config not in config_map:
                continue
            trial = int(match.group("trial"))
            totals = parse_totals(trace_dir)
            rows.append(
                {
                    "config": config,
                    "label": config_map[config],
                    "cache": cache_type,
                    "gpus": gpus,
                    "trial": trial,
                    **totals,
                }
            )

    if not rows:
        raise ValueError(
            f"No matching {cache_type} trace directories found under {results_dir}"
        )

    return pd.DataFrame(rows)


def compute_segments(df: pd.DataFrame) -> pd.DataFrame:
    """Compute stacked-bar segment values and bootstrap CI on displayed total."""
    df = df.copy()
    df["Compilation"] = df["jit_optIR"] + df["jit_codegen"]
    df["Cache"] = df["jit_lookup"] + df["jit_store"]
    accounted = df["Compilation"] + df["Cache"]
    df["Other"] = (df["jit_total"] - accounted).clip(lower=0.0)

    warm_mask = df["cache"] == "warm"
    df.loc[warm_mask, "Compilation"] = 0.0
    df["display_total"] = df[SEGMENT_ORDER].sum(axis=1)

    agg = (
        df.groupby(["label", "gpus"], observed=True)[SEGMENT_ORDER]
        .mean()
        .reset_index()
    )
    agg["total"] = agg[SEGMENT_ORDER].sum(axis=1)

    rng = np.random.default_rng(RNG_SEED)
    ci_lo = []
    ci_hi = []
    for _, row in agg.iterrows():
        vals = df.loc[
            (df["label"] == row["label"]) & (df["gpus"] == row["gpus"]),
            "display_total",
        ].to_numpy()
        if len(vals) < 2:
            ci_lo.append(float(vals[0]) if len(vals) == 1 else float(row["total"]))
            ci_hi.append(float(vals[0]) if len(vals) == 1 else float(row["total"]))
            continue
        boot = rng.choice(vals, size=(N_BOOT, len(vals)), replace=True)
        means = boot.mean(axis=1)
        lo, hi = np.quantile(means, [0.025, 0.975])
        ci_lo.append(float(lo))
        ci_hi.append(float(hi))

    agg["ci_lo"] = ci_lo
    agg["ci_hi"] = ci_hi
    return agg


def make_plot(agg: pd.DataFrame, cache_type: str):
    """Create faceted stacked-bar JIT-overhead plots by strategy."""
    gpu_counts = sorted(agg["gpus"].unique())
    x_positions = np.arange(len(gpu_counts))
    agg_indexed = agg.set_index(["label", "gpus"])
    strategy_order = STRATEGY_ORDER if cache_type == "cold" else WARM_STRATEGY_ORDER

    if cache_type == "cold":
        fig, axes = plt.subplots(
            2,
            2,
            figsize=(IEEE_COLUMN_WIDTH_IN, COLD_FIGURE_HEIGHT_IN),
            sharex=True,
            sharey=True,
        )
        axes = axes.flatten()
    else:
        fig, axes = plt.subplots(
            1,
            3,
            figsize=(IEEE_COLUMN_WIDTH_IN, WARM_FIGURE_HEIGHT_IN),
            sharex=True,
            sharey=True,
        )
        axes = np.atleast_1d(axes)

    for ax, strategy in zip(axes, strategy_order):
        bottoms = np.zeros(len(gpu_counts))
        for segment in SEGMENT_ORDER:
            vals = np.array(
                [
                    float(agg_indexed.at[(strategy, gpus), segment])
                    if (strategy, gpus) in agg_indexed.index
                    else 0.0
                    for gpus in gpu_counts
                ]
            )
            ax.bar(
                x_positions,
                vals,
                width=0.72,
                bottom=bottoms,
                color=SEGMENT_COLORS[segment],
                edgecolor="white",
                linewidth=0.6,
            )
            bottoms += vals

        ci_los = np.array(
            [
                float(agg_indexed.at[(strategy, gpus), "ci_lo"])
                if (strategy, gpus) in agg_indexed.index
                else 0.0
                for gpus in gpu_counts
            ]
        )
        ci_his = np.array(
            [
                float(agg_indexed.at[(strategy, gpus), "ci_hi"])
                if (strategy, gpus) in agg_indexed.index
                else 0.0
                for gpus in gpu_counts
            ]
        )
        yerr = np.array([bottoms - ci_los, ci_his - bottoms])
        ax.errorbar(
            x_positions,
            bottoms,
            yerr=yerr,
            fmt="none",
            ecolor="black",
            capsize=3,
            linewidth=1.0,
            capthick=1.0,
        )

        ax.set_title(strategy, fontsize=TITLE_FONT_SIZE, pad=4)
        ax.set_xticks(x_positions)
        ax.set_xticklabels([str(g) for g in gpu_counts], fontsize=TICK_FONT_SIZE)
        ax.tick_params(axis="y", labelsize=TICK_FONT_SIZE, length=0)
        ax.tick_params(axis="x", labelsize=TICK_FONT_SIZE, length=0, pad=1)
        ax.grid(axis="y", color="#D9D9D9", linewidth=0.6)
        ax.grid(axis="x", visible=False)
        ax.set_axisbelow(True)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.spines["left"].set_color("#BDBDBD")
        ax.spines["bottom"].set_color("#BDBDBD")

    for ax in axes[len(strategy_order):]:
        ax.set_visible(False)

    fig.supxlabel("Number of GPUs", fontsize=AXIS_LABEL_FONT_SIZE, y=0.03)
    fig.supylabel("JIT Overhead (s)", fontsize=AXIS_LABEL_FONT_SIZE, x=0.03)

    legend_segments = SEGMENT_ORDER if cache_type == "cold" else ["Cache", "Other"]
    handles = [
        Patch(facecolor=SEGMENT_COLORS[segment], edgecolor="none", label=segment)
        for segment in legend_segments
    ]
    fig.legend(
        handles=handles,
        loc="upper center",
        bbox_to_anchor=(0.12, 0.915, 0.76, 0.08),
        ncol=len(handles),
        mode="expand",
        frameon=False,
        fontsize=LEGEND_FONT_SIZE,
        columnspacing=0.9,
        handletextpad=0.4,
        borderaxespad=0.0,
    )
    if cache_type == "cold":
        fig.subplots_adjust(
            left=0.13,
            right=0.98,
            bottom=0.12,
            top=0.82,
            wspace=0.08,
            hspace=0.24,
        )
    else:
        fig.subplots_adjust(
            left=0.13,
            right=0.98,
            bottom=0.24,
            top=0.76,
            wspace=0.08,
        )
    return fig


def default_output_path(input_path: str) -> str:
    """Write in the input directory, or beside it when the input is runs/."""
    input_dir = Path(input_path)
    output_dir = input_dir.parent if input_dir.name == "runs" else input_dir
    return str(output_dir / "weak-scale-jit-overhead-faceted")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Plot weak-scaling JIT overhead in faceted stacked bars for Laghos."
    )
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
    parser.add_argument(
        "--scales",
        nargs="+",
        type=int,
        default=None,
        help="GPU scales to include (default: auto-detect from data directory)",
    )
    parser.add_argument(
        "--cache",
        choices=["cold", "warm", "both"],
        default="both",
        help="Which cache temperature to plot",
    )
    args = parser.parse_args()

    if args.output is None:
        args.output = default_output_path(args.input)
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)

    cache_types = ["cold", "warm"] if args.cache == "both" else [args.cache]

    for cache_type in cache_types:
        df = parse_runs(args.input, cache_type, args.scales)
        agg = compute_segments(df)

        print(f"\nJIT overhead summary — {cache_type} (seconds, averaged across trials):")
        summary = agg.set_index(["gpus", "label"])[SEGMENT_ORDER + ["total"]]
        print(summary.to_string(float_format="{:.3f}".format))

        suffix = f"-{cache_type}" if args.cache == "both" else ""
        output_stem = f"{args.output}{suffix}"
        Path(output_stem).parent.mkdir(parents=True, exist_ok=True)

        fig = make_plot(agg, cache_type)
        fig.savefig(f"{output_stem}.png", dpi=300, bbox_inches="tight")
        fig.savefig(f"{output_stem}.pdf", bbox_inches="tight")
        plt.close(fig)
        print(f"Saved: {output_stem}.png, {output_stem}.pdf")


if __name__ == "__main__":
    main()
