#!/usr/bin/env python3
"""
Plot weak-scaling JIT overhead comparison across cache strategies for Laghos.

Shows only the JIT overhead segments (Compilation + Cache + Other) as stacked
bars, with GPU count on the x-axis and hatching to distinguish cache
strategies. The data comes directly from the raw per-rank trace JSON files.

Usage:
  python3 scripts/plot-weak-scale-jit-overhead.py \
      --input weak-scaling-results \
      --output weak-scaling-results/weak-scale-jit-overhead
"""

from __future__ import annotations

import argparse
import json
import math
import re
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Patch

matplotlib.rcParams["pdf.fonttype"] = 42
matplotlib.rcParams["ps.fonttype"] = 42
matplotlib.rcParams["pdf.use14corefonts"] = False

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent
DEFAULT_INPUT = PROJECT_ROOT / "weak-scaling-results"

SEGMENT_ORDER = ["Compilation", "Cache", "Other"]
SEGMENT_COLORS = {
    "Compilation": "#EE6677",
    "Cache": "#228833",
    "Other": "#AA3377",
}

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
STRATEGY_HATCHES = {
    "Mem. Only": "",      # solid (no hatch) — baseline
    "Isolated": "//",
    "Hybrid": "xx",
    "Remote": "..",
}

TOTAL_EVENTS = {
    "jit_total": "Total __jit_launch_kernel",
    "jit_optIR": "Total proteus::optimizeIR",
    "jit_codegen": "Total proteus::codegenObjectHIP",
    "jit_store": "Total ObjectCacheChain::store",
    "jit_lookup": "Total ObjectCacheChain::lookup",
}

RUN_RE = re.compile(r"^(?P<config>.+)-r(?P<trial>\d+)-traces$")
DEFAULT_SCALES = None  # auto-detect from data directory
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

    if scales is None:
        # Auto-detect GPU scales from directory names like "4gpu", "32gpu", etc.
        scales = sorted(
            int(d.name.removesuffix("gpu"))
            for d in Path(results_dir).iterdir()
            if d.is_dir() and d.name.endswith("gpu") and d.name.removesuffix("gpu").isdigit()
        )

    for gpus in scales:
        scale_dir = Path(results_dir) / f"{gpus}gpu"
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


def y_limit(agg: pd.DataFrame) -> float:
    """Choose a clean upper y limit."""
    ymax = float(agg["ci_hi"].max())
    if ymax <= 2:
        step = 0.25
    elif ymax <= 5:
        step = 0.5
    elif ymax <= 10:
        step = 1.0
    else:
        step = 2.0
    return math.ceil(ymax / step) * step


def make_plot(agg: pd.DataFrame, show_legend: bool = True):
    """Create the stacked-bar overhead plot."""
    gpu_counts = sorted(agg["gpus"].unique())
    strategies = [label for label in STRATEGY_ORDER if label in set(agg["label"])]

    n_groups = len(gpu_counts)
    bar_width = 0.18 if len(strategies) == 4 else 0.22
    group_width = len(strategies) * bar_width
    x_positions = np.arange(n_groups)

    fig, ax = plt.subplots(figsize=(12, 6))

    for strategy_index, strategy in enumerate(strategies):
        offsets = (
            x_positions - group_width / 2.0 + (strategy_index + 0.5) * bar_width
        )
        hatch = STRATEGY_HATCHES[strategy]
        bottoms = np.zeros(n_groups)

        for segment in SEGMENT_ORDER:
            values = []
            for gpus in gpu_counts:
                row = agg[(agg["label"] == strategy) & (agg["gpus"] == gpus)]
                values.append(row[segment].iloc[0] if not row.empty else 0.0)
            values = np.asarray(values)

            ax.bar(
                offsets,
                values,
                bar_width,
                bottom=bottoms,
                color=SEGMENT_COLORS[segment],
                hatch=hatch,
                edgecolor="#111111",
                linewidth=0.8,
            )
            bottoms += values

        # Error bars (bootstrap 95% CI on total JIT overhead)
        ci_los = []
        ci_his = []
        for gpus in gpu_counts:
            row = agg[(agg["label"] == strategy) & (agg["gpus"] == gpus)]
            if not row.empty:
                ci_los.append(row["ci_lo"].iloc[0])
                ci_his.append(row["ci_hi"].iloc[0])
            else:
                ci_los.append(0.0)
                ci_his.append(0.0)
        ci_los = np.asarray(ci_los)
        ci_his = np.asarray(ci_his)
        yerr = np.array([bottoms - ci_los, ci_his - bottoms])
        ax.errorbar(offsets, bottoms, yerr=yerr, fmt='none', ecolor='black',
                     capsize=8, linewidth=2.0, capthick=2.0)

    ax.set_xticks(x_positions)
    ax.set_xticklabels([str(g) for g in gpu_counts], fontsize=18)
    ax.set_xlabel("Number of GPUs", fontsize=22)
    ax.set_ylabel("JIT Overhead (s)", fontsize=22)
    ax.tick_params(axis="y", labelsize=18, length=0)
    ax.tick_params(axis="x", length=0)
    ax.set_ylim(0, y_limit(agg))
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(False)

    fig.tight_layout()

    if show_legend:
        segment_handles = [
            Patch(
                facecolor=SEGMENT_COLORS[segment],
                edgecolor="#111111",
                linewidth=0.6,
                label=segment,
            )
            for segment in ["Cache", "Compilation", "Other"]
        ]
        strategy_handles = [
            Patch(
                facecolor="#CFCFCF",
                edgecolor="#111111",
                linewidth=0.6,
                hatch=STRATEGY_HATCHES[strategy],
                label=strategy,
            )
            for strategy in strategies
        ]
        # 3-column legend: col1 = segments, col2+col3 = strategies.
        # matplotlib ncol fills column-by-column, so group handles by column:
        #   Col 1: Cache, Compilation, Other  (segments)
        #   Col 2: Mem. Only, Isolated       (strategies)
        #   Col 3: Hybrid, Remote            (strategies)
        blank = Patch(facecolor="none", edgecolor="none", label=" ")
        # Pad strategy_handles to 4 entries (may be 3 for warm plots)
        strat_padded = strategy_handles + [blank] * (4 - len(strategy_handles))
        legend_handles = [
            segment_handles[0], segment_handles[1], segment_handles[2],
            strat_padded[0], strat_padded[1], blank,
            strat_padded[2], strat_padded[3], blank,
        ]
        ax.legend(
            handles=legend_handles,
            labels=[h.get_label() for h in legend_handles],
            loc="upper left",
            bbox_to_anchor=(0.28, 0.98),
            fontsize=16,
            ncol=3,
            frameon=False,
            handlelength=1.8,
            handleheight=1.4,
            columnspacing=1.0,
        )

    return fig


def default_output_path(input_path: str) -> str:
    """Write in the input directory, or beside it when the input is runs/."""
    input_dir = Path(input_path)
    output_dir = input_dir.parent if input_dir.name == "runs" else input_dir
    return str(output_dir / "weak-scale-jit-overhead")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Plot weak-scaling JIT overhead comparison across cache strategies for Laghos."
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
        show_legend = (cache_type == "cold") if args.cache == "both" else True

        fig = make_plot(agg, show_legend=show_legend)
        fig.savefig(f"{output_stem}.png", dpi=300, bbox_inches="tight")
        fig.savefig(f"{output_stem}.pdf", bbox_inches="tight")
        plt.close(fig)
        print(f"Saved: {output_stem}.png, {output_stem}.pdf")


if __name__ == "__main__":
    main()
