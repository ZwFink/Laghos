#!/usr/bin/env python3
"""Plot median compilations per rank with IQR bands for Laghos weak scaling.

Reads the raw per-rank trace JSON files directly. For each rank, we use the
``Total CompilationTask::compile`` count when present and fall back to counting
``CompilationTask::compile`` events otherwise.

Usage:
  python3 scripts/plot-weak-scale-compilations-per-rank-median-iqr.py \
      --input runs \
      --output runs/weak-scale-compilations-per-rank-median-iqr
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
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

matplotlib.rcParams["pdf.fonttype"] = 42
matplotlib.rcParams["ps.fonttype"] = 42
matplotlib.rcParams["pdf.use14corefonts"] = False

DEFAULT_INPUT = PROJECT_ROOT / "weak-scaling-results"

COLORS = {
    "Isolated": "#0072B2",
    "Hybrid": "#E69F00",
    "Remote": "#009E73",
}

MARKERS = {
    "Isolated": "o",
    "Hybrid": "s",
    "Remote": "^",
}

CACHE_ORDER = ["Isolated", "Hybrid", "Remote"]

CONFIG_LABELS = {
    "storage-cold": "Isolated",
    "mpi-local-cold": "Hybrid",
    "mpi-remote-cold": "Remote",
}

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


def default_cache_path(input_path: str) -> str:
    return str(
        Path(input_path) / ".plot-weak-scale-compilations-per-rank-median-iqr-cache.pkl"
    )


def build_cache_metadata(results_dir: str) -> dict[str, object]:
    base_dir = Path(results_dir)
    digest = hashlib.sha256()
    file_count = 0

    for json_path in sorted(base_dir.glob("*gpu/*-traces/trace-rank-*.json")):
        if not json_path.is_file():
            continue
        stat = json_path.stat()
        digest.update(str(json_path.relative_to(base_dir)).encode("utf-8"))
        digest.update(str(stat.st_mtime_ns).encode("utf-8"))
        digest.update(str(stat.st_size).encode("utf-8"))
        file_count += 1

    return {
        "version": 1,
        "signature": digest.hexdigest(),
        "trace_file_count": file_count,
    }


def load_cached_data(cache_path: str, metadata: dict[str, object]):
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
    gpu_order = payload.get("gpu_order")
    if not isinstance(df, pd.DataFrame) or not isinstance(gpu_order, list):
        return None
    return df, gpu_order


def save_cached_data(
    cache_path: str,
    metadata: dict[str, object],
    df: pd.DataFrame,
    gpu_order: list[int],
) -> None:
    cache_file = Path(cache_path)
    cache_file.parent.mkdir(parents=True, exist_ok=True)
    pd.to_pickle(
        {"metadata": metadata, "data": df, "gpu_order": gpu_order},
        cache_file,
    )


def load_data(results_dir: str) -> pd.DataFrame:
    """Load per-rank compilation counts from raw weak-scaling trace JSONs."""
    rows = []
    base_dir = Path(results_dir)

    gpu_order = sorted(
        [
            int(scale_dir.name.removesuffix("gpu"))
            for scale_dir in base_dir.glob("*gpu")
            if scale_dir.is_dir() and scale_dir.name.removesuffix("gpu").isdigit()
        ]
    )

    for gpus in gpu_order:
        scale_dir = base_dir / f"{gpus}gpu"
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
    df["Cache"] = pd.Categorical(df["Cache"], categories=CACHE_ORDER, ordered=True)
    return df, gpu_order


def summarize(df: pd.DataFrame) -> pd.DataFrame:
    """Compute median and IQR across per-rank compilation counts."""
    return (
        df.groupby(["Cache", "GPUs"], observed=True)["compilations"]
        .agg(
            median="median",
            q1=lambda s: s.quantile(0.25),
            q3=lambda s: s.quantile(0.75),
        )
        .reset_index()
    )


def make_plot(summary: pd.DataFrame, gpu_order: list[int]):
    fig, ax = plt.subplots(figsize=(3.8, 2.7))
    x = np.arange(len(gpu_order))

    for cache in CACHE_ORDER:
        cache_df = summary[summary["Cache"] == cache].set_index("GPUs").reindex(gpu_order)
        median = cache_df["median"].to_numpy(dtype=float)
        q1 = cache_df["q1"].to_numpy(dtype=float)
        q3 = cache_df["q3"].to_numpy(dtype=float)

        ax.fill_between(
            x,
            q1,
            q3,
            color=COLORS[cache],
            alpha=0.18,
            linewidth=0,
        )
        ax.plot(
            x,
            median,
            color=COLORS[cache],
            marker=MARKERS[cache],
            markersize=4.2,
            linewidth=1.8,
            label=cache,
        )

    ax.set_xticks(x, [str(gpu) for gpu in gpu_order])
    ax.set_xlabel("GPUs", fontsize=9)
    ax.set_ylabel("Median Compilations per Rank", fontsize=9)
    ax.tick_params(axis="both", labelsize=8, length=0)
    ax.grid(axis="y", color="#D9D9D9", linewidth=0.6)
    ax.grid(axis="x", visible=False)
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#BDBDBD")
    ax.spines["bottom"].set_color("#BDBDBD")
    ax.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, 1.18),
        ncol=3,
        frameon=False,
        fontsize=7,
        columnspacing=1.2,
        handlelength=1.8,
        handletextpad=0.4,
    )

    fig.tight_layout(pad=0.4)
    return fig


def default_output_path(input_path: str) -> str:
    """Write in the input directory, or beside it when the input is runs/."""
    input_dir = Path(input_path)
    output_dir = input_dir.parent if input_dir.name == "runs" else input_dir
    return str(output_dir / "weak-scale-compilations-per-rank-median-iqr")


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
    parser.add_argument(
        "--cache-path",
        default=None,
        help="Path to parsed-data cache pickle (default: <input>/.plot-weak-scale-compilations-per-rank-median-iqr-cache.pkl)",
    )
    parser.add_argument(
        "--no-parse-cache",
        action="store_true",
        help="Disable parsed-data cache and always reparse JSON traces",
    )
    args = parser.parse_args()

    if args.output is None:
        args.output = default_output_path(args.input)
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)

    cache_path = args.cache_path or default_cache_path(args.input)
    cache_metadata = build_cache_metadata(args.input)
    cached = None if args.no_parse_cache else load_cached_data(cache_path, cache_metadata)
    if cached is None:
        df, gpu_order = load_data(args.input)
        if not args.no_parse_cache:
            save_cached_data(cache_path, cache_metadata, df, gpu_order)
            print(f"Saved parsed-data cache to {cache_path}")
    else:
        df, gpu_order = cached
        print(f"Loaded parsed-data cache from {cache_path}")

    summary = summarize(df)
    fig = make_plot(summary, gpu_order)
    fig.savefig(f"{args.output}.png", dpi=300, bbox_inches="tight")
    fig.savefig(f"{args.output}.pdf", bbox_inches="tight")
    print(f"Saved {args.output}.png and {args.output}.pdf")


if __name__ == "__main__":
    main()
