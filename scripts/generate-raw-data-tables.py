#!/usr/bin/env python3
"""
Generate raw_data.md — a markdown file with all weak-scaling experiment tables.

Mirrors the CloverLeaf raw_data.md format with bootstrap 95% CIs.

Usage:
  python3 scripts/generate-raw-data-tables.py \
      --input weak-scaling-highorder-results/weak-scaling-highorder-summary.csv \
      --traces weak-scaling-highorder-results \
      --output weak-scaling-highorder-results/raw_data.md
"""

from __future__ import annotations

import argparse
import json
import re
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

N_BOOT = 10_000
RNG_SEED = 42

# ── Label maps (must match the plotting scripts) ─────────────────────────
WARM_CONFIGS = {
    "storage-warm": "Storage",
    "mpi-local-warm": "MPI Local Lookup",
    "mpi-remote-warm": "MPI Remote Lookup",
    "no-cache": "No Cache",
}
COLD_CONFIGS = {
    "storage-cold": "Storage",
    "mpi-local-cold": "MPI Local Lookup",
    "mpi-remote-cold": "MPI Remote Lookup",
}
AOT_CONFIG = "disabled"

WARM_LABEL_ORDER = ["AoT", "Storage", "MPI Local Lookup", "MPI Remote Lookup", "No Cache"]
SPEEDUP_WARM_ORDER = ["No Cache", "Storage", "MPI Local Lookup", "MPI Remote Lookup"]
SPEEDUP_COLD_ORDER = ["Storage", "MPI Local Lookup", "MPI Remote Lookup"]

JIT_STRATEGY_ORDER_COLD = ["No Cache", "Storage", "MPI Local Lookup", "MPI Remote Lookup"]
JIT_STRATEGY_ORDER_WARM = ["Storage", "MPI Local Lookup", "MPI Remote Lookup"]

TOTAL_EVENTS = {
    "jit_total": "Total __jit_launch_kernel",
    "jit_optIR": "Total proteus::optimizeIR",
    "jit_codegen": "Total proteus::codegenObjectHIP",
    "jit_store": "Total ObjectCacheChain::store",
    "jit_lookup": "Total ObjectCacheChain::lookup",
}

RUN_RE = re.compile(r"^(?P<config>.+)-r(?P<trial>\d+)-traces$")

COMPILE_CONFIG_LABELS = {
    "storage-cold": "Storage",
    "mpi-local-cold": "MPI Local Lookup",
    "mpi-remote-cold": "MPI Remote Lookup",
}


# ── Bootstrap helpers ─────────────────────────────────────────────────────
def bootstrap_mean_ci(values: np.ndarray) -> tuple[float, float, float]:
    rng = np.random.default_rng(RNG_SEED)
    boot = rng.choice(values, size=(N_BOOT, len(values)), replace=True)
    means = boot.mean(axis=1)
    ci_lo, ci_hi = np.quantile(means, [0.025, 0.975])
    return float(values.mean()), float(ci_lo), float(ci_hi)


def bootstrap_speedup_ci(
    baseline: np.ndarray, variant: np.ndarray
) -> tuple[float, float, float]:
    rng = np.random.default_rng(RNG_SEED)
    b_boot = rng.choice(baseline, size=(N_BOOT, len(baseline)), replace=True)
    v_boot = rng.choice(variant, size=(N_BOOT, len(variant)), replace=True)
    ratios = b_boot.mean(axis=1) / v_boot.mean(axis=1)
    ci_lo, ci_hi = np.quantile(ratios, [0.025, 0.975])
    return float(ratios.mean()), float(ci_lo), float(ci_hi)


def fmt_ci(mean: float, lo: float, hi: float, precision: int = 1) -> str:
    return f"{mean:.{precision}f} [{lo:.{precision}f}, {hi:.{precision}f}]"


# ── Table 1: End-to-End Runtime (solver_time_s, warm cache) ──────────────
def table_runtime(df: pd.DataFrame) -> str:
    all_configs = {AOT_CONFIG: "AoT", **WARM_CONFIGS}
    sub = df[df["config"].isin(all_configs)].copy()
    gpu_counts = sorted(sub["gpus"].unique())

    lines = [
        "## 1. End-to-End Runtime (seconds, warm cache)\n",
        "Source: `scripts/plot-weak-scale-runtime.py`\n",
        "| GPUs | " + " | ".join(WARM_LABEL_ORDER) + " |",
        "|-----:" + "|--------:" * len(WARM_LABEL_ORDER) + "|",
    ]

    for gpus in gpu_counts:
        cells = [f"{gpus:>5d}"]
        for label in WARM_LABEL_ORDER:
            config = [k for k, v in all_configs.items() if v == label][0]
            vals = sub[(sub["gpus"] == gpus) & (sub["config"] == config)]["time_s"].to_numpy()
            if len(vals) == 0:
                cells.append("—")
            else:
                m, lo, hi = bootstrap_mean_ci(vals)
                cells.append(fmt_ci(m, lo, hi))
        lines.append("| " + " | ".join(cells) + " |")

    return "\n".join(lines)


# ── Tables 2 & 3: Speedup over AoT ──────────────────────────────────────
def table_speedup(df: pd.DataFrame, cache_type: str) -> str:
    if cache_type == "warm":
        config_map = WARM_CONFIGS
        label_order = SPEEDUP_WARM_ORDER
        title = "## 2. Speedup over AoT — Warm Cache"
    else:
        config_map = COLD_CONFIGS
        label_order = SPEEDUP_COLD_ORDER
        title = "## 3. Speedup over AoT — Cold Cache"

    baseline_df = df[df["config"] == AOT_CONFIG]
    sub = df[df["config"].isin(config_map)].copy()
    gpu_counts = sorted(sub["gpus"].unique())

    lines = [
        f"{title}\n",
        "Source: `scripts/plot-weak-scale-speedup.py`\n",
        "| GPUs | " + " | ".join(label_order) + " |",
        "|-----:" + "|--------:" * len(label_order) + "|",
    ]

    for gpus in gpu_counts:
        base_vals = baseline_df[baseline_df["gpus"] == gpus]["time_s"].to_numpy()
        cells = [f"{gpus:>5d}"]
        for label in label_order:
            config = [k for k, v in config_map.items() if v == label][0]
            vals = sub[(sub["gpus"] == gpus) & (sub["config"] == config)]["time_s"].to_numpy()
            if len(vals) == 0 or len(base_vals) == 0:
                cells.append("—")
            else:
                m, lo, hi = bootstrap_speedup_ci(base_vals, vals)
                cells.append(fmt_ci(m, lo, hi, precision=3))
        lines.append("| " + " | ".join(cells) + " |")

    if cache_type == "warm":
        lines.append("\nNo Cache has no cold/warm distinction (recompiles every launch); it appears only in the warm table.")
    else:
        lines.append("")

    return "\n".join(lines)


# ── JIT overhead helpers ─────────────────────────────────────────────────
def parse_totals(trace_dir: Path) -> dict[str, float]:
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


def load_jit_runs(traces_dir: str, cache_type: str) -> pd.DataFrame:
    config_map = (
        {"no-cache": "No Cache", **COLD_CONFIGS}
        if cache_type == "cold"
        else WARM_CONFIGS.copy()
    )
    # For cold JIT overhead, add no-cache
    if cache_type == "cold":
        config_map = {
            "no-cache": "No Cache",
            "storage-cold": "Storage",
            "mpi-local-cold": "MPI Local Lookup",
            "mpi-remote-cold": "MPI Remote Lookup",
        }
    else:
        config_map = {
            "storage-warm": "Storage",
            "mpi-local-warm": "MPI Local Lookup",
            "mpi-remote-warm": "MPI Remote Lookup",
        }

    scales = sorted(
        int(d.name.removesuffix("gpu"))
        for d in Path(traces_dir).iterdir()
        if d.is_dir() and d.name.endswith("gpu") and d.name.removesuffix("gpu").isdigit()
    )

    rows = []
    for gpus in scales:
        scale_dir = Path(traces_dir) / f"{gpus}gpu"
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
                    "gpus": gpus,
                    "trial": trial,
                    **totals,
                }
            )
    return pd.DataFrame(rows)


def table_jit_overhead(traces_dir: str, cache_type: str) -> str:
    df = load_jit_runs(traces_dir, cache_type)
    df["Compilation"] = df["jit_optIR"] + df["jit_codegen"]
    df["Cache"] = df["jit_lookup"] + df["jit_store"]
    accounted = df["Compilation"] + df["Cache"]
    df["Other"] = (df["jit_total"] - accounted).clip(lower=0.0)

    if cache_type == "warm":
        df["Compilation"] = 0.0
        strategy_order = JIT_STRATEGY_ORDER_WARM
        title = "## 5. JIT Overhead — Warm Cache (seconds, averaged across trials and ranks)"
        note = "\nNo Cache does not appear in the warm table (it always recompiles; no warm-cache distinction)."
    else:
        strategy_order = JIT_STRATEGY_ORDER_COLD
        title = "## 4. JIT Overhead — Cold Cache (seconds, averaged across trials and ranks)"
        note = ""

    df["Total"] = df["Compilation"] + df["Cache"] + df["Other"]

    agg = df.groupby(["label", "gpus"])[["Compilation", "Cache", "Other", "Total"]].mean().reset_index()

    gpu_counts = sorted(agg["gpus"].unique())

    lines = [
        f"{title}\n",
        "Source: `scripts/plot-weak-scale-jit-overhead.py`\n",
        "| GPUs | Strategy   | Compilation | Cache |  Other |  Total |",
        "|-----:|:-----------|------------:|------:|-------:|-------:|",
    ]

    for gpus in gpu_counts:
        for label in strategy_order:
            row = agg[(agg["gpus"] == gpus) & (agg["label"] == label)]
            if row.empty:
                continue
            r = row.iloc[0]
            lines.append(
                f"| {gpus:>4d} | {label:<17s} | {r['Compilation']:>11.1f} | {r['Cache']:>5.1f} | {r['Other']:>6.1f} | {r['Total']:>6.1f} |"
            )

    if note:
        lines.append(note)

    return "\n".join(lines)


# ── Table 6: Compilations per rank (cold cache) ─────────────────────────
def parse_compile_count(json_path: Path) -> int:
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


def table_compilations(traces_dir: str) -> str:
    base_dir = Path(traces_dir)
    scales = sorted(
        int(d.name.removesuffix("gpu"))
        for d in base_dir.iterdir()
        if d.is_dir() and d.name.endswith("gpu") and d.name.removesuffix("gpu").isdigit()
    )

    rows = []
    for gpus in scales:
        scale_dir = base_dir / f"{gpus}gpu"
        for trace_dir in sorted(scale_dir.glob("*-traces")):
            if not trace_dir.is_dir():
                continue
            match = RUN_RE.match(trace_dir.name)
            if not match:
                continue
            config = match.group("config")
            if config not in COMPILE_CONFIG_LABELS:
                continue
            label = COMPILE_CONFIG_LABELS[config]
            for json_path in sorted(trace_dir.glob("trace-rank-*.json")):
                rank_match = re.match(r"trace-rank-(\d+)\.json$", json_path.name)
                if rank_match is None:
                    continue
                rows.append(
                    {
                        "label": label,
                        "gpus": gpus,
                        "compilations": parse_compile_count(json_path),
                    }
                )

    df = pd.DataFrame(rows)
    gpu_counts = sorted(df["gpus"].unique())
    label_order = ["Storage", "MPI Local Lookup", "MPI Remote Lookup"]

    lines = [
        "## 6. Compilations per Rank — Cold Cache\n",
        "Source: `scripts/plot-weak-scale-compilations-per-rank.py`\n",
        "| GPUs | Strategy         | Median | Mean  | Min | Max | Q1  | Q3  |",
        "|-----:|:-----------------|-------:|------:|----:|----:|----:|----:|",
    ]

    for gpus in gpu_counts:
        for label in label_order:
            sub = df[(df["gpus"] == gpus) & (df["label"] == label)]["compilations"]
            if sub.empty:
                continue
            lines.append(
                f"| {gpus:>4d} | {label:<16s} | {int(sub.median()):>6d} | {sub.mean():>5.1f} | {int(sub.min()):>3d} | {int(sub.max()):>3d} | {int(sub.quantile(0.25)):>3d} | {int(sub.quantile(0.75)):>3d} |"
            )

    lines.append("\nStatistics are computed across all ranks and trials at each GPU count.")
    return "\n".join(lines)


# ── Main ─────────────────────────────────────────────────────────────────
def main() -> None:
    parser = argparse.ArgumentParser(description="Generate raw_data.md for Laghos weak-scaling")
    parser.add_argument(
        "--input",
        default=str(
            Path(__file__).resolve().parent.parent
            / "weak-scaling-highorder-results"
            / "weak-scaling-highorder-summary.csv"
        ),
        help="Path to weak-scaling summary CSV",
    )
    parser.add_argument(
        "--traces",
        default=str(
            Path(__file__).resolve().parent.parent / "weak-scaling-highorder-results"
        ),
        help="Path to the results directory containing NNgpu/ subdirectories with traces",
    )
    parser.add_argument(
        "--output",
        default=str(
            Path(__file__).resolve().parent.parent
            / "weak-scaling-highorder-results"
            / "raw_data.md"
        ),
        help="Output markdown file path",
    )
    args = parser.parse_args()

    # Load summary CSV
    csv_df = pd.read_csv(args.input)
    time_col = "solver_time_s" if "solver_time_s" in csv_df.columns else "wall_time_s"
    csv_df["time_s"] = pd.to_numeric(csv_df[time_col], errors="coerce")
    csv_df["gpus"] = pd.to_numeric(csv_df["gpus"], errors="coerce").astype(int)
    csv_df = csv_df.dropna(subset=["time_s"])

    sections = [
        "# Raw Data Tables for Laghos Weak-Scaling Experiments",
        "",
        f"All results from `weak-scaling-highorder-results/`.",
        "Bootstrap confidence intervals: 10,000 samples, 95% CI, seed=42.",
        "",
        "**Note on trial counts:** Most configs have 5 trials at 4 and 32 GPUs.",
        "At 256 GPUs, some configs have fewer trials due to failed/missing runs:",
        "mpi-local-cold (4 trials, missing r2), mpi-remote-cold (3 trials, missing r4\u2013r5),",
        "mpi-remote-warm (3 trials, missing r4\u2013r5), no-cache (4 trials, missing r4).",
        "CIs for these groups are correspondingly wider.",
        "",
        "---",
        "",
        table_runtime(csv_df),
        "",
        "---",
        "",
        table_speedup(csv_df, "warm"),
        "",
        table_speedup(csv_df, "cold"),
        "",
        "---",
        "",
        table_jit_overhead(args.traces, "cold"),
        "",
        table_jit_overhead(args.traces, "warm"),
        "",
        "---",
        "",
        table_compilations(args.traces),
        "",
    ]

    output = "\n".join(sections)
    Path(args.output).write_text(output)
    print(f"Wrote {args.output}")
    print(output)


if __name__ == "__main__":
    main()
