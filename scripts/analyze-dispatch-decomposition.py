#!/usr/bin/env python3
"""
Analyze the dispatch decomposition experiment.

Reads data from three arms:
  Arm A: Existing traces (tracing ON, stock build) from weak-scaling-results
  Arm B: DispatchTimer output (tracing OFF, instrumented build)
  Arm C: Traces with launchKernelFunction TIMESCOPE (tracing ON, instrumented build)

Produces a per-call overhead decomposition table.

Usage:
  python3 scripts/analyze-dispatch-decomposition.py \
      --arm-a weak-scaling-results/8gpu \
      --arm-bc dispatch-decomposition-results/8gpu
"""

from __future__ import annotations

import argparse
import json
import re
from collections import defaultdict
from pathlib import Path

import numpy as np

# Events to extract from trace JSON (name → key).
# "Total X" events are LLVM aggregations with a "count" field.
TRACE_EVENTS = {
    "jit_total": "Total __jit_launch_kernel",
    "compileAndRun": "Total JitEngineDevice::compileAndRun",
    "getRCV": "Total JitEngine::getRuntimeConstantValues",
    "getLJV": "Total JitEngineDevice::getLambdaJitValues",
    "hash": "Total proteus::hash",
    "memcache_lookup": "Total MemoryCache::lookup",
    "launchKernelFn": "Total launchKernelFunction",
}

DISPATCH_TIMER_RE = re.compile(
    r"\[proteus\]\[DispatchTimer\] compileAndRun: (\d+) us over (\d+) calls"
)


def parse_trace_dir(trace_dir: Path) -> dict[str, dict]:
    """Parse per-rank trace JSON files.  Returns {key: {"dur_us": [...], "count": [...]}}."""
    result: dict[str, dict[str, list]] = {
        k: {"dur_us": [], "count": []} for k in TRACE_EVENTS
    }
    json_files = sorted(trace_dir.glob("trace-rank-*.json"))
    if not json_files:
        return result

    for json_path in json_files:
        with open(json_path) as f:
            data = json.load(f)
        found_keys: set[str] = set()
        for event in data.get("traceEvents", []):
            name = event.get("name", "")
            for key, event_name in TRACE_EVENTS.items():
                if name == event_name:
                    result[key]["dur_us"].append(float(event.get("dur", 0)))
                    count = event.get("args", {}).get("count", 0)
                    if isinstance(count, str):
                        count = int(count)
                    result[key]["count"].append(int(count))
                    found_keys.add(key)

    return result


def parse_dispatch_timer(out_file: Path) -> tuple[float, int]:
    """Extract DispatchTimer totals from stdout."""
    accum_us_list: list[float] = []
    count_list: list[int] = []
    with open(out_file) as f:
        for line in f:
            m = DISPATCH_TIMER_RE.search(line)
            if m:
                accum_us_list.append(float(m.group(1)))
                count_list.append(int(m.group(2)))
    if not accum_us_list:
        return 0.0, 0
    # Return mean across ranks
    return float(np.mean(accum_us_list)), int(np.mean(count_list))


def summarize_arm_traces(
    results_dir: Path, pattern: str
) -> dict[str, dict[str, float]]:
    """Aggregate trace data across trials matching pattern.

    Returns {key: {"dur_us_mean": float, "count_mean": float, "per_call_us": float}}.
    """
    all_trials: dict[str, dict[str, list]] = {
        k: {"dur_us": [], "count": []} for k in TRACE_EVENTS
    }

    trace_dirs = sorted(results_dir.glob(pattern))
    if not trace_dirs:
        print(f"  WARNING: no trace dirs matching {pattern} in {results_dir}")
        return {}

    for td in trace_dirs:
        trial_data = parse_trace_dir(td)
        for key in TRACE_EVENTS:
            if trial_data[key]["dur_us"]:
                # Mean across ranks for this trial
                all_trials[key]["dur_us"].append(np.mean(trial_data[key]["dur_us"]))
                all_trials[key]["count"].append(np.mean(trial_data[key]["count"]))

    summary = {}
    for key in TRACE_EVENTS:
        dur_vals = all_trials[key]["dur_us"]
        count_vals = all_trials[key]["count"]
        if dur_vals:
            mean_dur = float(np.mean(dur_vals))
            mean_count = float(np.mean(count_vals))
            per_call = mean_dur / mean_count if mean_count > 0 else 0.0
            summary[key] = {
                "dur_us_mean": mean_dur,
                "count_mean": mean_count,
                "per_call_us": per_call,
            }
        else:
            summary[key] = {"dur_us_mean": 0.0, "count_mean": 0.0, "per_call_us": 0.0}

    return summary


def summarize_dispatch_timer(results_dir: Path, pattern: str) -> dict[str, float]:
    """Aggregate DispatchTimer output across trials."""
    accum_list: list[float] = []
    count_list: list[int] = []
    for out_file in sorted(results_dir.glob(pattern)):
        accum, count = parse_dispatch_timer(out_file)
        if count > 0:
            accum_list.append(accum)
            count_list.append(count)

    if not accum_list:
        return {"accum_us": 0.0, "count": 0, "per_call_us": 0.0}

    mean_accum = float(np.mean(accum_list))
    mean_count = float(np.mean(count_list))
    return {
        "accum_us": mean_accum,
        "count": mean_count,
        "per_call_us": mean_accum / mean_count if mean_count > 0 else 0.0,
    }


def main():
    parser = argparse.ArgumentParser(
        description="Analyze dispatch decomposition experiment"
    )
    parser.add_argument(
        "--arm-a",
        default="weak-scaling-results/8gpu",
        help="Directory with Arm A traces (existing storage-warm data)",
    )
    parser.add_argument(
        "--arm-bc",
        default="dispatch-decomposition-results/8gpu",
        help="Directory with Arm B and Arm C results",
    )
    args = parser.parse_args()

    arm_a_dir = Path(args.arm_a)
    arm_bc_dir = Path(args.arm_bc)

    # --- Arm A: existing traces (6 TIMESCOPEs, no launchKernelFunction) ---
    print("=" * 70)
    print("Arm A: Tracing ON, stock build (existing data)")
    print("=" * 70)
    arm_a = summarize_arm_traces(arm_a_dir, "storage-warm-r*-traces")
    if arm_a:
        for key, vals in arm_a.items():
            if vals["count_mean"] > 0:
                print(
                    f"  {TRACE_EVENTS.get(key, key):45s}  "
                    f"{vals['dur_us_mean']:12.0f} us  "
                    f"{vals['count_mean']:10.0f} calls  "
                    f"{vals['per_call_us']:8.3f} us/call"
                )

    # --- Arm B: DispatchTimer (tracing OFF) ---
    print()
    print("=" * 70)
    print("Arm B: Tracing OFF, DispatchTimer (instrumented build)")
    print("=" * 70)
    arm_b = summarize_dispatch_timer(arm_bc_dir, "armB-warm-r*.out")
    if arm_b["count"] > 0:
        print(
            f"  compileAndRun (Timer):  {arm_b['accum_us']:12.0f} us  "
            f"{arm_b['count']:10.0f} calls  "
            f"{arm_b['per_call_us']:8.3f} us/call"
        )
    else:
        print("  No DispatchTimer data found.")

    # --- Arm C: traces with launchKernelFunction TIMESCOPE ---
    print()
    print("=" * 70)
    print("Arm C: Tracing ON, instrumented build (7 TIMESCOPEs)")
    print("=" * 70)
    arm_c = summarize_arm_traces(arm_bc_dir, "armC-warm-r*-traces")
    if arm_c:
        for key, vals in arm_c.items():
            if vals["count_mean"] > 0:
                print(
                    f"  {TRACE_EVENTS.get(key, key):45s}  "
                    f"{vals['dur_us_mean']:12.0f} us  "
                    f"{vals['count_mean']:10.0f} calls  "
                    f"{vals['per_call_us']:8.3f} us/call"
                )

    # Also get Arm C DispatchTimer
    arm_c_timer = summarize_dispatch_timer(arm_bc_dir, "armC-warm-r*.out")
    if arm_c_timer["count"] > 0:
        print(
            f"  {'compileAndRun (Timer)':45s}  {arm_c_timer['accum_us']:12.0f} us  "
            f"{arm_c_timer['count']:10.0f} calls  "
            f"{arm_c_timer['per_call_us']:8.3f} us/call"
        )

    # --- Decomposition ---
    print()
    print("=" * 70)
    print("DECOMPOSITION")
    print("=" * 70)

    if not arm_a or not arm_c or arm_b["count"] == 0:
        print("  Insufficient data for decomposition.")
        return

    # Per-call values from Arm A (6 scopes)
    a_compileAndRun = arm_a.get("compileAndRun", {}).get("per_call_us", 0)
    a_getRCV = arm_a.get("getRCV", {}).get("per_call_us", 0)
    a_getLJV = arm_a.get("getLJV", {}).get("per_call_us", 0)
    a_hash = arm_a.get("hash", {}).get("per_call_us", 0)
    a_memcache = arm_a.get("memcache_lookup", {}).get("per_call_us", 0)
    a_jit_total = arm_a.get("jit_total", {}).get("per_call_us", 0)
    a_entry = a_jit_total - a_compileAndRun

    # Per-call from Arm B (tracing OFF)
    b_per_call = arm_b["per_call_us"]

    # Per-call from Arm C (7 scopes)
    c_compileAndRun = arm_c.get("compileAndRun", {}).get("per_call_us", 0)
    c_launchKernel = arm_c.get("launchKernelFn", {}).get("per_call_us", 0)
    c_getRCV = arm_c.get("getRCV", {}).get("per_call_us", 0)
    c_getLJV = arm_c.get("getLJV", {}).get("per_call_us", 0)
    c_hash = arm_c.get("hash", {}).get("per_call_us", 0)
    c_memcache = arm_c.get("memcache_lookup", {}).get("per_call_us", 0)

    # TIMESCOPE overhead: Arm C has 7 active scopes inside compileAndRun
    # (compileAndRun itself is the outermost, plus 5 inner + launchKernelFn)
    # Arm B Timer measures same span with tracing OFF (scopes are ~noop)
    # But note: Arm C DispatchTimer includes TIMESCOPE overhead too
    timescope_overhead_total = arm_c_timer["per_call_us"] - b_per_call if arm_c_timer["count"] > 0 else 0
    # Arm A had 6 inner scopes (5 original + compileAndRun), Arm C has 7
    # The DispatchTimer sits inside compileAndRun, so it sees the overhead of
    # the 5 (Arm A) or 6 (Arm C) inner scopes, NOT compileAndRun's own scope.
    n_inner_scopes_c = 6  # getRCV, getLJV, hash, memcache_lookup, launchKernelFn, compileAndRun_TIMESCOPE
    # Actually compileAndRun TIMESCOPE is declared before the DispatchTimerGuard,
    # so the timer does NOT include compileAndRun's scope overhead.
    # Inner scopes measured by timer: getRCV, getLJV, hash, memcache_lookup, launchKernelFn = 5
    n_inner_scopes_c = 5
    timescope_per_scope = timescope_overhead_total / n_inner_scopes_c if n_inner_scopes_c > 0 and timescope_overhead_total > 0 else 0

    # hipModuleLaunchKernel corrected for its own TIMESCOPE
    hip_launch_raw = c_launchKernel
    hip_launch_corrected = hip_launch_raw - timescope_per_scope

    # Instrumented dispatch subscopes (corrected for TIMESCOPE overhead per scope)
    instrumented_subscopes = (a_getRCV + a_getLJV + a_hash + a_memcache)
    # Each of these 4 has its own TIMESCOPE overhead in Arm A
    instrumented_corrected = instrumented_subscopes - 4 * timescope_per_scope

    # Remaining dispatch logic (from Arm B, which has no TIMESCOPE overhead)
    remaining = b_per_call - hip_launch_corrected - max(0, instrumented_corrected)

    total_production = hip_launch_corrected + max(0, instrumented_corrected) + max(0, remaining)

    print(f"\n  Per-call overhead decomposition (us/call):")
    print(f"  {'Component':<40s} {'us/call':>10s} {'%':>8s}  {'Source'}")
    print(f"  {'-'*40} {'-'*10} {'-'*8}  {'-'*20}")

    def row(label, val, source):
        pct = 100 * val / total_production if total_production > 0 else 0
        print(f"  {label:<40s} {val:10.3f} {pct:7.1f}%  {source}")

    row("hipModuleLaunchKernel", hip_launch_corrected, "Arm C (corrected)")
    row("TIMESCOPE overhead (per-scope)", timescope_per_scope, "Arm C timer - Arm B")
    row(f"  x 6 scopes (Arm A profiling mode)", 6 * timescope_per_scope, "derived")
    row("getRuntimeConstantValues", max(0, a_getRCV - timescope_per_scope), "Arm A (corrected)")
    row("getLambdaJitValues", max(0, a_getLJV - timescope_per_scope), "Arm A (corrected)")
    row("hash()", max(0, a_hash - timescope_per_scope), "Arm A (corrected)")
    row("MemoryCache::lookup", max(0, a_memcache - timescope_per_scope), "Arm A (corrected)")
    row("Entry overhead", a_entry, "Arm A trace")
    row("Remaining dispatch logic", max(0, remaining), "Arm B residual")
    print(f"  {'-'*40} {'-'*10}")
    print(f"  {'TOTAL (production, no tracing)':<40s} {total_production:10.3f}")
    print(f"  {'TOTAL (with tracing, 6 scopes)':<40s} {a_compileAndRun:10.3f}")

    print(f"\n  Key takeaway for paper:")
    if total_production > 0:
        hip_pct = 100 * hip_launch_corrected / total_production
        dispatch_pct = 100 * max(0, instrumented_corrected + max(0, remaining)) / total_production
        print(f"  - hipModuleLaunchKernel: {hip_launch_corrected:.2f} us/call ({hip_pct:.0f}%)")
        print(f"  - Proteus dispatch logic: {max(0, instrumented_corrected + max(0, remaining)):.2f} us/call ({dispatch_pct:.0f}%)")
        print(f"  - TIMESCOPE profiling adds {6 * timescope_per_scope:.2f} us/call (zero in production)")


if __name__ == "__main__":
    main()
