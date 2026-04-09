#!/bin/bash
# Minimal benchmark to measure per-rank cost of stat'ing files on a shared
# filesystem, mimicking Proteus StorageCache::lookup behavior.
#
# Usage:
#   # Setup: create test files (run once, single rank)
#   bash scripts/bench-cache-lookup.sh setup <dir> <nfiles>
#
#   # Benchmark existing files (all ranks stat files that exist)
#   srun -n <nranks> bash scripts/bench-cache-lookup.sh existing <dir> <nfiles>
#
#   # Benchmark nonexistent files (all ranks stat files that DON'T exist)
#   srun -n <nranks> bash scripts/bench-cache-lookup.sh nonexistent <dir> <nfiles>
#
#   # Cleanup
#   rm -rf <dir>
#
# Example on 256 GPUs:
#   DIR=/p/vast1/fink12/bench-cache-lookup
#   bash scripts/bench-cache-lookup.sh setup "$DIR" 47
#   srun -n 256 bash scripts/bench-cache-lookup.sh existing "$DIR" 47
#   srun -n 256 bash scripts/bench-cache-lookup.sh nonexistent "$DIR" 47

MODE="${1:?Usage: $0 <setup|existing|nonexistent> <dir> <nfiles>}"
DIR="${2:?need directory}"
NFILES="${3:-47}"

RANK="${SLURM_PROCID:-${PMI_RANK:-0}}"

case "$MODE" in
  setup)
    mkdir -p "$DIR"
    # Create NFILES files per "rank" for ranks 0..max
    # We just create a flat set of files matching the naming pattern
    for i in $(seq 0 255); do
      for j in $(seq 1 "$NFILES"); do
        touch "$DIR/${i}-cache-jit-${j}.o"
      done
    done
    echo "Created files for 256 ranks x $NFILES files in $DIR"
    ls "$DIR" | wc -l
    ;;

  existing)
    # Each rank stats files that DO exist
    start=$(date +%s%N)
    for j in $(seq 1 "$NFILES"); do
      stat "$DIR/${RANK}-cache-jit-${j}.o" > /dev/null 2>&1
    done
    end=$(date +%s%N)
    elapsed_ms=$(( (end - start) / 1000000 ))
    echo "rank=$RANK mode=existing files=$NFILES elapsed_ms=$elapsed_ms"
    ;;

  nonexistent)
    # Each rank stats files that do NOT exist
    start=$(date +%s%N)
    for j in $(seq 1 "$NFILES"); do
      stat "$DIR/${RANK}-NOEXIST-${j}.o" > /dev/null 2>&1
    done
    end=$(date +%s%N)
    elapsed_ms=$(( (end - start) / 1000000 ))
    echo "rank=$RANK mode=nonexistent files=$NFILES elapsed_ms=$elapsed_ms"
    ;;

  mixed)
    # Mimics cold StorageCache: for each "kernel", stat a nonexistent file
    # (lookup miss), then write a small file (store). All 256 ranks do this
    # concurrently in the same directory, so reads and writes interleave.
    # This is the real access pattern that differs from the pure-read tests.
    lookup_ns=0
    store_ns=0
    for j in $(seq 1 "$NFILES"); do
      # Lookup phase: stat two nonexistent files (mirrors .o then .so check)
      t0=$(date +%s%N)
      stat "$DIR/${RANK}-cache-jit-${j}.o" > /dev/null 2>&1
      stat "$DIR/${RANK}-cache-jit-${j}.so" > /dev/null 2>&1
      t1=$(date +%s%N)
      lookup_ns=$(( lookup_ns + t1 - t0 ))

      # Store phase: write a small file (mirrors saveToFile of compiled object)
      t2=$(date +%s%N)
      dd if=/dev/zero of="$DIR/${RANK}-cache-jit-${j}.o" bs=4K count=1 2>/dev/null
      t3=$(date +%s%N)
      store_ns=$(( store_ns + t3 - t2 ))
    done
    lookup_ms=$(( lookup_ns / 1000000 ))
    store_ms=$(( store_ns / 1000000 ))
    total_ms=$(( lookup_ms + store_ms ))
    echo "rank=$RANK mode=mixed files=$NFILES lookup_ms=$lookup_ms store_ms=$store_ms total_ms=$total_ms"
    ;;

  cleanup)
    rm -rf "$DIR"
    echo "Cleaned up $DIR"
    ;;

  *)
    echo "Unknown mode: $MODE (use setup, existing, nonexistent, mixed, cleanup)"
    exit 1
    ;;
esac
