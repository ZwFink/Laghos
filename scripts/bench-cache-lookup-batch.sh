#!/bin/bash
# flux: -N 64 -n 256 -t 3m -q pbatch
# Benchmark: existing vs nonexistent vs mixed (interleaved read+write)

DIR=/p/vast1/fink12/bench-cache-lookup
SCRIPT=/usr/WS2/fink12/proteus/mfem_proteus/Laghos/scripts/bench-cache-lookup.sh
OUTDIR=/usr/WS2/fink12/proteus/mfem_proteus/Laghos/bench-cache-results

mkdir -p "$OUTDIR"

# --- Test 1: stat existing files (pre-create, then read-only) ---
echo "=== Setup for existing test ==="
bash "$SCRIPT" setup "$DIR" 47

echo "=== Test 1: stat EXISTING files (256 ranks x 47 files, read-only) ==="
flux run -N 64 -n 256 bash "$SCRIPT" existing "$DIR" 47 | sort -t= -k4 -n > "$OUTDIR/existing.txt"

# Clean up for next test
rm -rf "$DIR"
mkdir -p "$DIR"

# --- Test 2: stat nonexistent files (empty dir, read-only) ---
echo ""
echo "=== Test 2: stat NONEXISTENT files (256 ranks x 47 files, read-only) ==="
flux run -N 64 -n 256 bash "$SCRIPT" nonexistent "$DIR" 47 | sort -t= -k4 -n > "$OUTDIR/nonexistent.txt"

# Clean up for next test
rm -rf "$DIR"
mkdir -p "$DIR"

# --- Test 3: mixed read+write (mimics cold StorageCache) ---
echo ""
echo "=== Test 3: MIXED interleaved lookup+store (256 ranks x 47 kernels) ==="
flux run -N 64 -n 256 bash "$SCRIPT" mixed "$DIR" 47 | sort -t= -k8 -n > "$OUTDIR/mixed.txt"

# --- Summary ---
echo ""
echo "=== Summary ==="
for f in existing nonexistent; do
    path="$OUTDIR/$f.txt"
    min=$(head -1 "$path" | grep -oP 'elapsed_ms=\K[0-9]+')
    max=$(tail -1 "$path" | grep -oP 'elapsed_ms=\K[0-9]+')
    median=$(awk -F'elapsed_ms=' '{print $2}' "$path" | sort -n | awk 'NR==128{print}')
    echo "$f: min=${min}ms  median=${median}ms  max=${max}ms"
done

echo ""
echo "--- Mixed (lookup vs store breakdown) ---"
f="$OUTDIR/mixed.txt"
# Extract lookup_ms and store_ms columns
awk -F' ' '{
    for(i=1;i<=NF;i++) {
        if($i ~ /^lookup_ms=/) split($i,a,"=");
        if($i ~ /^store_ms=/) split($i,b,"=");
        if($i ~ /^total_ms=/) split($i,c,"=");
    }
    lookup[NR]=a[2]; store[NR]=b[2]; total[NR]=c[2];
}
END {
    n=NR;
    # Sort and find min/median/max for each
    asort(lookup); asort(store); asort(total);
    mid=int(n/2);
    printf "lookup:  min=%sms  median=%sms  max=%sms\n", lookup[1], lookup[mid], lookup[n];
    printf "store:   min=%sms  median=%sms  max=%sms\n", store[1], store[mid], store[n];
    printf "total:   min=%sms  median=%sms  max=%sms\n", total[1], total[mid], total[n];
}' "$f"

# Cleanup
rm -rf "$DIR"
echo ""
echo "Done."
