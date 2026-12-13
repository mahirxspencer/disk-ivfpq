#!/usr/bin/env bash
# Real-corpus acceptance (`make checkreal`):
#
#   1. read the prepared corpus's manifest and headers and require them to
#      agree (shapes, k, and the normalized flag),
#   2. run the exact baseline over the real corpus and require Recall@k =
#      1.000000 and max_abs_dist_err = 0: the ground truth was computed with
#      the same sequential-FP32 cumsum the C++ scan uses, on 677k real rows,
#   3. pack the current train bundle and require the resident, pread and mmap
#      backends to agree on the six identity keys at nprobe 8 and 16 with 4
#      workers,
#   4. require a budget smaller than the packed index to evict (misses and
#      evictions positive) and to keep peak RSS inside the budget,
#   5. require the three-way runner to report compare.identity=1 and
#      compare.ok=1.
#
# The tier is skipped when its data is missing; REAL=1 requires it and REAL=0
# skips it. Prepare it with scripts/fetch_vibe.sh and scripts/import_vibe.py,
# then train it with index_train (see the README's "Real corpus" section).
#
# Environment:
#   DATA_DIR        the prepared corpus      (default data/real)
#   NPROBE           first nprobe            (default 8; NPROBE2 defaults to 16)
#   K               ground-truth depth       (default 10)
#   THREADS         query workers            (default 4)
#   EXACT_BUDGET_MB the exact row's budget   (default 2048; the corpus is 1.04 GB)
#   WIDE_BUDGET_MB  the resident reference   (default 256; holds the index)
#   REAL            auto (default) | 1 | 0
#   MAKE, PYTHON, JOBS, TMP_DIR, SUMMARY     as in the other checks
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."

DATA_DIR="${DATA_DIR:-data/real}"
NPROBE="${NPROBE:-8}"
NPROBE2="${NPROBE2:-$((NPROBE * 2))}"
K="${K:-10}"
THREADS="${THREADS:-4}"
EXACT_BUDGET_MB="${EXACT_BUDGET_MB:-2048}"
WIDE_BUDGET_MB="${WIDE_BUDGET_MB:-256}"
REAL="${REAL:-auto}"
MAKE_BIN="${MAKE:-make}"
PYTHON_BIN="${PYTHON:-python3}"
JOBS="${JOBS:-$(nproc 2>/dev/null || echo 4)}"
TMP_DIR="${TMP_DIR:-build/tmp/real_check.$$}"
SUMMARY="${SUMMARY:-build/real_summary.txt}"
mkdir -p "$TMP_DIR"
trap 'rm -rf "$TMP_DIR"' EXIT

fail() {
  echo "FAIL: $*"
  exit 1
}

case "$REAL" in
  auto|1|0) ;;
  *) fail "REAL must be auto, 1 or 0 (got '$REAL')" ;;
esac
if [ "$REAL" = 0 ]; then
  echo "== the real-corpus tier is skipped (REAL=0) =="
  exit 0
fi

missing=()
for name in vectors.vset queries.vset groundtruth.igt train.ivfpq manifest.json; do
  [ -f "$DATA_DIR/$name" ] || missing+=("$DATA_DIR/$name")
done
if [ "${#missing[@]}" -gt 0 ]; then
  if [ "$REAL" = 1 ]; then
    fail "the real-corpus tier is required but missing ${missing[*]}"
  fi
  echo "== the real-corpus tier is skipped: missing ${missing[*]} =="
  echo "   prepare it with scripts/fetch_vibe.sh and scripts/import_vibe.py"
  exit 0
fi

echo "== manifest and headers agree =="
"$PYTHON_BIN" - "$DATA_DIR" <<'PY'
import json
import os
import struct
import sys

data_dir = sys.argv[1]
manifest = json.load(open(os.path.join(data_dir, "manifest.json"), encoding="utf-8"))

def header(name, magic):
    path = os.path.join(data_dir, name)
    size = os.path.getsize(path)
    with open(path, "rb") as handle:
        raw = handle.read(64)
    (found, version, header_bytes, ntotal, dim, third, payload_bytes, payload_offset,
     metric, flags, reserved) = struct.unpack("<8sIIQIIQQIIQ", raw)
    assert found == magic, (name, found)
    assert version == 1 and header_bytes == 64 and payload_offset == 64, (name, version)
    assert metric == 0, (name, metric)
    assert size == payload_offset + payload_bytes, (name, size, payload_bytes)
    return ntotal, dim, third, flags

ntotal, dim, _dtype, flags = header("vectors.vset", b"IVFPQVEC")
nq, gt_dim, k, _flags = header("groundtruth.igt", b"IVFPQGT1")
assert dim == gt_dim, (dim, gt_dim)
assert ntotal == manifest["vectors"], (ntotal, manifest["vectors"])
assert dim == manifest["dim"], (dim, manifest["dim"])
assert nq == manifest["queries"], (nq, manifest["queries"])
assert k == manifest["k"], (k, manifest["k"])
assert bool(flags & 1) == bool(manifest["normalized"]), (flags, manifest["normalized"])
print(f"corpus: {manifest['dataset']} {ntotal} x {dim}, {nq} queries, k {k}, "
      f"normalized {bool(flags & 1)}, metric {manifest['metric']}")
PY

echo "== build =="
"$MAKE_BIN" -j"$JOBS" all > /dev/null

echo "== the exact baseline is bit-identical on the real corpus =="
./build/baseline_scan --vectors "$DATA_DIR/vectors.vset" \
  --queries "$DATA_DIR/queries.vset" --gt "$DATA_DIR/groundtruth.igt" \
  --train "$DATA_DIR/train.ivfpq" --k "$K" --ram-budget-mb "$EXACT_BUDGET_MB" \
  > "$TMP_DIR/exact.txt"
grep -q "^scan.mean_recall=1.000000$" "$TMP_DIR/exact.txt" ||
  fail "the exact baseline is not perfect on the real corpus"
grep -q "^scan.max_abs_dist_err=0$" "$TMP_DIR/exact.txt" ||
  fail "the exact baseline's distance error is not zero on the real corpus"
grep -E "^(scan.(mean_recall|max_abs_dist_err|qps|p50_ms|p99_ms)|peak_rss_mb)=" \
  "$TMP_DIR/exact.txt"

echo "== the packed index, three backends, two nprobe settings, $THREADS workers =="
./build/index_pack --train "$DATA_DIR/train.ivfpq" --out "$TMP_DIR/index.ivfpq" \
  > "$TMP_DIR/pack.txt"
grep -E "^(pack\.index\.file_bytes|pack\.ntotal|pack\.nlist|pack\.ratio)=" "$TMP_DIR/pack.txt" || true

IDENTITY_KEYS=()
while IFS= read -r key; do
  IDENTITY_KEYS+=("$key")
done < <(./build/ivfpq_compare --identity-keys)
[ "${#IDENTITY_KEYS[@]}" -eq 6 ] ||
  fail "the runner printed ${#IDENTITY_KEYS[@]} identity keys, expected 6"

same_as_reference() {
  local reference="$1" backend="$2" candidate="$3"
  for key in "${IDENTITY_KEYS[@]}"; do
    local want have
    want=$(grep -m1 "^${key}=" "$reference" | cut -d= -f2-)
    have=$(grep -m1 "^${key}=" "$candidate" | cut -d= -f2-)
    [ -n "$want" ] || fail "$reference is missing $key"
    [ -n "$have" ] || fail "$candidate is missing $key"
    [ "$want" = "$have" ] ||
      fail "$backend differs from resident on $key: '$want' vs '$have'"
  done
}

search() {
  local backend="$1" nprobe="$2" budget="$3" out="$4"
  ./build/ivfpq_search --index "$TMP_DIR/index.ivfpq" \
    --queries "$DATA_DIR/queries.vset" --gt "$DATA_DIR/groundtruth.igt" \
    --nprobe "$nprobe" --k "$K" --ram-budget-mb "$budget" \
    --backend "$backend" --threads "$THREADS" > "$out"
}

for nprobe in "$NPROBE" "$NPROBE2"; do
  search resident "$nprobe" "$WIDE_BUDGET_MB" "$TMP_DIR/resident-$nprobe.txt"
done
# The disk path prints the measured resident page; a resident run does not. A
# wide-budget pread run both reports it and must hold the whole index without
# evicting, which is this tier's "the cache is big enough" case.
search pread "$NPROBE" "$WIDE_BUDGET_MB" "$TMP_DIR/pread-wide.txt"
grep -q "^budget.fits=1$" "$TMP_DIR/pread-wide.txt" ||
  fail "pread refused the ${WIDE_BUDGET_MB} MiB wide budget"
grep -q "^cache.evictions=0$" "$TMP_DIR/pread-wide.txt" ||
  fail "pread evicted at ${WIDE_BUDGET_MB} MiB: the cache should hold the whole index"
resident=$(grep '^budget.resident_mb=' "$TMP_DIR/pread-wide.txt" | cut -d= -f2)
# 4 MiB on top of the measured page leaves almost nothing after the 3 MiB
# margin and four workers' LUTs; 8 MiB leaves a cache an order below the
# 28 MB index, which is what the eviction tier is for.
TIGHT=$(awk -v r="$resident" 'BEGIN { v = r + 8.0; print (v == int(v)) ? int(v) : int(v) + 1 }')
echo "resident page ${resident} MB -> the tight budget is ${TIGHT} MiB"

for backend in pread mmap; do
  for nprobe in "$NPROBE" "$NPROBE2"; do
    out="$TMP_DIR/$backend-$nprobe.txt"
    search "$backend" "$nprobe" "$TIGHT" "$out"
    same_as_reference "$TMP_DIR/resident-$nprobe.txt" "$backend" "$out"
  done
  out="$TMP_DIR/$backend-$NPROBE.txt"
  grep -q "^budget.fits=1$" "$out" || fail "$backend did not fit the ${TIGHT} MiB budget"
  misses=$(grep '^cache.misses=' "$out" | cut -d= -f2)
  evictions=$(grep '^cache.evictions=' "$out" | cut -d= -f2)
  peak=$(grep '^peak_rss_mb=' "$out" | cut -d= -f2)
  [ "${misses%.*}" -gt 0 ] || fail "$backend had no cache misses"
  [ "${evictions%.*}" -gt 0 ] ||
    fail "$backend did not evict at ${TIGHT} MiB: the cache holds the whole index"
  awk -v peak="$peak" -v budget="$TIGHT" \
    'BEGIN { exit (peak <= budget) ? 0 : 1 }' ||
    fail "$backend peak ${peak} MB exceeds the ${TIGHT} MiB budget"
  echo "$backend at ${TIGHT} MiB: misses=$misses evictions=$evictions peak=${peak} MB"
done
echo "backends: pread and mmap equal resident at nprobe $NPROBE and $NPROBE2"

echo "== the three-way runner =="
./build/ivfpq_compare --index "$TMP_DIR/index.ivfpq" \
  --vectors "$DATA_DIR/vectors.vset" --queries "$DATA_DIR/queries.vset" \
  --gt "$DATA_DIR/groundtruth.igt" --nprobe "$NPROBE" --k "$K" \
  --threads "$THREADS" --ram-budget-mb "$TIGHT" \
  --exact-budget-mb "$EXACT_BUDGET_MB" > "$TMP_DIR/compare.txt"
grep -q "^compare.identity=1$" "$TMP_DIR/compare.txt" ||
  fail "the runner reports different disk rows"
grep -q "^compare.ok=1$" "$TMP_DIR/compare.txt" ||
  fail "the runner reports compare.ok=0"
cat "$TMP_DIR/compare.txt"

{
  echo "== real corpus, $(date -u +%Y-%m-%dT%H:%M:%SZ) =="
  grep -E "^(scan.(mean_recall|max_abs_dist_err|qps|p50_ms|p99_ms)|peak_rss_mb)=" \
    "$TMP_DIR/exact.txt"
  for backend in pread mmap; do
    echo "--- $backend at ${TIGHT} MiB"
    grep -E "^(search.(mean_recall|qps|p50_ms|p99_ms)|peak_rss_mb|cache.(hits|misses|evictions|bytes_read))=" \
      "$TMP_DIR/$backend-$NPROBE.txt"
  done
  echo "--- runner"
  grep -E "^(compare\.|mode=|exact|mmap|pread)" "$TMP_DIR/compare.txt"
} > "$SUMMARY"
echo "measured numbers: $SUMMARY"

echo "== real-corpus acceptance passed =="
