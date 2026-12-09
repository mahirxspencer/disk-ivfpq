#!/usr/bin/env bash
# Phase 3 acceptance (out-of-core):
#   1. build, generate the 100k oracle if it is not present, and pack
#      `index.ivfpq` from the *current* train bundle inside this script so a
#      stale index cannot pass,
#   2. require the three backends (resident, pread, mmap) to agree bit for bit
#      at nprobe 8 and 16: mean/min recall, perfect queries, both per-query
#      checksums and the scanned count,
#   3. run pread and mmap with a cache smaller than the index: hits, misses
#      and evictions must all be positive, the identity keys must still equal
#      the resident path, and VmHWM (peak_rss_mb) must stay inside
#      --ram-budget-mb,
#   4. repeat the identity on the sparse shape (1000 vectors into 256 lists,
#      so a posting list holds fewer than k candidates),
#   5. poison the index: structure poisons are rejected at open by both disk
#      backends, value poisons are caught on the first fill (`--nprobe nlist`
#      forces every block through the cache),
#   6. a budget that cannot hold the fixed payload and one block pair is
#      refused before the search, with budget.fits=0; a budget above 2^44-1 MiB
#      (whose byte form wraps) is a usage error at the flag, the largest
#      representable budget parses, and the resident backend still accepts it,
#   7. run the 1M tier when its data exists (`BIG_GEN=0` disables it): pread
#      and mmap with a 20 MiB budget, the numpy ADC oracle and the exhaustive
#      ceiling through `phase2_verify.py`, VmHWM <= the budget, and identity
#      between the two backends.
#
# The numbers of every measured run are written to build/phase3_summary.txt.
#
# Environment:
#   DATA_DIR        the 100k case (default data/phase1)
#   VECTORS, NLIST, M, KPQ, K as generated
#   TIGHT_BUDGET_MB cache-smaller-than-index budget: auto (default; the
#                   measured resident page + 4 MiB, so the tier is not tied
#                   to this host's runtime baseline) or an explicit MiB value
#   BIG_GEN         auto (default; on when the data exists) | 1 | 0
#                   Generate the 1M case once (about 21 minutes and 1.5 GB of
#                   headroom) with:
#                   python3 scripts/gen_data.py --out data/phase3 \
#                     --seed 20260902 --vectors 1000000 --queries 200 --dim 128 \
#                     --nlist 1024 --m 16 --kpq 256 --k 10 --quiet --force
#   BIG_DATA_DIR    the 1M case (default data/phase3)
#   BIG_BUDGET_MB   1M budget (default 20)
#   BIG_NPROBE      1M probe count (default 8)
#   SPARSE_VECTORS / SPARSE_NLIST as in phase2_check.sh
#   MAKE, PYTHON, JOBS as in phase1_check.sh
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."

DATA_DIR="${DATA_DIR:-data/phase1}"
VECTORS="${VECTORS:-100000}"
NLIST="${NLIST:-256}"
M="${M:-16}"
KPQ="${KPQ:-256}"
K="${K:-10}"
TIGHT_BUDGET_MB="${TIGHT_BUDGET_MB:-auto}"
SPARSE_VECTORS="${SPARSE_VECTORS:-1000}"
SPARSE_NLIST="${SPARSE_NLIST:-256}"
BIG_GEN="${BIG_GEN:-auto}"
BIG_DATA_DIR="${BIG_DATA_DIR:-data/phase3}"
BIG_BUDGET_MB="${BIG_BUDGET_MB:-20}"
BIG_NPROBE="${BIG_NPROBE:-8}"
MAKE_BIN="${MAKE:-make}"
PYTHON_BIN="${PYTHON:-python3}"
JOBS="${JOBS:-$(nproc 2>/dev/null || echo 4)}"

# A per-run directory: a concurrent or killed run must not delete this
# run's sweep files with its own cleanup trap.
TMP_DIR="${TMP_DIR:-build/tmp/phase3.$$}"
OUT_DIR="$TMP_DIR/out"
SUMMARY="${SUMMARY:-build/phase3_summary.txt}"
mkdir -p "$OUT_DIR"
ERROR_FILE="$TMP_DIR/rejection.txt"

cleanup() {
  rm -rf "$TMP_DIR"
}
trap cleanup EXIT

fail() {
  echo "FAIL: $*"
  exit 1
}

# The six identity keys have one owner: the runner prints the list it
# compares (`--identity-keys`), so this script cannot drift from it.
IDENTITY_KEYS=()

same_as_reference() {
  local reference="$1" backend="$2" out="$3" key a c
  for key in "${IDENTITY_KEYS[@]}"; do
    grep -q "^$key=" "$reference" || fail "the resident output has no $key"
    grep -q "^$key=" "$out" || fail "$backend has no $key"
    a=$(grep "^$key=" "$reference" | cut -d= -f2)
    c=$(grep "^$key=" "$out" | cut -d= -f2)
    [ "$a" = "$c" ] || fail "$backend $key: $c != resident $a"
  done
}

search() {
  local index="$1" queries="$2" gt="$3" backend="$4" nprobe="$5" budget="$6" out="$7"
  ./build/ivfpq_search --index "$index" --queries "$queries" --gt "$gt" \
    --nprobe "$nprobe" --k "$K" --ram-budget-mb "$budget" --backend "$backend" > "$out"
}

echo "== build =="
"$MAKE_BIN" -j"$JOBS" all > /dev/null
key_lines=$(./build/ivfpq_compare --identity-keys) ||
  fail "the runner could not list its identity keys"
while IFS= read -r key; do
  IDENTITY_KEYS+=("$key")
done <<< "$key_lines"
[ "${#IDENTITY_KEYS[@]}" -eq 6 ] ||
  fail "the runner printed ${#IDENTITY_KEYS[@]} identity keys, expected 6"

echo "== the 100k oracle, packed from the current train bundle =="
if [ ! -f "$DATA_DIR/train.ivfpq" ]; then
  "$PYTHON_BIN" scripts/gen_data.py --out "$DATA_DIR" --vectors "$VECTORS" --dim 128 \
    --queries 200 --nlist "$NLIST" --m "$M" --kpq "$KPQ" --k "$K" --quiet --force
fi
mkdir -p "$TMP_DIR/index"
./build/index_pack --train "$DATA_DIR/train.ivfpq" --out "$TMP_DIR/index/index.ivfpq" \
  > "$TMP_DIR/index/pack.txt"
MAIN_INDEX="$TMP_DIR/index/index.ivfpq"

{
  echo "# Phase 3 measured ($(date -u +%Y-%m-%dT%H:%M:%SZ))"
} > "$SUMMARY"

echo "== the three backends agree bit for bit (100k) =="
for nprobe in 8 16; do
  search "$MAIN_INDEX" "$DATA_DIR/queries.vset" "$DATA_DIR/groundtruth.igt" resident "$nprobe" \
    256 "$OUT_DIR/resident-$nprobe.txt"
  for backend in pread mmap; do
    search "$MAIN_INDEX" "$DATA_DIR/queries.vset" "$DATA_DIR/groundtruth.igt" "$backend" \
      "$nprobe" 256 "$OUT_DIR/$backend-$nprobe.txt"
    same_as_reference "$OUT_DIR/resident-$nprobe.txt" "$backend" "$OUT_DIR/$backend-$nprobe.txt"
    # 256 MiB holds the whole 4.69 MB index, so neither cache may evict:
    # this is the README's "the cache holds the whole index" row.
    grep -q "^cache.evictions=0$" "$OUT_DIR/$backend-$nprobe.txt" ||
      fail "$backend evicted at 256 MiB (nprobe $nprobe): the cache should hold the whole index"
  done
  echo "nprobe=$nprobe: pread and mmap equal resident on ${#IDENTITY_KEYS[@]} keys"
done
echo "100k identity: pread and mmap equal resident at nprobe 8 and 16" >> "$SUMMARY"

# The tight tier must not be tied to this host's runtime baseline: budget the
# measured resident page (printed by the 256 MiB identity run) plus 4 MiB, so
# about 1 MiB is left for the cache after the margin on any machine.
if [ "$TIGHT_BUDGET_MB" = "auto" ]; then
  resident_mb=$(grep "^budget.resident_mb=" "$OUT_DIR/pread-16.txt" | cut -d= -f2)
  TIGHT_BUDGET_MB=$(awk -v r="$resident_mb" \
    'BEGIN { v = r + 4.0; print (v == int(v)) ? int(v) : int(v) + 1 }')
  echo "tight budget: measured resident page ${resident_mb} MB + 4 MiB -> ${TIGHT_BUDGET_MB} MiB"
fi

echo "== a cache smaller than the index evicts and still agrees =="
for backend in pread mmap; do
  out="$OUT_DIR/tight-$backend.txt"
  search "$MAIN_INDEX" "$DATA_DIR/queries.vset" "$DATA_DIR/groundtruth.igt" "$backend" 16 \
    "$TIGHT_BUDGET_MB" "$out"
  grep -q "^budget.fits=1$" "$out" || fail "$backend refused a $TIGHT_BUDGET_MB MiB budget"
  same_as_reference "$OUT_DIR/resident-16.txt" "$backend" "$out"
  misses=$(grep "^cache.misses=" "$out" | cut -d= -f2)
  hits=$(grep "^cache.hits=" "$out" | cut -d= -f2)
  evictions=$(grep "^cache.evictions=" "$out" | cut -d= -f2)
  peak=$(grep "^peak_rss_mb=" "$out" | cut -d= -f2)
  open_ms=$(grep "^index.open_ms=" "$out" | cut -d= -f2)
  [ "${misses%.*}" -gt 0 ] || fail "$backend had no cache misses"
  [ "${hits%.*}" -gt 0 ] || fail "$backend had no cache hits"
  [ "${evictions%.*}" -gt 0 ] || fail "$backend had no cache evictions"
  awk -v peak="$peak" -v budget="$TIGHT_BUDGET_MB" \
    'BEGIN { exit (peak <= budget) ? 0 : 1 }' ||
    fail "$backend peak_rss_mb $peak > --ram-budget-mb $TIGHT_BUDGET_MB"
  echo "$backend: hits=$hits misses=$misses evictions=$evictions peak_rss_mb=$peak <= $TIGHT_BUDGET_MB"
  echo "100k $backend budget=$TIGHT_BUDGET_MB open_ms=$open_ms hits=$hits misses=$misses" \
    "evictions=$evictions peak_rss_mb=$peak" >> "$SUMMARY"
done

echo "== the sparse shape: a posting list smaller than k =="
SPARSE_DIR="$TMP_DIR/sparse-data"
"$PYTHON_BIN" scripts/gen_data.py --out "$SPARSE_DIR" --vectors "$SPARSE_VECTORS" --dim 128 \
  --queries 200 --nlist "$SPARSE_NLIST" --m "$M" --kpq "$KPQ" --k "$K" --quiet --force
mkdir -p "$TMP_DIR/sparse"
./build/index_pack --train "$SPARSE_DIR/train.ivfpq" --out "$TMP_DIR/sparse/index.ivfpq" \
  > "$TMP_DIR/sparse/pack.txt"
for nprobe in "$SPARSE_NLIST" 8; do
  search "$TMP_DIR/sparse/index.ivfpq" "$SPARSE_DIR/queries.vset" \
    "$SPARSE_DIR/groundtruth.igt" resident "$nprobe" 256 "$OUT_DIR/sparse-resident-$nprobe.txt"
  for backend in pread mmap; do
    search "$TMP_DIR/sparse/index.ivfpq" "$SPARSE_DIR/queries.vset" \
      "$SPARSE_DIR/groundtruth.igt" "$backend" "$nprobe" 256 \
      "$OUT_DIR/sparse-$backend-$nprobe.txt"
    same_as_reference "$OUT_DIR/sparse-resident-$nprobe.txt" "$backend" \
      "$OUT_DIR/sparse-$backend-$nprobe.txt"
  done
done
echo "sparse identity: pread and mmap equal resident at nprobe 8 and $SPARSE_NLIST" >> "$SUMMARY"
echo "sparse ($SPARSE_VECTORS vectors into $SPARSE_NLIST lists): backends agree"

echo "== poison the index: the structure at open, the values on fill =="
"$PYTHON_BIN" scripts/poison_index.py "$MAIN_INDEX" "$TMP_DIR" "$KPQ" "$M"

check_disk_rejected() {
  local needle="$1" poison="$2" backend="$3"
  if ./build/ivfpq_search --index "$poison" --queries "$DATA_DIR/queries.vset" \
      --gt "$DATA_DIR/groundtruth.igt" --nprobe "$NLIST" --k "$K" \
      --ram-budget-mb 256 --backend "$backend" > /dev/null 2> "$ERROR_FILE"; then
    fail "accepted $poison with --backend $backend"
  fi
  grep -q -F -- "$needle" "$ERROR_FILE" || {
    echo "--- $poison ($backend) ---"
    cat "$ERROR_FILE"
    fail "no message '$needle' for $poison with --backend $backend"
  }
  echo "$backend rejected $poison: $(head -1 "$ERROR_FILE")"
}

for backend in pread mmap; do
  check_disk_rejected "not page-aligned" "$TMP_DIR/poison_unaligned.ivfpq" "$backend"
  check_disk_rejected "cluster lengths" "$TMP_DIR/poison_length.ivfpq" "$backend"
  check_disk_rejected "not the canonical" "$TMP_DIR/poison_offset.ivfpq" "$backend"
  check_disk_rejected "not sorted" "$TMP_DIR/poison_unsorted.ivfpq" "$backend"
  check_disk_rejected "not below ntotal" "$TMP_DIR/poison_id_range.ivfpq" "$backend"
  check_disk_rejected "non-finite" "$TMP_DIR/poison_codebook.ivfpq" "$backend"
  if [ "$KPQ" -lt 256 ]; then
    check_disk_rejected "not a valid PQ centroid" "$TMP_DIR/poison_code.ivfpq" "$backend"
  else
    echo "$backend: skipped the out-of-range code case, kpq=$KPQ makes every byte valid"
  fi
done

echo "== a budget that cannot hold the cache is refused before searching =="
for backend in pread mmap; do
  if ./build/ivfpq_search --index "$MAIN_INDEX" --queries "$DATA_DIR/queries.vset" \
      --gt "$DATA_DIR/groundtruth.igt" --k "$K" --ram-budget-mb 1 \
      --backend "$backend" > "$TMP_DIR/refusal.txt" 2> "$ERROR_FILE"; then
    fail "--ram-budget-mb 1 was accepted with --backend $backend"
  fi
  grep -q -F "ram-budget-mb" "$ERROR_FILE" ||
    fail "the $backend budget refusal has no explanation"
  grep -q "^budget.fits=0$" "$TMP_DIR/refusal.txt" ||
    fail "the $backend refusal does not report budget.fits=0"
  # The structure, the queries and the fixed payload are resident by then; the
  # refusal precedes every posting list, so no cache counter and no scan result
  # may print (`search.kind` is the tool banner, not a result).
  if grep -q "^cache\." "$TMP_DIR/refusal.txt" ||
     grep -q "^search.queries=" "$TMP_DIR/refusal.txt"; then
    fail "the $backend budget 1 refusal came after a posting list"
  fi
  echo "$backend: $(head -1 "$ERROR_FILE")"
done

# 2^44 MiB = 2^64 bytes cannot be represented as a 64-bit byte count (the
# reader would wrap it to 0); the parser must refuse it at the flag.
for backend in pread mmap; do
  if ./build/ivfpq_search --index "$MAIN_INDEX" --queries "$DATA_DIR/queries.vset" \
      --gt "$DATA_DIR/groundtruth.igt" --k "$K" --ram-budget-mb 17592186044416 \
      --backend "$backend" > "$TMP_DIR/overflow.txt" 2> "$ERROR_FILE"; then
    fail "--ram-budget-mb 2^44 was accepted with --backend $backend"
  fi
  grep -q -F "ram-budget-mb" "$ERROR_FILE" ||
    fail "the $backend budget-overflow refusal has no explanation"
  if grep -q "^budget\." "$TMP_DIR/overflow.txt"; then
    fail "the $backend budget overflow was refused after opening the index"
  fi
  echo "$backend: $(head -1 "$ERROR_FILE")"
done
# 2^44 - 1 MiB is the largest budget whose byte form fits: the flag accepts
# it, and the refusal that follows is the plan's (the slot/view table is
# 32-bit), so the constant's boundary is asserted on both sides.
for backend in pread mmap; do
  if ./build/ivfpq_search --index "$MAIN_INDEX" --queries "$DATA_DIR/queries.vset" \
      --gt "$DATA_DIR/groundtruth.igt" --k "$K" --ram-budget-mb 17592186044415 \
      --backend "$backend" > /dev/null 2> "$ERROR_FILE"; then
    fail "--ram-budget-mb 2^44-1 completed a 16 EiB budget with --backend $backend"
  fi
  grep -q -F "more than the table indexes" "$ERROR_FILE" ||
    fail "the $backend largest representable budget was not refused by the plan: $(head -1 "$ERROR_FILE")"
  echo "$backend: 2^44-1 MiB parses, the plan refuses it: $(head -1 "$ERROR_FILE")"
done
# The resident backend compares MB in floating point and never forms the byte
# count, so the budget the disk backends refuse still works there; its results
# must equal the same nprobe-8 reference.
search "$MAIN_INDEX" "$DATA_DIR/queries.vset" "$DATA_DIR/groundtruth.igt" resident 8 \
  17592186044416 "$OUT_DIR/resident-wide.txt"
grep -q "^budget.fits=1$" "$OUT_DIR/resident-wide.txt" ||
  fail "the resident backend refused a budget it never converts to bytes"
same_as_reference "$OUT_DIR/resident-8.txt" "resident 2^44 MiB" \
  "$OUT_DIR/resident-wide.txt"
echo "resident: 2^44 MiB is accepted and agrees with the nprobe-8 reference"

RUN_BIG=0
if [ "$BIG_GEN" = "1" ]; then
  RUN_BIG=1
elif [ "$BIG_GEN" = "0" ]; then
  RUN_BIG=0
elif [ -f "$BIG_DATA_DIR/train.ivfpq" ]; then
  RUN_BIG=1
fi

if [ "$RUN_BIG" = "1" ]; then
  echo "== the 1M tier: out-of-core with a $BIG_BUDGET_MB MiB budget =="
  [ -f "$BIG_DATA_DIR/train.ivfpq" ] || fail "$BIG_DATA_DIR/train.ivfpq is missing"
  BIG_VECTORS=$("$PYTHON_BIN" -c \
    "import json; print(json.load(open('$BIG_DATA_DIR/manifest.json'))['vectors'])")
  BIG_NLIST=$("$PYTHON_BIN" -c \
    "import json; print(json.load(open('$BIG_DATA_DIR/manifest.json'))['nlist'])")
  BIG_INDEX="$TMP_DIR/big/index.ivfpq"
  mkdir -p "$TMP_DIR/big" "$TMP_DIR/big/sweep-pread" "$TMP_DIR/big/sweep-mmap"
  ./build/index_pack --train "$BIG_DATA_DIR/train.ivfpq" --out "$BIG_INDEX" \
    > "$TMP_DIR/big/pack.txt"
  ./build/baseline_scan --vectors "$BIG_DATA_DIR/vectors.vset" \
    --queries "$BIG_DATA_DIR/queries.vset" --gt "$BIG_DATA_DIR/groundtruth.igt" \
    --train "$BIG_DATA_DIR/train.ivfpq" --k "$K" --ram-budget-mb 4096 \
    > "$TMP_DIR/big/exact.txt"
  for backend in pread mmap; do
    for nprobe in "$BIG_NPROBE" "$BIG_NLIST"; do
      ./build/ivfpq_search --index "$BIG_INDEX" --queries "$BIG_DATA_DIR/queries.vset" \
        --gt "$BIG_DATA_DIR/groundtruth.igt" --nprobe "$nprobe" --k "$K" \
        --ram-budget-mb "$BIG_BUDGET_MB" --backend "$backend" \
        > "$TMP_DIR/big/sweep-$backend/$nprobe.txt"
    done
    probe_out="$TMP_DIR/big/sweep-$backend/$BIG_NPROBE.txt"
    peak=$(grep "^peak_rss_mb=" "$probe_out" | cut -d= -f2)
    misses=$(grep "^cache.misses=" "$probe_out" | cut -d= -f2)
    hits=$(grep "^cache.hits=" "$probe_out" | cut -d= -f2)
    evictions=$(grep "^cache.evictions=" "$probe_out" | cut -d= -f2)
    qps=$(grep "^search.qps=" "$probe_out" | cut -d= -f2)
    recall=$(grep "^search.mean_recall=" "$probe_out" | cut -d= -f2)
    awk -v peak="$peak" -v budget="$BIG_BUDGET_MB" \
      'BEGIN { exit (peak <= budget) ? 0 : 1 }' ||
      fail "$backend 1M peak_rss_mb $peak > --ram-budget-mb $BIG_BUDGET_MB"
    [ "${misses%.*}" -gt 0 ] || fail "$backend 1M had no cache misses"
    [ "${evictions%.*}" -gt 0 ] || fail "$backend 1M had no evictions"
    echo "$backend 1M: peak_rss_mb=$peak <= $BIG_BUDGET_MB, evictions=$evictions"
    echo "1M $backend budget=$BIG_BUDGET_MB nmiss=$misses nhit=$hits nevict=$evictions" \
      "peak_rss_mb=$peak qps=$qps recall=$recall" >> "$SUMMARY"
    "$PYTHON_BIN" scripts/phase2_verify.py "$BIG_DATA_DIR" "$BIG_INDEX" \
      "$TMP_DIR/big/pack.txt" "$TMP_DIR/big/exact.txt" "$TMP_DIR/big/sweep-$backend" \
      "$BIG_NPROBE $BIG_NLIST" "$K" "$TMP_DIR/big/summary-$backend.txt" 0
    cat "$TMP_DIR/big/summary-$backend.txt"
  done
  same_as_reference "$TMP_DIR/big/sweep-pread/$BIG_NPROBE.txt" mmap \
    "$TMP_DIR/big/sweep-mmap/$BIG_NPROBE.txt"
  echo "the 1M tier: pread and mmap agree bit for bit, $BIG_VECTORS vectors into $BIG_NLIST lists"
  echo "1M identity: pread and mmap equal at nprobe $BIG_NPROBE" >> "$SUMMARY"
else
  echo "== the 1M tier is skipped (BIG_GEN=0 or no $BIG_DATA_DIR/train.ivfpq) =="
fi

echo "== measured runs recorded in $SUMMARY =="
cat "$SUMMARY"
echo "== Phase 3 acceptance: PASS =="
