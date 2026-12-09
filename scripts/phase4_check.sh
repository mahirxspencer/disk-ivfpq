#!/usr/bin/env bash
# Phase 4 acceptance (SIMD, threads and the three-way runner):
#   1. build, and pack `index.ivfpq` from the *current* train bundle so a
#      stale index cannot pass,
#   2. kernel identity: scalar and AVX2 agree bit for bit on all six search
#      keys, on all three backends, at 1/2/4 query workers (the AVX2 kernel
#      reads a transposed fixed payload and eight accumulators at a time),
#   3. thread identity: the same six keys at 1, 2 and 4 workers, resident and
#      through both disk caches (a shared cache must pin each worker's block),
#   4. measured throughput: the AVX2 kernel must beat the scalar kernel, and
#      4 workers must beat 1 worker, on the best of five interleaved rounds
#      (each round measures a configuration twenty times in-process); the
#      numbers are recorded, not compared across hosts,
#   5. the tight tier with 2 workers: the cache is smaller than the index and
#      must still evict, agree bit for bit and stay inside the budget,
#   6. poisoned structures and values are still rejected with 4 workers racing
#      into the cache, and invalid --threads/--kernel values are usage errors,
#   7. `ivfpq_compare` runs the exact, mmap and pread modes as three children,
#      requires compare.identity=1, exact recall 1.0, and positive byte counts
#      and peaks inside the budgets,
#   8. the 1M tier (when its data exists) with 1 and 4 workers: pread and mmap
#      agree, and the peak stays inside the 20 MiB budget.
#
# Every measured number is written to build/phase4_summary.txt.
#
# Environment:
#   DATA_DIR        the 100k case (default data/phase1)
#   VECTORS, NLIST, M, KPQ, K as generated
#   TIGHT_BUDGET_MB auto (default; measured resident page + 4 MiB) or explicit
#   BIG_GEN         auto (default; on when the data exists) | 1 | 0
#   BIG_DATA_DIR    the 1M case (default data/phase3)
#   BIG_BUDGET_MB   1M budget (default 20)
#   BIG_NPROBE      1M probe count (default 8)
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
BIG_GEN="${BIG_GEN:-auto}"
BIG_DATA_DIR="${BIG_DATA_DIR:-data/phase3}"
BIG_BUDGET_MB="${BIG_BUDGET_MB:-20}"
BIG_NPROBE="${BIG_NPROBE:-8}"
MAKE_BIN="${MAKE:-make}"
PYTHON_BIN="${PYTHON:-python3}"
JOBS="${JOBS:-$(nproc 2>/dev/null || echo 4)}"

TMP_DIR="${TMP_DIR:-build/tmp/phase4.$$}"
OUT_DIR="$TMP_DIR/out"
SUMMARY="${SUMMARY:-build/phase4_summary.txt}"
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

# Both files must actually print every identity key (two files that both
# stopped printing one would otherwise compare equal), then the values must
# match.
same_as_reference() {
  local reference="$1" label="$2" out="$3" key a c
  for key in "${IDENTITY_KEYS[@]}"; do
    grep -q "^$key=" "$reference" || fail "$label: the reference has no $key"
    grep -q "^$key=" "$out" || fail "$label: no $key"
    a=$(grep "^$key=" "$reference" | cut -d= -f2)
    c=$(grep "^$key=" "$out" | cut -d= -f2)
    [ "$a" = "$c" ] || fail "$label $key: $c != reference $a"
  done
}

search() {
  local index="$1" queries="$2" gt="$3" backend="$4" nprobe="$5" budget="$6"
  local kernel="$7" threads="$8" out="$9"
  ./build/ivfpq_search --index "$index" --queries "$queries" --gt "$gt" \
    --nprobe "$nprobe" --k "$K" --ram-budget-mb "$budget" --backend "$backend" \
    --kernel "$kernel" --threads "$threads" > "$out"
}

# Echoes "<cpu us/query> <best wall ms>" for one configuration. CPU time is
# the fair scalar-vs-AVX2 number on a shared host; wall time is what threading
# divides. Each configuration runs the query set twenty times in-process,
# which lifts both the CPU-clock quantum (one 15.6 ms Windows tick) and the
# host's scheduling noise well below the measured gap; the wall number is the
# fastest repetition.
# Returns non-zero when the tool fails: inside a command substitution `set
# -e` is inactive, so the caller checks this rather than comparing zeros.
measure() {
  local index="$1" queries="$2" gt="$3" kernel="$4" threads="$5" out cpu wall
  out=$(./build/ivfpq_search --index "$index" --queries "$queries" --gt "$gt" \
    --nprobe 8 --k "$K" --ram-budget-mb 256 --kernel "$kernel" --threads "$threads" \
    --repeat 20) || return 1
  cpu=$(printf '%s\n' "$out" | grep "^search.cpu_us_per_query=" | cut -d= -f2)
  wall=$(printf '%s\n' "$out" | grep "^search.total_ms=" | cut -d= -f2)
  [ -n "$cpu" ] && [ -n "$wall" ] || return 1
  echo "$cpu $wall"
}

min_float() {
  awk -v a="$1" -v b="$2" 'BEGIN { print (a < b) ? a : b }'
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
QUERIES="$DATA_DIR/queries.vset"
GT="$DATA_DIR/groundtruth.igt"

{
  echo "# Phase 4 measured ($(date -u +%Y-%m-%dT%H:%M:%SZ))"
} > "$SUMMARY"

echo "== scalar and AVX2 agree on every backend and worker count (100k) =="
search "$MAIN_INDEX" "$QUERIES" "$GT" resident 8 256 scalar 1 "$OUT_DIR/ref.txt"
for kernel in scalar avx2; do
  for backend in resident pread mmap; do
    for threads in 1 2 4; do
      out="$OUT_DIR/identity-$kernel-$backend-$threads.txt"
      search "$MAIN_INDEX" "$QUERIES" "$GT" "$backend" 8 256 "$kernel" "$threads" "$out"
      grep -q "^search.kernel=$kernel$" "$out" ||
        fail "$kernel/$backend/$threads: search.kernel is not $kernel"
      grep -q "^search.threads=$threads$" "$out" ||
        fail "$kernel/$backend/$threads: search.threads is not $threads"
      same_as_reference "$OUT_DIR/ref.txt" "$kernel/$backend/$threads" "$out"
    done
  done
done
search "$MAIN_INDEX" "$QUERIES" "$GT" resident 16 256 avx2 1 "$OUT_DIR/ref16.txt"
for kernel in scalar avx2; do
  for backend in pread mmap; do
    out="$OUT_DIR/identity16-$kernel-$backend.txt"
    search "$MAIN_INDEX" "$QUERIES" "$GT" "$backend" 16 256 "$kernel" 4 "$out"
    grep -q "^search.kernel=$kernel$" "$out" ||
      fail "$kernel/$backend/nprobe16: search.kernel is not $kernel"
    grep -q "^search.threads=4$" "$out" ||
      fail "$kernel/$backend/nprobe16: search.threads is not 4"
    same_as_reference "$OUT_DIR/ref16.txt" "$kernel/$backend/nprobe16" "$out"
  done
done
echo "kernel/thread identity: scalar and avx2, resident/pread/mmap, 1/2/4 workers" >> "$SUMMARY"

# This host is a shared laptop: a run can be descheduled for tens of
# milliseconds, so each configuration's best of five interleaved runs is the
# comparable number. Noise only ever adds time, and interleaving makes both
# configurations see the same load.
echo "== measured throughput (best of five interleaved runs) =="
scalar_cpu=1000000
avx2_cpu=1000000
avx2_wall=1000000
threads_wall=1000000
for round in 1 2 3 4 5; do
  read -r s_cpu _ <<< "$(measure "$MAIN_INDEX" "$QUERIES" "$GT" scalar 1)" ||
    fail "the scalar measurement failed"
  read -r a_cpu a_wall <<< "$(measure "$MAIN_INDEX" "$QUERIES" "$GT" avx2 1)" ||
    fail "the AVX2 measurement failed"
  read -r _ t_wall <<< "$(measure "$MAIN_INDEX" "$QUERIES" "$GT" avx2 4)" ||
    fail "the 4-worker measurement failed"
  scalar_cpu=$(min_float "$scalar_cpu" "$s_cpu")
  avx2_cpu=$(min_float "$avx2_cpu" "$a_cpu")
  avx2_wall=$(min_float "$avx2_wall" "$a_wall")
  threads_wall=$(min_float "$threads_wall" "$t_wall")
done
awk -v a="$avx2_cpu" -v s="$scalar_cpu" 'BEGIN { exit (a < s) ? 0 : 1 }' ||
  fail "AVX2 cpu ${avx2_cpu} us/query is not below scalar cpu ${scalar_cpu} us/query"
awk -v a="$threads_wall" -v s="$avx2_wall" \
  'BEGIN { exit (a < s * 0.75) ? 0 : 1 }' ||
  fail "4-worker wall ${threads_wall} ms is not below 0.75 x 1-worker wall ${avx2_wall} ms"
echo "cpu best: scalar 1w $scalar_cpu us/query, avx2 1w $avx2_cpu us/query; wall best: avx2 1w $avx2_wall ms, avx2 4w $threads_wall ms"
echo "timing scalar_1w_cpu_us_per_query=$scalar_cpu avx2_1w_cpu_us_per_query=$avx2_cpu" \
  "avx2_1w_wall_ms=$avx2_wall avx2_4w_wall_ms=$threads_wall" >> "$SUMMARY"

# The tight tier is not tied to this host's runtime baseline: budget the
# measured resident page (printed by the 256 MiB identity run) plus 4 MiB.
if [ "$TIGHT_BUDGET_MB" = "auto" ]; then
  resident_mb=$(grep "^budget.resident_mb=" "$OUT_DIR/identity-avx2-pread-1.txt" | cut -d= -f2)
  TIGHT_BUDGET_MB=$(awk -v r="$resident_mb" \
    'BEGIN { v = r + 4.0; print (v == int(v)) ? int(v) : int(v) + 1 }')
  echo "tight budget: measured resident page ${resident_mb} MB + 4 MiB -> ${TIGHT_BUDGET_MB} MiB"
fi

echo "== the tight tier with 2 workers: evicts, agrees, stays inside =="
for backend in pread mmap; do
  out="$OUT_DIR/tight-$backend.txt"
  search "$MAIN_INDEX" "$QUERIES" "$GT" "$backend" 16 "$TIGHT_BUDGET_MB" avx2 2 "$out"
  grep -q "^budget.fits=1$" "$out" || fail "$backend refused a $TIGHT_BUDGET_MB MiB budget"
  grep -q "^budget.threads=2$" "$out" || fail "$backend did not plan for two workers"
  same_as_reference "$OUT_DIR/ref16.txt" "tight/$backend" "$out"
  misses=$(grep "^cache.misses=" "$out" | cut -d= -f2)
  hits=$(grep "^cache.hits=" "$out" | cut -d= -f2)
  evictions=$(grep "^cache.evictions=" "$out" | cut -d= -f2)
  peak=$(grep "^peak_rss_mb=" "$out" | cut -d= -f2)
  [ "${misses%.*}" -gt 0 ] || fail "$backend had no cache misses"
  [ "${hits%.*}" -gt 0 ] || fail "$backend had no cache hits"
  [ "${evictions%.*}" -gt 0 ] || fail "$backend had no cache evictions"
  awk -v peak="$peak" -v budget="$TIGHT_BUDGET_MB" \
    'BEGIN { exit (peak <= budget) ? 0 : 1 }' ||
    fail "$backend peak_rss_mb $peak > --ram-budget-mb $TIGHT_BUDGET_MB"
  echo "$backend 2w: hits=$hits misses=$misses evictions=$evictions peak_rss_mb=$peak <= $TIGHT_BUDGET_MB"
  echo "100k $backend budget=$TIGHT_BUDGET_MB threads=2 hits=$hits misses=$misses" \
    "evictions=$evictions peak_rss_mb=$peak" >> "$SUMMARY"
done

echo "== poisoned indexes and flags are rejected with 4 workers =="
"$PYTHON_BIN" scripts/poison_index.py "$MAIN_INDEX" "$TMP_DIR" "$KPQ" "$M"

check_disk_rejected() {
  local needle="$1" poison="$2" backend="$3"
  if ./build/ivfpq_search --index "$poison" --queries "$QUERIES" --gt "$GT" \
      --nprobe "$NLIST" --k "$K" --ram-budget-mb 256 --backend "$backend" \
      --threads 4 > /dev/null 2> "$ERROR_FILE"; then
    fail "accepted $poison with --backend $backend"
  fi
  grep -q -F -- "$needle" "$ERROR_FILE" || {
    echo "--- $poison ($backend) ---"
    cat "$ERROR_FILE"
    fail "no message '$needle' for $poison with --backend $backend"
  }
  echo "$backend rejected $(basename "$poison") with 4 workers: $(head -1 "$ERROR_FILE")"
}

check_disk_rejected "not sorted" "$TMP_DIR/poison_unsorted.ivfpq" pread
check_disk_rejected "not below ntotal" "$TMP_DIR/poison_id_range.ivfpq" mmap
check_disk_rejected "non-finite" "$TMP_DIR/poison_codebook.ivfpq" mmap
if [ "$KPQ" -lt 256 ]; then
  check_disk_rejected "not a valid PQ centroid" "$TMP_DIR/poison_code.ivfpq" pread
else
  echo "skipped the out-of-range code case, kpq=$KPQ makes every byte valid"
fi

check_usage_rejected() {
  local what="$1"
  shift
  if ./build/ivfpq_search "$@" > /dev/null 2> "$ERROR_FILE"; then
    fail "accepted $what"
  fi
  grep -q "error:" "$ERROR_FILE" || fail "no error message for $what"
  echo "usage rejected $what: $(head -1 "$ERROR_FILE")"
}
check_usage_rejected "--threads 0" --index "$MAIN_INDEX" --queries "$QUERIES" --gt "$GT" \
  --threads 0
check_usage_rejected "--threads 65" --index "$MAIN_INDEX" --queries "$QUERIES" --gt "$GT" \
  --threads 65
check_usage_rejected "--kernel nope" --index "$MAIN_INDEX" --queries "$QUERIES" --gt "$GT" \
  --kernel nope
check_usage_rejected "--repeat 0" --index "$MAIN_INDEX" --queries "$QUERIES" --gt "$GT" \
  --repeat 0
check_usage_rejected "--repeat 10001" --index "$MAIN_INDEX" --queries "$QUERIES" --gt "$GT" \
  --repeat 10001
# The runner's --ram-budget-mb reaches the disk children, which form the byte
# count, so it is refused at the flag like ivfpq_search's; --exact-budget-mb
# reaches the baseline and stays unbounded.
if ./build/ivfpq_compare --index "$MAIN_INDEX" --vectors "$DATA_DIR/vectors.vset" \
    --queries "$QUERIES" --gt "$GT" --ram-budget-mb 17592186044416 \
    > /dev/null 2> "$ERROR_FILE"; then
  fail "the runner accepted --ram-budget-mb 2^44"
fi
grep -q -F "ram-budget-mb" "$ERROR_FILE" ||
  fail "the runner budget-overflow refusal has no explanation"
echo "runner rejected --ram-budget-mb 2^44: $(head -1 "$ERROR_FILE")"

echo "== the three-way runner: exact vs mmap vs pread, 4 workers =="
./build/ivfpq_compare --index "$MAIN_INDEX" --vectors "$DATA_DIR/vectors.vset" \
  --queries "$QUERIES" --gt "$GT" --nprobe 8 --k "$K" --threads 4 \
  --ram-budget-mb 256 --exact-budget-mb 256 > "$OUT_DIR/compare.txt"
grep -q "^compare.identity=1$" "$OUT_DIR/compare.txt" || fail "the runner lost identity"
grep -q "^compare.ok=1$" "$OUT_DIR/compare.txt" || fail "the runner reported a failed check"
grep -q "^compare.exact_recall=1.000000$" "$OUT_DIR/compare.txt" ||
  fail "the exact row is not perfect"
rows=$(awk '$1 == "exact" || $1 == "mmap" || $1 == "pread" { n++ } END { print n + 0 }' \
  "$OUT_DIR/compare.txt")
[ "$rows" -eq 3 ] || fail "the runner printed $rows mode rows, expected 3"
exact_bytes=$(grep "^compare.exact_bytes_read=" "$OUT_DIR/compare.txt" | cut -d= -f2)
mmap_bytes=$(grep "^compare.mmap_bytes_mapped=" "$OUT_DIR/compare.txt" | cut -d= -f2)
pread_bytes=$(grep "^compare.pread_bytes_read=" "$OUT_DIR/compare.txt" | cut -d= -f2)
[ "${exact_bytes:-0}" -gt 0 ] || fail "the exact row reported no bytes read"
[ "${mmap_bytes:-0}" -gt 0 ] || fail "mmap reported no mapped bytes"
[ "${pread_bytes:-0}" -gt 0 ] || fail "pread reported no bytes read"
cat "$OUT_DIR/compare.txt"
{
  echo "# 100k compare: identity=1, exact recall 1.0, three rows"
  cat "$OUT_DIR/compare.txt"
} >> "$SUMMARY"

RUN_BIG=0
if [ "$BIG_GEN" = "1" ]; then
  RUN_BIG=1
elif [ "$BIG_GEN" = "0" ]; then
  RUN_BIG=0
elif [ -f "$BIG_DATA_DIR/train.ivfpq" ]; then
  RUN_BIG=1
fi

if [ "$RUN_BIG" = "1" ]; then
  echo "== the 1M tier with 1 and 4 workers =="
  [ -f "$BIG_DATA_DIR/train.ivfpq" ] || fail "$BIG_DATA_DIR/train.ivfpq is missing"
  mkdir -p "$TMP_DIR/big"
  BIG_INDEX="$TMP_DIR/big/index.ivfpq"
  ./build/index_pack --train "$BIG_DATA_DIR/train.ivfpq" --out "$BIG_INDEX" \
    > "$TMP_DIR/big/pack.txt"
  for backend in pread mmap; do
    for threads in 1 4; do
      out="$TMP_DIR/big/$backend-$threads.txt"
      search "$BIG_INDEX" "$BIG_DATA_DIR/queries.vset" "$BIG_DATA_DIR/groundtruth.igt" \
        "$backend" "$BIG_NPROBE" "$BIG_BUDGET_MB" avx2 "$threads" "$out"
      peak=$(grep "^peak_rss_mb=" "$out" | cut -d= -f2)
      awk -v peak="$peak" -v budget="$BIG_BUDGET_MB" \
        'BEGIN { exit (peak <= budget) ? 0 : 1 }' ||
        fail "$backend ${threads}w 1M peak_rss_mb $peak > --ram-budget-mb $BIG_BUDGET_MB"
    done
    same_as_reference "$TMP_DIR/big/$backend-1.txt" "$backend 1M/4w" \
      "$TMP_DIR/big/$backend-4.txt"
    peak4=$(grep "^peak_rss_mb=" "$TMP_DIR/big/$backend-4.txt" | cut -d= -f2)
    echo "$backend 1M 4w: identity with 1w, peak_rss_mb=$peak4 <= $BIG_BUDGET_MB"
    echo "1M $backend budget=$BIG_BUDGET_MB threads=1/4 peak4_mb=$peak4" >> "$SUMMARY"
  done
  same_as_reference "$TMP_DIR/big/pread-4.txt" "1M mmap" "$TMP_DIR/big/mmap-4.txt"
  echo "1M identity: pread and mmap agree at 4 workers" >> "$SUMMARY"
else
  echo "== the 1M tier is skipped (BIG_GEN=0 or no $BIG_DATA_DIR/train.ivfpq) =="
fi

echo "== measured runs recorded in $SUMMARY =="
cat "$SUMMARY"
echo "== Phase 4 acceptance: PASS =="
