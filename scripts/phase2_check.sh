#!/usr/bin/env bash
# Phase 2 acceptance:
#   1. build the tools, then for each case generate the Phase 1 oracle and pack
#      `index.ivfpq` (main: 100k vectors into 256 lists; sparse: 1k vectors
#      into 256 lists, so a posting list holds fewer than k candidates),
#   2. verify the packed index on the Python side: canonical page-aligned
#      cluster blocks, parallel codes/ids offsets, ids ascending and inside
#      ntotal, codes below kpq, sha256 of the Phase 1 artifacts unchanged,
#   3. run the exact FP32 baseline and the ADC search over an nprobe sweep,
#   4. recompute ADC in numpy per nprobe for exactly those clusters, with the
#      same FP32 accumulation order as the C++ LUT and scan, and require the
#      C++ recall to equal it at *every* swept nprobe (not only at the
#      endpoints), and at nprobe >= nlist to equal the exhaustive ceiling,
#   5. require the budget to hold, QPS to beat the exact baseline on the dense
#      corpus, and poisoned indexes to be rejected.
#
# Environment:
#   DATA_DIR   main output directory        (default data/phase1)
#   VECTORS, DIM, NLIST, M, KPQ, K           main generator shape
#   NP_LIST    main nprobe sweep            (default 1 2 4 8 16 32 64 256)
#   SPARSE_*   sparse case shape            (1000 vectors, 256 lists)
#   MAKE, PYTHON, JOBS                       as in phase1_check.sh
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."

DATA_DIR="${DATA_DIR:-data/phase1}"
VECTORS="${VECTORS:-100000}"
DIM="${DIM:-128}"
NLIST="${NLIST:-256}"
M="${M:-16}"
KPQ="${KPQ:-256}"
K="${K:-10}"
NP_LIST="${NP_LIST:-1 2 4 8 16 32 64 256}"
MAKE_BIN="${MAKE:-make}"
PYTHON_BIN="${PYTHON:-python3}"
JOBS="${JOBS:-$(nproc 2>/dev/null || echo 4)}"

# Per-run like phase3_check.sh: a shared build/tmp means this run's cleanup
# deletes a concurrent run's directory.
TMP_DIR="${TMP_DIR:-build/tmp/phase2.$$}"
mkdir -p "$TMP_DIR"
ERROR_FILE="$TMP_DIR/rejection_message_2.txt"
cleanup() { rm -rf "$TMP_DIR"; }
trap cleanup EXIT

run_case() {
  local name="$1" data_dir="$2" vectors="$3" nlist="$4" m="$5" kpq="$6"
  local np_list="$7" gain="$8"
  local out="$TMP_DIR/$name"
  mkdir -p "$out/sweep"

  echo "== $name: generate ($vectors x $DIM, nlist=$nlist m=$m kpq=$kpq) =="
  "$PYTHON_BIN" scripts/gen_data.py --out "$data_dir" --vectors "$vectors" --dim "$DIM" \
    --queries 200 --nlist "$nlist" --m "$m" --kpq "$kpq" --k "$K" --quiet --force

  echo "== $name: pack index =="
  ./build/index_pack --train "$data_dir/train.ivfpq" --out "$out/index.ivfpq" > "$out/pack.txt"

  echo "== $name: exact FP32 baseline =="
  ./build/baseline_scan --vectors "$data_dir/vectors.vset" \
    --queries "$data_dir/queries.vset" --gt "$data_dir/groundtruth.igt" \
    --train "$data_dir/train.ivfpq" --k "$K" --ram-budget-mb 256 > "$out/exact.txt"

  for nprobe in $np_list; do
    echo "== $name: ADC search (nprobe=$nprobe) =="
    ./build/ivfpq_search --index "$out/index.ivfpq" \
      --queries "$data_dir/queries.vset" --gt "$data_dir/groundtruth.igt" \
      --nprobe "$nprobe" --k "$K" --ram-budget-mb 256 > "$out/sweep/$nprobe.txt"
  done

  echo "== $name: verify the index, the ADC oracle and the sweep =="
  "$PYTHON_BIN" scripts/phase2_verify.py "$data_dir" "$out/index.ivfpq" "$out/pack.txt" \
    "$out/exact.txt" "$out/sweep" "$np_list" "$K" "$out/summary.txt" "$gain"
  cat "$out/summary.txt"
}

echo "== build =="
"$MAKE_BIN" -j"$JOBS" all > /dev/null

run_case "main" "$DATA_DIR" "$VECTORS" "$NLIST" "$M" "$KPQ" "$NP_LIST" 1
run_case "sparse" "$TMP_DIR/sparse-data" "${SPARSE_VECTORS:-1000}" \
  "${SPARSE_NLIST:-256}" "$M" "$KPQ" "${SPARSE_NP_LIST:-1 2 4 8 256}" 0

MAIN_INDEX="$TMP_DIR/main/index.ivfpq"
echo "== poisoned indexes are rejected =="
"$PYTHON_BIN" scripts/poison_index.py "$MAIN_INDEX" "$TMP_DIR" "$KPQ" "$M"

INDEX_POISONS=(
  "$TMP_DIR/poison_unaligned.ivfpq"
  "$TMP_DIR/poison_length.ivfpq"
  "$TMP_DIR/poison_unsorted.ivfpq"
  "$TMP_DIR/poison_id_range.ivfpq"
  "$TMP_DIR/poison_codebook.ivfpq"
  "$TMP_DIR/poison_code.ivfpq"
  "$TMP_DIR/poison_offset.ivfpq"
)

check_rejected() {
  local needle="$1"
  local index="$2"
  if ./build/ivfpq_search --index "$index" --queries "$DATA_DIR/queries.vset" \
      --gt "$DATA_DIR/groundtruth.igt" --k "$K" > /dev/null 2> "$ERROR_FILE"; then
    echo "FAIL: accepted $index"
    exit 1
  fi
  if ! grep -q -F -- "$needle" "$ERROR_FILE"; then
    echo "FAIL: rejected $index without the message '$needle'"
    cat "$ERROR_FILE"
    exit 1
  fi
  echo "rejected as expected: $(head -1 "$ERROR_FILE")"
}
check_rejected "not page-aligned" "${INDEX_POISONS[0]}"
check_rejected "cluster lengths" "${INDEX_POISONS[1]}"
check_rejected "not sorted" "${INDEX_POISONS[2]}"
check_rejected "not below ntotal" "${INDEX_POISONS[3]}"
check_rejected "non-finite" "${INDEX_POISONS[4]}"
check_rejected "not the canonical" "${INDEX_POISONS[6]}"
if [ "$KPQ" -lt 256 ]; then
  check_rejected "not a valid PQ centroid" "${INDEX_POISONS[5]}"
else
  echo "skipped the out-of-range code case: kpq=$KPQ makes every byte valid"
fi

echo "== the budget and nprobe are checked before loading =="
if ./build/ivfpq_search --index "$MAIN_INDEX" --queries "$DATA_DIR/queries.vset" \
    --gt "$DATA_DIR/groundtruth.igt" --ram-budget-mb 1 > "$TMP_DIR/refusal.txt" 2> "$ERROR_FILE"; then
  echo "FAIL: --ram-budget-mb 1 was accepted"
  exit 1
fi
grep -q -F "ram-budget-mb" "$ERROR_FILE" || {
  echo "FAIL: the budget refusal has no explanation"
  cat "$ERROR_FILE"
  exit 1
}
if grep -q "index.load_ms" "$TMP_DIR/refusal.txt"; then
  echo "FAIL: the budget was checked after loading the index"
  exit 1
fi
echo "budget refused from the headers before any payload: ok"
if ./build/ivfpq_search --index "$MAIN_INDEX" --queries "$DATA_DIR/queries.vset" \
    --gt "$DATA_DIR/groundtruth.igt" --nprobe 0 > /dev/null 2> "$ERROR_FILE"; then
  echo "FAIL: --nprobe 0 was accepted"
  exit 1
fi
grep -q -F -- "--nprobe must be in" "$ERROR_FILE" || {
  echo "FAIL: --nprobe 0 was rejected without the range message"
  cat "$ERROR_FILE"
  exit 1
}
echo "rejected as expected: $(head -1 "$ERROR_FILE")"

echo "== Phase 2 acceptance: PASS =="
