#!/usr/bin/env bash
# ivfpq_topk acceptance (`make checktopk`):
#
#   1. generate a 20k x 128 corpus with a 64-deep exact truth and pack it,
#   2. run `ivfpq_topk --k 100 --nprobe 8` over 5 queries and require exactly
#      100 rows per query, ranks 1..100, unique ids and (dist2, id) order,
#   3. recompute every printed exact distance from the vector set in FP32
#      sequential order and require it to match the printed value,
#   4. require the first 64 ids to produce `ivfpq_search`'s own
#      `search.retained_checksum` at k=64, nprobe 8 and the same kernel: the
#      tool's 100-row table must begin with the production path's top 64,
#   5. reject k=0, k=101, nprobe=0, an unknown flag and a missing input file
#      with exit code 2,
#   6. on a 1k x 128 corpus with --nprobe 1, require fewer than 100 rows per
#      query and matching `topk.short_queries` / `topk.min_rows_per_query`.
#
# Environment: MAKE, PYTHON, JOBS as in the other checks. TMP_DIR defaults to a
# per-run directory under build/tmp, so concurrent runs cannot delete each
# other's data.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."

MAKE_BIN="${MAKE:-make}"
PYTHON_BIN="${PYTHON:-python3}"
JOBS="${JOBS:-$(nproc 2>/dev/null || echo 4)}"
TMP_DIR="${TMP_DIR:-build/tmp/topk.$$}"
DATA_DIR="$TMP_DIR/data"
mkdir -p "$TMP_DIR"
trap 'rm -rf "$TMP_DIR"' EXIT

KERNEL="${KERNEL:-avx2}"
echo "== build ($KERNEL kernel) =="
"$MAKE_BIN" -j"$JOBS" all > /dev/null

echo "== generate 20000 x 128, truth depth 64 =="
"$PYTHON_BIN" scripts/gen_data.py --out "$DATA_DIR" --vectors 20000 --dim 128 \
  --queries 5 --nlist 64 --m 16 --kpq 64 --k 64 --quiet --force > /dev/null

echo "== pack =="
./build/index_pack --train "$DATA_DIR/train.ivfpq" --out "$TMP_DIR/index.ivfpq" > /dev/null

echo "== the 100-row table =="
./build/ivfpq_topk --index "$TMP_DIR/index.ivfpq" --queries "$DATA_DIR/queries.vset" \
  --vectors "$DATA_DIR/vectors.vset" --k 100 --nprobe 8 --kernel "$KERNEL" \
  > "$TMP_DIR/topk.txt"
grep -E '^(tool|topk\.(k|nprobe|effective_nprobe|queries|rows|scanned_vectors|total_ms))=' \
  "$TMP_DIR/topk.txt"

echo "== the production top 64 for the same queries =="
./build/ivfpq_search --index "$TMP_DIR/index.ivfpq" --queries "$DATA_DIR/queries.vset" \
  --gt "$DATA_DIR/groundtruth.igt" --k 64 --nprobe 8 --kernel "$KERNEL" \
  --ram-budget-mb 256 > "$TMP_DIR/search.txt"
grep -E '^(search\.(mean_recall|retained_checksum|qps))=' "$TMP_DIR/search.txt"

echo "== verify rows, distances and the 64-row identity =="
"$PYTHON_BIN" - "$TMP_DIR/topk.txt" "$TMP_DIR/search.txt" "$DATA_DIR/vectors.vset" \
  "$DATA_DIR/queries.vset" <<'PY'
import struct
import sys

import numpy as np

topk_path, search_path, vectors_path, queries_path = sys.argv[1:5]

keys = {}
rows = []
with open(topk_path, encoding="utf-8") as handle:
    header_found = False
    for line in handle:
        line = line.rstrip("\n")
        if not header_found:
            if line.startswith("query\trank\tid\tadc_dist\texact_dist"):
                header_found = True
                continue
            key, _, value = line.partition("=")
            keys[key] = value
            continue
        rows.append(line.split("\t"))
assert header_found, "the table header is missing"
assert keys.get("tool") == "ivfpq_topk", keys.get("tool")
assert keys.get("topk.k") == "100", keys.get("topk.k")
assert keys.get("topk.nprobe") == "8", keys.get("topk.nprobe")
assert keys.get("topk.effective_nprobe") == "8", keys.get("topk.effective_nprobe")
assert keys.get("topk.queries") == "5", keys.get("topk.queries")
assert keys.get("topk.min_rows_per_query") == "100", keys.get("topk.min_rows_per_query")
assert keys.get("topk.short_queries") == "0", keys.get("topk.short_queries")
assert int(keys["topk.rows"]) == len(rows), (keys["topk.rows"], len(rows))
assert len(rows) == 5 * 100, len(rows)

parsed = np.array([[int(c) for c in row[:3]] + [float(c) for c in row[3:]]
                   for row in rows], dtype=np.float64)

with open(vectors_path, "rb") as handle:
    raw = handle.read(64)
assert raw[:8] == b"IVFPQVEC", raw[:8]
(_magic, _version, _header_bytes, ntotal, dim, _dtype, _payload_bytes,
 _payload_offset, _metric, _flags, _r) = struct.unpack("<8sIIQIIQQIIQ", raw)
vectors = np.memmap(vectors_path, dtype="<f4", mode="r", offset=64,
                    shape=(ntotal, dim))
with open(queries_path, "rb") as handle:
    qraw = handle.read(64)
qtotal, qdim = struct.unpack("<8sIIQIIQQIIQ", qraw)[3:5]
queries = np.memmap(queries_path, dtype="<f4", mode="r", offset=64,
                    shape=(qtotal, qdim))

worst_exact = 0.0
worst_gap = 0.0
for query in range(5):
    block = parsed[parsed[:, 0] == query]
    assert len(block) == 100, (query, len(block))
    assert list(block[:, 1]) == list(range(1, 101)), "ranks are not 1..100"
    ids = block[:, 2].astype(np.int64)
    assert len(set(ids.tolist())) == 100, "a query repeats an id"
    order = np.lexsort((ids, block[:, 3]))
    assert list(order) == list(range(100)), "rows are not ordered by (adc, id)"
    # Exact distance, sequential FP32 over the dimension: the scan's order.
    exact = np.cumsum((vectors[ids].astype(np.float32) -
                       queries[query].astype(np.float32)) ** 2,
                      axis=1, dtype=np.float32)[:, -1]
    err = np.abs(exact - block[:, 4].astype(np.float32))
    worst_exact = max(worst_exact, float(err.max()))
    worst_gap = max(worst_gap, float(np.abs(block[:, 3] - block[:, 4]).max()))
    assert err.max() <= 2e-6, (query, float(err.max()))
assert worst_gap > 1e-6, "adc and exact are the same column; the tool prints one distance"

BASIS = 14695981039346656037
PRIME = 1099511628211
MASK = 0xFFFFFFFFFFFFFFFF

# FNV-1a over the top 64 ids in ascending order: bench.cpp's per-query value.
def fnv(ids):
    value = BASIS
    for item in ids:
        value = ((value ^ int(item)) * PRIME) & MASK
    return value

search_keys = {}
with open(search_path, encoding="utf-8") as handle:
    for line in handle:
        key, _, value = line.rstrip("\n").partition("=")
        if key.startswith("search."):
            search_keys[key] = value
reference = int(search_keys["search.retained_checksum"])
# run_scan folds the per-query values in query order: (hash ^ q) * prime.
folded = BASIS
for query in range(5):
    block = parsed[parsed[:, 0] == query]
    first64 = sorted(int(value) for value in block[:64, 2])
    folded = ((folded ^ fnv(first64)) * PRIME) & MASK
assert folded == reference, (hex(folded), hex(reference), search_keys)

print(f"rows={len(rows)} per_query=100 max_exact_err={worst_exact:.2e} "
      f"max|adc-exact|={worst_gap:.4f}")
print("the first 64 ids hash to the production retained checksum: ok")
PY

echo "== a short posting list prints fewer rows and says so =="
"$PYTHON_BIN" scripts/gen_data.py --out "$TMP_DIR/short" --vectors 1000 --dim 128 \
  --queries 2 --nlist 16 --m 8 --kpq 16 --k 32 --quiet --force > /dev/null
./build/index_pack --train "$TMP_DIR/short/train.ivfpq" \
  --out "$TMP_DIR/short/index.ivfpq" > /dev/null
./build/ivfpq_topk --index "$TMP_DIR/short/index.ivfpq" \
  --queries "$TMP_DIR/short/queries.vset" --vectors "$TMP_DIR/short/vectors.vset" \
  --k 100 --nprobe 1 > "$TMP_DIR/short.txt"
grep -E '^topk\.(k|queries|rows|min_rows_per_query|short_queries)=' "$TMP_DIR/short.txt"
"$PYTHON_BIN" - "$TMP_DIR/short.txt" <<'PY'
import sys

keys = {}
counts = {}
with open(sys.argv[1], encoding="utf-8") as handle:
    in_table = False
    for line in handle:
        line = line.rstrip("\n")
        if line.startswith("query\trank\tid"):
            in_table = True
            continue
        if not in_table:
            key, _, value = line.partition("=")
            keys[key] = value
            continue
        query, _rank, *_rest = line.split("\t")
        counts[int(query)] = counts.get(int(query), 0) + 1
assert keys["topk.k"] == "100", keys["topk.k"]
assert keys["topk.queries"] == "2", keys["topk.queries"]
assert keys["topk.short_queries"] == "2", keys["topk.short_queries"]
assert keys["topk.rows"] == str(sum(counts.values())), keys
assert int(keys["topk.min_rows_per_query"]) == min(counts.values()), keys
assert 0 < min(counts.values()) < 100, counts
print(f"short lists: rows per query={sorted(counts.values())} "
      f"short_queries=2 min_rows_per_query={keys['topk.min_rows_per_query']}")
PY

echo "== bad flags are rejected =="
if ./build/ivfpq_topk --index "$TMP_DIR/index.ivfpq" --queries "$DATA_DIR/queries.vset" \
    --vectors "$DATA_DIR/vectors.vset" --k 101 > /dev/null 2> "$TMP_DIR/err.txt"; then
  echo "FAIL: accepted --k 101"
  exit 1
fi
grep -q -- "--k must be in 1..100" "$TMP_DIR/err.txt" ||
  { echo "FAIL: the --k rejection did not explain the 1..100 bound"; exit 1; }
if ./build/ivfpq_topk --index "$TMP_DIR/index.ivfpq" --queries "$DATA_DIR/queries.vset" \
    > /dev/null 2> "$TMP_DIR/err2.txt"; then
  echo "FAIL: accepted a missing --vectors"
  exit 1
fi
grep -q -- "--index, --queries and --vectors are required" "$TMP_DIR/err2.txt" ||
  { echo "FAIL: the missing-input rejection was not reported"; exit 1; }
if ./build/ivfpq_topk --index "$TMP_DIR/index.ivfpq" --queries "$DATA_DIR/queries.vset" \
    --vectors "$DATA_DIR/vectors.vset" --k 0 > /dev/null 2> "$TMP_DIR/err3.txt"; then
  echo "FAIL: accepted --k 0"
  exit 1
fi
grep -q -- "--k must be in 1..100" "$TMP_DIR/err3.txt" ||
  { echo "FAIL: the --k 0 rejection did not explain the bound"; exit 1; }
if ./build/ivfpq_topk --index "$TMP_DIR/index.ivfpq" --queries "$DATA_DIR/queries.vset" \
    --vectors "$DATA_DIR/vectors.vset" --nprobe 0 > /dev/null 2> "$TMP_DIR/err4.txt"; then
  echo "FAIL: accepted --nprobe 0"
  exit 1
fi
grep -q -- "--nprobe must be a positive integer" "$TMP_DIR/err4.txt" ||
  { echo "FAIL: the --nprobe 0 rejection was not reported"; exit 1; }
if ./build/ivfpq_topk --index "$TMP_DIR/index.ivfpq" --queries "$DATA_DIR/queries.vset" \
    --vectors "$DATA_DIR/vectors.vset" --frobnicate > /dev/null 2> "$TMP_DIR/err5.txt"; then
  echo "FAIL: accepted an unknown flag"
  exit 1
fi
grep -q -- "unknown flag '--frobnicate'" "$TMP_DIR/err5.txt" ||
  { echo "FAIL: the unknown-flag rejection was not reported"; exit 1; }
echo "rejected as expected: $(head -1 "$TMP_DIR/err.txt")"

echo "== ivfpq_topk acceptance passed =="
