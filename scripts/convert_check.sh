#!/usr/bin/env bash
# Converter acceptance:
#   1. build the tools,
#   2. generate a small corpus and its train bundle,
#   3. export the bundle's tables to numpy, import them back, and require the
#      imported bundle to be byte-identical to the original,
#   4. pack both bundles and require identical index bytes, then search the
#      imported one,
#   5. import a table set with no params.json (the foreign-tool path) and pack
#      the result,
#   6. refuse bad tables: a wrong dtype, a wrong shape, an out-of-range
#      assignment, an out-of-range code, a non-finite centroid, a missing file
#      and a params.json that disagrees with the arrays.
#
# Environment:
#   DATA_DIR   output directory            (default $TMP_DIR/data)
#   VECTORS, DIM, NLIST, M, KPQ, QUERIES   generator shape
#   MAKE, PYTHON, JOBS                     as in phase1_check.sh
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."

VECTORS="${VECTORS:-2000}"
DIM="${DIM:-32}"
NLIST="${NLIST:-16}"
M="${M:-8}"
KPQ="${KPQ:-64}"
QUERIES="${QUERIES:-50}"
K="${K:-10}"
MAKE_BIN="${MAKE:-make}"
PYTHON_BIN="${PYTHON:-python3}"
JOBS="${JOBS:-$(nproc 2>/dev/null || echo 4)}"

TMP_DIR="${TMP_DIR:-build/tmp/convert.$$}"
mkdir -p "$TMP_DIR"
DATA_DIR="${DATA_DIR:-$TMP_DIR/data}"
trap 'rm -rf "$TMP_DIR"' EXIT

check_same_bytes() {
  "$PYTHON_BIN" - "$1" "$2" <<'PY'
import hashlib
import sys

digests = []
for path in sys.argv[1:3]:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    digests.append(digest.hexdigest())
assert digests[0] == digests[1], f"{sys.argv[1]} and {sys.argv[2]} differ"
print(f"identical: {digests[0]}")
PY
}

expect_refusal() {
  local name="$1" needle="$2"
  local out="$TMP_DIR/refuse_$name.txt"
  local status=0
  "$PYTHON_BIN" scripts/import_bundle.py import \
    --out "$TMP_DIR/refused_$name.ivfpq" --tables "$TMP_DIR/bad_$name" \
    > "$out" 2>&1 || status=$?
  if [ "$status" -ne 2 ]; then
    echo "FAIL: $name: exit $status, expected 2" >&2
    cat "$out" >&2
    exit 1
  fi
  if ! grep -q -- "$needle" "$out"; then
    echo "FAIL: $name: message does not contain '$needle'" >&2
    cat "$out" >&2
    exit 1
  fi
  echo "refused $name: $(head -1 "$out")"
}

echo "== build =="
"$MAKE_BIN" -j"$JOBS" all

echo "== generate ($VECTORS x $DIM, nlist=$NLIST m=$M kpq=$KPQ) =="
"$PYTHON_BIN" scripts/gen_data.py --out "$DATA_DIR" --vectors "$VECTORS" --dim "$DIM" \
  --queries "$QUERIES" --nlist "$NLIST" --m "$M" --kpq "$KPQ" --k "$K" --quiet --force

echo "== export =="
"$PYTHON_BIN" scripts/import_bundle.py export \
  --bundle "$DATA_DIR/train.ivfpq" --out-dir "$TMP_DIR/tables"

echo "== import =="
"$PYTHON_BIN" scripts/import_bundle.py import \
  --out "$TMP_DIR/imported.ivfpq" --tables "$TMP_DIR/tables"

echo "== byte identity =="
check_same_bytes "$DATA_DIR/train.ivfpq" "$TMP_DIR/imported.ivfpq"

echo "== pack both bundles =="
./build/index_pack --train "$DATA_DIR/train.ivfpq" --out "$TMP_DIR/a.ivfpq" > "$TMP_DIR/pack_a.txt"
./build/index_pack --train "$TMP_DIR/imported.ivfpq" --out "$TMP_DIR/b.ivfpq" > "$TMP_DIR/pack_b.txt"
check_same_bytes "$TMP_DIR/a.ivfpq" "$TMP_DIR/b.ivfpq"

echo "== search both bundles =="
for name in a b; do
  ./build/ivfpq_search --index "$TMP_DIR/$name.ivfpq" --queries "$DATA_DIR/queries.vset" \
    --gt "$DATA_DIR/groundtruth.igt" --nprobe 4 --k "$K" --ram-budget-mb 64 \
    > "$TMP_DIR/search_$name.txt"
done
recall_a=$(grep '^search.mean_recall=' "$TMP_DIR/search_a.txt")
recall_b=$(grep '^search.mean_recall=' "$TMP_DIR/search_b.txt")
if [ -z "$recall_a" ] || [ "$recall_a" != "$recall_b" ]; then
  echo "FAIL: recall differs: '$recall_a' vs '$recall_b'" >&2
  exit 1
fi
echo "search: $recall_b (same as the original)"

echo "== import without params.json =="
cp -r "$TMP_DIR/tables" "$TMP_DIR/noparams"
rm "$TMP_DIR/noparams/params.json"
"$PYTHON_BIN" scripts/import_bundle.py import \
  --out "$TMP_DIR/noparams.ivfpq" --tables "$TMP_DIR/noparams"
./build/index_pack --train "$TMP_DIR/noparams.ivfpq" --out "$TMP_DIR/c.ivfpq" \
  > "$TMP_DIR/pack_c.txt"

echo "== bad tables =="
"$PYTHON_BIN" - "$TMP_DIR/tables" "$TMP_DIR" "$NLIST" "$KPQ" <<'PY'
import os
import shutil
import sys

import numpy as np

tables, tmp, nlist, kpq = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4])


def fresh(name):
    dst = os.path.join(tmp, "bad_" + name)
    shutil.rmtree(dst, ignore_errors=True)
    shutil.copytree(tables, dst)
    return dst


d = fresh("dtype")
np.save(os.path.join(d, "centroids.npy"),
        np.load(os.path.join(d, "centroids.npy")).astype(np.float64))

d = fresh("shape")
np.save(os.path.join(d, "codebook.npy"),
        np.load(os.path.join(d, "codebook.npy"))[:-1])

d = fresh("assignment")
a = np.load(os.path.join(d, "assignments.npy"))
a[0] = nlist
np.save(os.path.join(d, "assignments.npy"), a)

d = fresh("code")
c = np.load(os.path.join(d, "codes.npy"))
c[0, 0] = kpq
np.save(os.path.join(d, "codes.npy"), c)

d = fresh("finite")
c = np.load(os.path.join(d, "centroids.npy"))
c[0, 0] = np.nan
np.save(os.path.join(d, "centroids.npy"), c)

d = fresh("missing")
os.remove(os.path.join(d, "codes.npy"))

d = fresh("params")
with open(os.path.join(d, "params.json"), "w", encoding="utf-8") as handle:
    handle.write('{"dim": 999, "m": 8, "kpq": 64, "dsub": 4, "nlist": 16, "ntotal": 2000}')

d = fresh("params_partial")
with open(os.path.join(d, "params.json"), "w", encoding="utf-8") as handle:
    handle.write('{"dim": 32, "m": 8, "kpq": 64, "dsub": 4, "ntotal": 2000}')

d = fresh("params_metric")
with open(os.path.join(d, "params.json"), "w", encoding="utf-8") as handle:
    handle.write('{"metric": "ip", "dim": 32, "m": 8, "kpq": 64, "dsub": 4, '
                 '"nlist": 16, "ntotal": 2000}')
PY

expect_refusal dtype "expected float32"
expect_refusal shape "multiple of m"
expect_refusal assignment "nlist is"
expect_refusal code "kpq is"
expect_refusal finite "non-finite"
expect_refusal missing "missing"
expect_refusal params "dim is 999"
expect_refusal params_partial "missing 'nlist'"
expect_refusal params_metric "not 'l2_squared'"

echo "== bad bundle header =="
cp "$DATA_DIR/train.ivfpq" "$TMP_DIR/bad_offset.ivfpq"
"$PYTHON_BIN" - "$TMP_DIR/bad_offset.ivfpq" <<'PY'
import struct
import sys

with open(sys.argv[1], "r+b") as handle:
    handle.seek(64 + 32)  # the first section's offset field
    handle.write(struct.pack("<Q", 0))
PY
status=0
"$PYTHON_BIN" scripts/import_bundle.py export --bundle "$TMP_DIR/bad_offset.ivfpq" \
  --out-dir "$TMP_DIR/bad_offset_tables" > "$TMP_DIR/refuse_offset.txt" 2>&1 || status=$?
if [ "$status" -ne 2 ] || ! grep -q "outside the file" "$TMP_DIR/refuse_offset.txt"; then
  echo "FAIL: a section offset of 0 was not refused" >&2
  cat "$TMP_DIR/refuse_offset.txt" >&2
  exit 1
fi
echo "refused offset 0: $(head -1 "$TMP_DIR/refuse_offset.txt")"

echo "== converter acceptance: PASS =="
