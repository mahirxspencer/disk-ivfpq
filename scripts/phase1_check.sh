#!/usr/bin/env bash
# Phase 1 acceptance:
#   1. build the tools with the strict flags,
#   2. generate the oracle and the IVF-PQ training bundle,
#   3. verify manifest sizes/sha256 and the container table,
#   4. require the exact FP32 baseline to reach Recall@10 == 1.000000 with
#      bit-identical distances and a peak RSS inside the budget,
#   5. require poisoned copies of the train bundle to be rejected: an
#      out-of-range assignment (0xFFFFFFFF), a non-finite codebook value, and,
#      when kpq < 256, an out-of-range PQ code (with kpq = 256 every byte is a
#      valid code, so that case cannot exist and is skipped with a notice),
#   6. require out-of-range flags and an impossible RAM budget to be rejected.
#
# The rejection checks match the bytes of the loader's message, not a bare word
# such as "assignments": the message starts with the poisoned copy's path, so a
# needle like "assignments" would also match an unrelated failure.
#
# Environment:
#   DATA_DIR   output directory            (default data/phase1)
#   VECTORS    corpus size                 (default 100000)
#   QUERIES    query count                 (default 200)
#   DIM, NLIST, M, KPQ    generator shape  (defaults 128, 256, 16, 256)
#   MAKE       make command                (default make)
#   PYTHON     python interpreter          (default python3)
#   JOBS       parallel build jobs         (default nproc)
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."

DATA_DIR="${DATA_DIR:-data/phase1}"
VECTORS="${VECTORS:-100000}"
QUERIES="${QUERIES:-200}"
DIM="${DIM:-128}"
NLIST="${NLIST:-256}"
M="${M:-16}"
KPQ="${KPQ:-256}"
K="${K:-10}"
MAKE_BIN="${MAKE:-make}"
PYTHON_BIN="${PYTHON:-python3}"
JOBS="${JOBS:-$(nproc 2>/dev/null || echo 4)}"

# Temporary files stay on a *relative* path inside the project: the Python
# interpreter may be a native Windows build launched from a POSIX shell, and a
# relative path needs no /tmp translation between the two.
TMP_DIR="${TMP_DIR:-build/tmp}"
mkdir -p "$TMP_DIR"
SCAN_FILE="$TMP_DIR/phase1_scan.txt"
WIDE_BUDGET_FILE="$TMP_DIR/wide_budget.txt"
POISON_INDEX="$TMP_DIR/poison_assignments.ivfpq"
POISON_CODEBOOK="$TMP_DIR/poison_codebook.ivfpq"
POISON_CODES="$TMP_DIR/poison_codes.ivfpq"
ERROR_FILE="$TMP_DIR/rejection_message.txt"
trap 'rm -f "$SCAN_FILE" "$WIDE_BUDGET_FILE" "$POISON_INDEX" "$POISON_CODEBOOK" "$POISON_CODES" "$ERROR_FILE"' EXIT

echo "== build =="
"$MAKE_BIN" -j"$JOBS" all

echo "== generate ($VECTORS x $DIM, $QUERIES queries, nlist=$NLIST m=$M kpq=$KPQ) =="
"$PYTHON_BIN" scripts/gen_data.py --out "$DATA_DIR" --vectors "$VECTORS" --dim "$DIM" \
  --queries "$QUERIES" --nlist "$NLIST" --m "$M" --kpq "$KPQ" --k "$K" --quiet --force

echo "== exact FP32 baseline =="
./build/baseline_scan --vectors "$DATA_DIR/vectors.vset" \
  --queries "$DATA_DIR/queries.vset" --gt "$DATA_DIR/groundtruth.igt" \
  --train "$DATA_DIR/train.ivfpq" --k "$K" --ram-budget-mb 256 | tee "$SCAN_FILE"

echo "== verify artifacts, container and recall =="
"$PYTHON_BIN" - "$DATA_DIR" "$SCAN_FILE" "$K" <<'PY'
import hashlib
import json
import os
import sys

data_dir, scan_path, k = sys.argv[1], sys.argv[2], sys.argv[3]

scan = {}
with open(scan_path, "r", encoding="utf-8") as handle:
    for line in handle:
        line = line.strip()
        if "=" in line:
            key, value = line.split("=", 1)
            scan[key] = value
manifest = json.load(open(os.path.join(data_dir, "manifest.json"), "r", encoding="utf-8"))

for name, info in manifest["files"].items():
    path = os.path.join(data_dir, name)
    assert os.path.getsize(path) == info["bytes"], f"{name}: size mismatch"
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    assert digest.hexdigest() == info["sha256"], f"{name}: sha256 mismatch"

assert int(scan["dataset.ntotal"]) == manifest["vectors"], scan["dataset.ntotal"]
assert int(scan["dataset.dim"]) == manifest["dim"], scan["dataset.dim"]
assert int(scan["dataset.payload_bytes"]) == manifest["vectors"] * manifest["dim"] * 4
assert int(scan["groundtruth.nq"]) == manifest["queries"], scan["groundtruth.nq"]
assert int(scan["groundtruth.k"]) >= manifest["k"], scan["groundtruth.k"]
assert scan["train.kind"] == "0", scan["train.kind"]
assert int(scan["train.nlist"]) == manifest["nlist"], scan["train.nlist"]
assert int(scan["train.m"]) == manifest["m"], scan["train.m"]
assert int(scan["train.kpq"]) == manifest["kpq"], scan["train.kpq"]
assert int(scan["train.dsub"]) == manifest["dsub"], scan["train.dsub"]
print(f"train bundle: {scan['train.sections']} sections, {scan['train.file_bytes']} bytes, "
      "shapes and subscripts in range")

assert scan["rss.source"] in ("proc_status", "getrusage"), scan["rss.source"]
assert scan["rss.peak_source"] in ("hwm", "sampled"), scan["rss.peak_source"]
assert int(scan["peak_rss_kb"]) > 0, scan["peak_rss_kb"]
assert int(scan["budget.fits"]) == 1, scan["budget.fits"]
mean_recall = float(scan["scan.mean_recall"])
min_recall = float(scan["scan.min_recall"])
assert mean_recall >= 0.999999, f"mean Recall@{k} {mean_recall} != 1.0"
assert min_recall >= 0.999999, f"min Recall@{k} {min_recall} != 1.0"
assert int(scan["scan.perfect_queries"]) == int(scan["scan.queries"]), scan["scan.perfect_queries"]
assert float(scan["scan.max_abs_dist_err"]) == 0.0, scan["scan.max_abs_dist_err"]
print(f"exact baseline: Recall@{k} = {mean_recall:.6f}, max_abs_dist_err = 0, "
      f"peak RSS {scan['peak_rss_mb']} MB ({scan['rss.peak_source']})")
PY

echo "== poisoned train bundles are rejected =="
"$PYTHON_BIN" - "$DATA_DIR" "$POISON_INDEX" "$POISON_CODEBOOK" "$POISON_CODES" "$KPQ" <<'PY'
import os
import struct
import sys

data_dir, out_assignments, out_codebook, out_codes, kpq = sys.argv[1:6]
kpq = int(kpq)
blob = bytearray(open(os.path.join(data_dir, "train.ivfpq"), "rb").read())
assert blob[:8] == b"IVFPQC01"
section_count = struct.unpack_from("<I", blob, 20)[0]
sections = {}
for i in range(section_count):
    name, _kind, _flags, offset, nbytes, _rows, _cols = struct.unpack_from(
        "<24sIIQQQQ", blob, 64 + i * 64
    )
    sections[name.rstrip(b"\0").decode()] = (offset, nbytes)

poisoned = bytearray(blob)
struct.pack_into("<I", poisoned, sections["assignments"][0], 0xFFFFFFFF)
open(out_assignments, "wb").write(poisoned)

poisoned = bytearray(blob)
struct.pack_into("<f", poisoned, sections["codebook"][0], float("nan"))
open(out_codebook, "wb").write(poisoned)

if kpq < 256:
    poisoned = bytearray(blob)
    poisoned[sections["codes"][0]] = kpq
    open(out_codes, "wb").write(poisoned)
PY

check_rejected() {
  local needle="$1"
  shift
  if ./build/baseline_scan "$@" > /dev/null 2> "$ERROR_FILE"; then
    echo "FAIL: accepted $*"
    exit 1
  fi
  if ! grep -q -F -- "$needle" "$ERROR_FILE"; then
    echo "FAIL: rejected $* without the message '$needle'"
    cat "$ERROR_FILE"
    exit 1
  fi
  echo "rejected as expected: $(head -1 "$ERROR_FILE")"
}
check_rejected "is not a valid IVF cluster" --vectors "$DATA_DIR/vectors.vset" \
  --train "$POISON_INDEX"
check_rejected "has a non-finite value" --vectors "$DATA_DIR/vectors.vset" \
  --train "$POISON_CODEBOOK"
if [ "$KPQ" -lt 256 ]; then
  check_rejected "is not a valid PQ centroid" --vectors "$DATA_DIR/vectors.vset" \
    --train "$POISON_CODES"
else
  echo "skipped the out-of-range code case: kpq=$KPQ makes every byte a valid code"
fi

echo "== out-of-range flags and budgets are rejected =="
# A 64-bit value that would wrap to a valid uint32 must be rejected before the
# narrowing cast, not after it.
check_rejected "--k must be in 1.." --vectors "$DATA_DIR/vectors.vset" --queries "$DATA_DIR/queries.vset" \
  --gt "$DATA_DIR/groundtruth.igt" --k 4294967306
# 1 MB is below the 16 MB loader overhead for every dataset, so the budget is
# refused before any payload is read (32 MB would legitimately fit a 5k corpus).
check_rejected "ram-budget-mb" --vectors "$DATA_DIR/vectors.vset" \
  --queries "$DATA_DIR/queries.vset" --gt "$DATA_DIR/groundtruth.igt" --ram-budget-mb 1
# The refusal must come from the headers: no payload key may have been printed.
if ./build/baseline_scan --vectors "$DATA_DIR/vectors.vset" --queries "$DATA_DIR/queries.vset" \
    --gt "$DATA_DIR/groundtruth.igt" --ram-budget-mb 1 2> /dev/null | grep -q "dataset.ntotal"; then
  echo "FAIL: the budget was checked after loading the dataset"
  exit 1
fi
echo "budget checked before any payload load: ok"

# The exact baseline compares MB in floating point and never forms the byte
# count, so the largest --ram-budget-mb the disk tools refuse is still valid
# here: the one-way bound is deliberate, and this pins it.
./build/baseline_scan --vectors "$DATA_DIR/vectors.vset" \
  --queries "$DATA_DIR/queries.vset" --gt "$DATA_DIR/groundtruth.igt" \
  --ram-budget-mb 17592186044416 > "$WIDE_BUDGET_FILE" 2>&1 || {
  echo "FAIL: the exact baseline refused a budget it never converts to bytes"
  exit 1
}
grep -q "^budget.fits=1$" "$WIDE_BUDGET_FILE" || {
  echo "FAIL: the exact baseline did not fit a 2^44 MiB budget"
  exit 1
}
grep -q "^scan.mean_recall=1.000000$" "$WIDE_BUDGET_FILE" || {
  echo "FAIL: the exact baseline was wrong under a wide budget"
  exit 1
}
echo "the exact baseline keeps accepting a budget the disk tools refuse (2^44 MiB): ok"

echo "== Phase 1 acceptance: PASS =="
