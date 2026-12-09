#!/usr/bin/env bash
# Trainer acceptance (`make checktrain`):
#   1. build the tools,
#   2. generate a fixed-seed corpus (default seed 11, 20k x 128, 64 lists),
#   3. train the bundle twice and compare the bytes: SplitMix64 seeding and the
#      sequential FP32 arithmetic make a corpus and a seed produce one file,
#   4. read the bundle back through the shared loader (`baseline_scan --train`):
#      kind 0, five sections, shapes and subscripts in range,
#   5. re-derive its centroids from its own assignments (each exactly the
#      float64 mean of the rows it names) and its codes from its own
#      codebook (each the scans' sequential FP32 nearest entry, first on
#      ties), so the bundle is not a statistical claim. Nearest-ness is not
#      asserted for the stored pair: FP32 ties can move a row one rounding
#      away from its nearest centroid, which is why the oracle's schedule
#      also ends on a mean pass,
#   6. pack both the trainer's bundle and the oracle's bundle on the same
#      corpus and search: Recall@k at nprobe and at the ceiling, with the
#      absolute floors asserted for the default shape only (an overridden
#      shape keeps the oracle-relative bound, which both bundles share); the
#      whole acceptance is then re-run on a small overridden shape, so the
#      gate is a scripted case rather than a comment,
#   7. train a tie-heavy corpus (noise 0, 400 x 32 into 400 lists) where some
#      clusters stay empty, exercising the reseeding and the final pass's
#      keep-empty rule,
#   8. require the printed plan to bound the measured peak, refuse bad flags,
#      a shape against the corpus, an impossible budget and an unknown flag,
#      and accept any uint64 seed (`--seed 0`).
#   9. the 1M tier (when `data/phase3`'s oracle bundle exists): the same
#      acceptance at the shapes that bundle was trained for — two
#      byte-identical runs, the shared loader, the exact re-derivation, the
#      plan bound and the recall-parity gate — because a trainer that has only
#      seen 20,000 rows has not been tested by a 488 MB payload, by float64
#      sums over a million rows, or by Phase 3's own corpus.
#
# Environment:
#   DATA_DIR   output directory          (default build/tmp/train_check/data)
#   VECTORS, DIM, NLIST, M, KPQ, K, SEED   corpus shape (defaults
#                                          20000, 128, 64, 16, 256, 10, 11)
#   NPROBE     the one searched nprobe    (default 8)
#   BIG_TRAIN  the 1M tier: auto (default; on when its oracle bundle exists),
#              1 (required) or 0 (skipped)
#   BIG_DATA_DIR   the 1M corpus      (default data/phase3)
#   BIG_BUDGET_MB  its training budget (default 1024; the payload is 488 MB)
#   MAKE, PYTHON, JOBS                    as in phase1_check.sh
set -euo pipefail
SCRIPT_PATH="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/$(basename "${BASH_SOURCE[0]}")"
cd "$(dirname "${BASH_SOURCE[0]}")/.."

DATA_DIR="${DATA_DIR:-build/tmp/train_check/data}"
VECTORS="${VECTORS:-20000}"
DIM="${DIM:-128}"
NLIST="${NLIST:-64}"
M="${M:-16}"
KPQ="${KPQ:-256}"
K="${K:-10}"
SEED="${SEED:-11}"
NPROBE="${NPROBE:-8}"
BIG_TRAIN="${BIG_TRAIN:-auto}"
BIG_DATA_DIR="${BIG_DATA_DIR:-data/phase3}"
BIG_BUDGET_MB="${BIG_BUDGET_MB:-1024}"
MAKE_BIN="${MAKE:-make}"
PYTHON_BIN="${PYTHON:-python3}"
JOBS="${JOBS:-$(nproc 2>/dev/null || echo 4)}"

# Per-run like phase3_check.sh: a shared build/tmp means this run's cleanup
# deletes a concurrent run's directory.
TMP_DIR="${TMP_DIR:-build/tmp/train_check.$$}"
mkdir -p "$TMP_DIR"
ERROR_FILE="$TMP_DIR/rejection_message.txt"
cleanup() { rm -rf "$TMP_DIR"; }
trap cleanup EXIT

fail() {
  echo "FAIL: $*"
  exit 1
}

# The plan printed for these flags, an upper bound on the measured peak, and
# the compatibility gate: the absolute recall floors below belong to the
# default shape, since recall is a property of the data and the code width,
# not of the trainer.
if [ "$VECTORS" = 20000 ] && [ "$DIM" = 128 ] && [ "$NLIST" = 64 ] && [ "$M" = 16 ] &&
   [ "$KPQ" = 256 ] && [ "$SEED" = 11 ] && [ "$NPROBE" = 8 ]; then
  EXACT_FLOORS=1
else
  EXACT_FLOORS=0
fi

# One bundle's exact re-derivation: the centroids from its assignments, the
# codes from its codebook. The last argument is the occupancy the corpus must
# show: `all` (every cluster occupied — the default corpus), `some` (the
# tie-heavy corpus leaves one empty) or `any` (occupancy is not the trainer's
# contract, so only the means and the codes are asserted — the 1M tier).
check_bundle_exact() {
  local bundle="$1" vectors_path="$2" nlist="$3" m="$4" kpq="$5" dim="$6" occupancy="$7"
  "$PYTHON_BIN" - "$bundle" "$vectors_path" "$nlist" "$m" "$kpq" "$dim" "$occupancy" <<'PY'
import struct
import sys

import numpy as np

bundle_path, vectors_path, nlist, m, kpq, dim, occupancy = sys.argv[1:8]
nlist, m, kpq, dim = int(nlist), int(m), int(kpq), int(dim)
occupancy = occupancy.strip().lower()
assert occupancy in ("all", "some", "any"), occupancy

blob = open(bundle_path, "rb").read()
assert blob[:8] == b"IVFPQC01", blob[:8]
(version, header_bytes, page_bytes, section_count, file_bytes, table_offset,
 table_bytes, kind, reserved1, reserved2) = struct.unpack("<IIIIQQQIIQ", blob[8:64])
assert version == 1 and header_bytes == 4096 and page_bytes == 4096
assert kind == 0 and section_count == 5, (kind, section_count)
assert file_bytes == len(blob), (file_bytes, len(blob))
assert table_offset == 64 and table_bytes == section_count * 64, (table_offset, table_bytes)

sections = {}
for i in range(section_count):
    base = table_offset + i * 64
    name = blob[base:base + 24].split(b"\0", 1)[0].decode("ascii")
    sec_kind, flags, offset, size, rows, cols = struct.unpack("<IIQQQQ", blob[base + 24:base + 64])
    sections[name] = {"kind": sec_kind, "offset": offset, "bytes": size, "rows": rows, "cols": cols}
assert set(sections) == {"params", "centroids", "codebook", "assignments", "codes"}, set(sections)

params = blob[sections["params"]["offset"]:sections["params"]["offset"] +
              sections["params"]["bytes"]].decode("ascii")
for key, value in (("nlist", nlist), ("m", m), ("kpq", kpq), ("dim", dim),
                   ("dsub", dim // m)):
    assert f'"{key}": {value}' in params, (key, value, params)
assert '"trainer": "tools/index_train"' in params, params

vset = open(vectors_path, "rb").read()
assert vset[:8] == b"IVFPQVEC", vset[:8]
(vversion, vheader_bytes, ntotal, vdim, dtype, payload_bytes, payload_offset, metric,
 flags, vreserved) = struct.unpack("<IIQIIQQIIQ", vset[8:64])
assert ntotal > 0 and vdim == dim and dtype == 0 and metric == 0
assert payload_bytes == ntotal * vdim * 4 and len(vset) >= payload_offset + payload_bytes
vectors = np.frombuffer(vset, dtype="<f4", count=ntotal * vdim, offset=payload_offset).reshape(ntotal, vdim)

dsub = dim // m
centroids = np.frombuffer(blob, dtype="<f4", count=nlist * dim,
                          offset=sections["centroids"]["offset"]).reshape(nlist, dim)
codebook = np.frombuffer(blob, dtype="<f4", count=m * kpq * dsub,
                         offset=sections["codebook"]["offset"]).reshape(m, kpq, dsub)
assignments = np.frombuffer(blob, dtype="<u4", count=ntotal,
                            offset=sections["assignments"]["offset"])
codes = np.frombuffer(blob, dtype=np.uint8, count=ntotal * m,
                      offset=sections["codes"]["offset"]).reshape(ntotal, m)
assert sections["centroids"]["rows"] == nlist and sections["centroids"]["cols"] == dim
assert sections["codebook"]["rows"] == m * kpq and sections["codebook"]["cols"] == dsub
assert sections["assignments"]["rows"] == ntotal and sections["assignments"]["cols"] == 1
assert sections["codes"]["rows"] == ntotal and sections["codes"]["cols"] == m
assert np.all(assignments < nlist)
assert np.all(codes < kpq)


def exact_nearest(rows, table, chunk=2000):
    """The scans' rule: sequential FP32 cumsum of (x - c)^2, first on ties."""
    picked = np.empty(rows.shape[0], dtype=np.int64)
    for start in range(0, rows.shape[0], chunk):
        block = rows[start:start + chunk]
        d2 = np.cumsum((block[:, None, :] - table[None, :, :]) ** 2, axis=2, dtype=np.float32)
        picked[start:start + block.shape[0]] = np.argmin(d2[:, :, -1], axis=1)
    return picked


# 1. Every occupied centroid is the float32 mean of the rows its assignment
#    names: float64 column sums in ascending row order, then one division and
#    one cast, the exact inverse of the bundle's final mean pass.
counts = np.bincount(assignments, minlength=nlist)
occupied = counts > 0
means = np.empty((nlist, dim), dtype=np.float32)
for d in range(dim):
    sums = np.bincount(assignments, weights=vectors[:, d].astype(np.float64), minlength=nlist)
    means[occupied, d] = (sums[occupied] / counts[occupied]).astype(np.float32)
bad = np.flatnonzero(np.any(means[occupied] != centroids[occupied], axis=1))
assert bad.size == 0, (f"centroids are not the float64 means of their assignments: "
                       f"clusters {bad[:8]}")
if occupancy == "all":
    assert int(occupied.sum()) == nlist, (f"{nlist - int(occupied.sum())} clusters are empty "
                                          "on the default corpus")
elif occupancy == "some":
    assert int(occupied.sum()) < nlist, "the tie-heavy corpus left every cluster occupied"

# 2. Every code is its subspace's nearest codebook entry.
sub = vectors.reshape(ntotal, m, dsub)
for j in range(m):
    expected_codes = exact_nearest(sub[:, j, :], codebook[j])
    bad = np.flatnonzero(expected_codes != codes[:, j].astype(np.int64))
    assert bad.size == 0, f"codes[{j}] are not the sequential-FP32 nearest codebook entries: rows {bad[:8]}"

print(f"exact: {int(occupied.sum())} of {nlist} centroids are the float64 means of their "
      f"assigned rows, and {ntotal} x {m} codes are nearest to the "
      f"{m} x {kpq} x {dsub} codebook")
PY
}

# Two bundles from one corpus and one seed: the whole determinism claim.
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
assert digests[0] == digests[1], "two runs on the same corpus and seed differ"
print(f"deterministic: both runs wrote {digests[0]}")
PY
}

# The header-decided plan is an upper bound on the measured high-water page.
check_plan_bounds() {
  "$PYTHON_BIN" - "$1" <<'PY'
import sys

keys = {}
with open(sys.argv[1], "r", encoding="utf-8") as handle:
    for line in handle:
        if "=" in line:
            key, value = line.strip().split("=", 1)
            keys[key] = value
assert keys["budget.fits"] == "1", keys["budget.fits"]
planned = float(keys["budget.planned_working_set_mb"])
peak = float(keys["peak_rss_mb"])
assert peak <= planned, f"peak {peak} MB exceeds the planned working set {planned} MB"
print(f"plan: {planned:.2f} MB planned, {peak:.2f} MB measured peak ({keys['rss.peak_source']})")
PY
}

# The bundle read back through the shared loader every later phase uses.
check_loader() {
  local bundle="$1" vectors_path="$2" budget_mb="$3" out="$4"
  ./build/baseline_scan --train "$bundle" --vectors "$vectors_path" \
    --ram-budget-mb "$budget_mb" > "$out"
  grep -q "^train.kind=0$" "$out"
  grep -q "^train.sections=5$" "$out"
  grep -q "^validate.done=1$" "$out"
  grep -E "^train.(kind|sections|nlist|m|kpq|dsub)=" "$out"
}

# Pack the trainer's bundle and the oracle's on one corpus, search both, and
# assert the recall relation they share: the trainer's exhaustive ceiling
# within 0.05 of the oracle's. The absolute floors are the default shape's
# (recall is a property of the data and the code width), so any other shape —
# the nested gate and the 1M tier — passes 0.
check_recall() {
  local out_dir="$1" trainer_bundle="$2" oracle_bundle="$3" data_dir="$4"
  local nprobe="$5" nlist="$6" k="$7" floors="$8"
  mkdir -p "$out_dir"
  ./build/index_pack --train "$trainer_bundle" --out "$out_dir/index.ivfpq" > /dev/null
  ./build/index_pack --train "$oracle_bundle" --out "$out_dir/numpy.ivfpq" > /dev/null
  ./build/ivfpq_search --index "$out_dir/index.ivfpq" --queries "$data_dir/queries.vset" \
    --gt "$data_dir/groundtruth.igt" --nprobe "$nprobe" --k "$k" \
    > "$out_dir/search_nprobe.txt"
  ./build/ivfpq_search --index "$out_dir/index.ivfpq" --queries "$data_dir/queries.vset" \
    --gt "$data_dir/groundtruth.igt" --nprobe "$nlist" --k "$k" \
    > "$out_dir/search_ceiling.txt"
  ./build/ivfpq_search --index "$out_dir/numpy.ivfpq" --queries "$data_dir/queries.vset" \
    --gt "$data_dir/groundtruth.igt" --nprobe "$nlist" --k "$k" \
    > "$out_dir/search_numpy.txt"
  "$PYTHON_BIN" - "$out_dir/search_nprobe.txt" "$out_dir/search_ceiling.txt" \
    "$out_dir/search_numpy.txt" "$nprobe" "$floors" <<'PY'
import sys


def keys(path):
    out = {}
    with open(path, "r", encoding="utf-8") as handle:
        for line in handle:
            if "=" in line:
                key, value = line.strip().split("=", 1)
                out[key] = value
    return out


at_nprobe = keys(sys.argv[1])
at_ceiling = keys(sys.argv[2])
oracle = keys(sys.argv[3])
nprobe_value = sys.argv[4]
floors = sys.argv[5] == "1"
mean_nprobe = float(at_nprobe["search.mean_recall"])
mean_ceiling = float(at_ceiling["search.mean_recall"])
mean_oracle = float(oracle["search.mean_recall"])
if floors:
    assert mean_nprobe >= 0.42, f"mean recall at nprobe {nprobe_value} {mean_nprobe} < 0.42"
    assert mean_ceiling >= 0.52, f"mean recall at the ceiling {mean_ceiling} < 0.52"
assert mean_ceiling >= mean_oracle - 0.05, (
    f"the trainer's ceiling {mean_ceiling} is behind the numpy trainer's {mean_oracle} by more than 0.05")
print(f"recall: nprobe {nprobe_value} = {mean_nprobe:.6f}, ceiling = {mean_ceiling:.6f}, "
      f"numpy = {mean_oracle:.6f}, absolute floors: {floors}")
PY
}

echo "== build =="
"$MAKE_BIN" -j"$JOBS" all > /dev/null

echo "== generate ($VECTORS x $DIM, nlist=$NLIST m=$M kpq=$KPQ, seed=$SEED) =="
"$PYTHON_BIN" scripts/gen_data.py --out "$DATA_DIR" --vectors "$VECTORS" --dim "$DIM" \
  --queries 200 --nlist "$NLIST" --m "$M" --kpq "$KPQ" --k "$K" --seed "$SEED" \
  --quiet --force

echo "== train twice and compare the bundles byte for byte =="
./build/index_train --vectors "$DATA_DIR/vectors.vset" --out "$TMP_DIR/a.ivfpq" \
  --nlist "$NLIST" --m "$M" --kpq "$KPQ" --seed "$SEED" > "$TMP_DIR/a.txt"
./build/index_train --vectors "$DATA_DIR/vectors.vset" --out "$TMP_DIR/b.ivfpq" \
  --nlist "$NLIST" --m "$M" --kpq "$KPQ" --seed "$SEED" > "$TMP_DIR/b.txt"
check_same_bytes "$TMP_DIR/a.ivfpq" "$TMP_DIR/b.ivfpq"

echo "== the printed plan bounds the measured peak =="
check_plan_bounds "$TMP_DIR/a.txt"

echo "== the shared loader validates the bundle back =="
check_loader "$TMP_DIR/a.ivfpq" "$DATA_DIR/vectors.vset" 256 "$TMP_DIR/validate.txt"

echo "== re-derive the centroids and codes from the bundle's own tables =="
check_bundle_exact "$TMP_DIR/a.ivfpq" "$DATA_DIR/vectors.vset" "$NLIST" "$M" "$KPQ" "$DIM" all

echo "== pack and search (nprobe=$NPROBE, ceiling=$NLIST) =="
check_recall "$TMP_DIR/search" "$TMP_DIR/a.ivfpq" "$DATA_DIR/train.ivfpq" "$DATA_DIR" \
  "$NPROBE" "$NLIST" "$K" "$EXACT_FLOORS"

echo "== any uint64 seed is accepted, --seed 0 included =="
./build/index_train --vectors "$DATA_DIR/vectors.vset" --out "$TMP_DIR/seed0.ivfpq" \
  --nlist "$NLIST" --m "$M" --kpq "$KPQ" --seed 0 > "$TMP_DIR/seed0.txt"
grep -q "^budget.fits=1$" "$TMP_DIR/seed0.txt"
grep -q "^train.ivf_passes=" "$TMP_DIR/seed0.txt"

echo "== a tie-heavy corpus exercises the empty-cluster path =="
TIES_DIR="$TMP_DIR/ties"
"$PYTHON_BIN" scripts/gen_data.py --out "$TIES_DIR" --vectors 400 --dim 32 --queries 20 \
  --nlist 400 --m 4 --kpq 8 --k 5 --seed 3 --noise 0 --quiet --force
./build/index_train --vectors "$TIES_DIR/vectors.vset" --out "$TMP_DIR/ties.ivfpq" \
  --nlist 400 --m 4 --kpq 8 --seed 3 > "$TMP_DIR/ties.txt"
grep -q "^budget.fits=1$" "$TMP_DIR/ties.txt"
check_loader "$TMP_DIR/ties.ivfpq" "$TIES_DIR/vectors.vset" 256 "$TMP_DIR/ties_validate.txt"
check_bundle_exact "$TMP_DIR/ties.ivfpq" "$TIES_DIR/vectors.vset" 400 4 8 32 some

echo "== bad flags, shapes and budgets are refused =="
check_rejected() {
  local needle="$1"
  shift
  if ./build/index_train "$@" > /dev/null 2> "$ERROR_FILE"; then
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
check_rejected "--vectors and --out are required" \
  --vectors "$DATA_DIR/vectors.vset"
check_rejected "--nlist must be in 1..65536" \
  --vectors "$DATA_DIR/vectors.vset" --out "$TMP_DIR/x.ivfpq" --nlist 0
check_rejected "--kpq must be in 1..256" \
  --vectors "$DATA_DIR/vectors.vset" --out "$TMP_DIR/x.ivfpq" --kpq 257
check_rejected "--iterations must be in 1..10000" \
  --vectors "$DATA_DIR/vectors.vset" --out "$TMP_DIR/x.ivfpq" --iterations 0
check_rejected "--pq-iterations must be in 1..10000" \
  --vectors "$DATA_DIR/vectors.vset" --out "$TMP_DIR/x.ivfpq" --pq-iterations 10001
check_rejected "--seed needs an unsigned integer" \
  --vectors "$DATA_DIR/vectors.vset" --out "$TMP_DIR/x.ivfpq" --seed -1
check_rejected "unknown flag '--nope'" \
  --vectors "$DATA_DIR/vectors.vset" --out "$TMP_DIR/x.ivfpq" --nope
check_rejected "--ram-budget-mb must be >= 1" \
  --vectors "$DATA_DIR/vectors.vset" --out "$TMP_DIR/x.ivfpq" --ram-budget-mb 0
check_rejected "--nlist $((VECTORS + 1)) exceeds the corpus size" \
  --vectors "$DATA_DIR/vectors.vset" --out "$TMP_DIR/x.ivfpq" --nlist "$((VECTORS + 1))"
check_rejected "does not divide the corpus dim" \
  --vectors "$DATA_DIR/vectors.vset" --out "$TMP_DIR/x.ivfpq" --m 5
check_rejected "training needs" \
  --vectors "$DATA_DIR/vectors.vset" --out "$TMP_DIR/x.ivfpq" --ram-budget-mb 1

# Only the default run re-runs the acceptance: the nested run has the gate
# cleared, so it stops here instead of recursing.
if [ "$EXACT_FLOORS" = 1 ]; then
  echo "== an overridden shape keeps only the oracle-relative floor =="
  # The nested run's own log is inside this run's TMP_DIR, so a failure must
  # print it before the trap deletes it; otherwise the most nested path is
  # the one with no diagnosis.
  if ! VECTORS=400 DIM=32 NLIST=4 M=4 KPQ=8 K=5 SEED=3 NPROBE=4 BIG_TRAIN=0 \
      DATA_DIR="$TMP_DIR/gate/data" TMP_DIR="$TMP_DIR/gate" \
      bash "$SCRIPT_PATH" > "$TMP_DIR/gate.txt" 2>&1; then
    echo "FAIL: the overridden shape's acceptance failed"
    cat "$TMP_DIR/gate.txt"
    exit 1
  fi
  grep -q "absolute floors: False" "$TMP_DIR/gate.txt"
  grep -q "== trainer acceptance passed ==" "$TMP_DIR/gate.txt"
  echo "gate: an overridden shape ran with the oracle-relative floor only"
fi

# The 1M tier. The 20k corpus proves the contract at a size every number can be
# recomputed in a second; it cannot prove the trainer's budget arithmetic at
# 488 MB of payload or its float64 sums over a million rows. This tier runs the
# same acceptance on the corpus Phase 3 searches, at the shapes its oracle
# bundle was trained for, so both trainers are measured on one corpus and one
# code width. Like phase3_check.sh's 1M tier it is on only when its data exists,
# because it trains a million rows twice and takes tens of minutes.
RUN_BIG=0
case "$BIG_TRAIN" in
  1) RUN_BIG=1 ;;
  0) RUN_BIG=0 ;;
  auto)
    if [ -f "$BIG_DATA_DIR/train.ivfpq" ]; then RUN_BIG=1; fi
    ;;
  *)
    fail "BIG_TRAIN must be auto, 1 or 0 (got '$BIG_TRAIN')"
    ;;
esac

if [ "$RUN_BIG" = 1 ]; then
  echo "== the 1M tier: the same acceptance on $BIG_DATA_DIR =="
  [ -f "$BIG_DATA_DIR/vectors.vset" ] || fail "$BIG_DATA_DIR/vectors.vset is missing"
  [ -f "$BIG_DATA_DIR/train.ivfpq" ] || fail "$BIG_DATA_DIR/train.ivfpq is missing"
  # The oracle bundle's own shapes, read from its params section: the tier
  # compares two trainers, so it must not guess the shape it compares on.
  BIG_SHAPES=$("$PYTHON_BIN" - "$BIG_DATA_DIR/train.ivfpq" <<'PY'
import json
import struct
import sys

blob = open(sys.argv[1], "rb").read(8192)
assert blob[:8] == b"IVFPQC01", blob[:8]
(version, header_bytes, page_bytes, section_count, file_bytes, table_offset,
 table_bytes, kind, reserved1, reserved2) = struct.unpack("<IIIIQQQIIQ", blob[8:64])
assert kind == 0 and section_count == 5, (kind, section_count)
assert table_offset == 64 and table_bytes == section_count * 64
params = None
for i in range(section_count):
    base = table_offset + i * 64
    name = blob[base:base + 24].split(b"\0", 1)[0].decode("ascii")
    sec_kind, flags, offset, size, rows, cols = struct.unpack("<IIQQQQ", blob[base + 24:base + 64])
    if name == "params":
        params = blob[offset:offset + size].decode("ascii")
assert params is not None, "the oracle bundle has no params section"
parsed = json.loads(params)
print(parsed["nlist"], parsed["m"], parsed["kpq"], parsed["dim"])
PY
)
  read -r BIG_NLIST BIG_M BIG_KPQ BIG_DIM <<< "$BIG_SHAPES"
  echo "oracle shapes: nlist=$BIG_NLIST m=$BIG_M kpq=$BIG_KPQ dim=$BIG_DIM;" \
       "training seed=$SEED budget=${BIG_BUDGET_MB} MB"
  BIG_DIR="$TMP_DIR/big"
  mkdir -p "$BIG_DIR"
  echo "training the 1M corpus twice (tens of minutes per run) ..."
  ./build/index_train --vectors "$BIG_DATA_DIR/vectors.vset" --out "$BIG_DIR/a.ivfpq" \
    --nlist "$BIG_NLIST" --m "$BIG_M" --kpq "$BIG_KPQ" --seed "$SEED" \
    --ram-budget-mb "$BIG_BUDGET_MB" > "$BIG_DIR/a.txt"
  ./build/index_train --vectors "$BIG_DATA_DIR/vectors.vset" --out "$BIG_DIR/b.ivfpq" \
    --nlist "$BIG_NLIST" --m "$BIG_M" --kpq "$BIG_KPQ" --seed "$SEED" \
    --ram-budget-mb "$BIG_BUDGET_MB" > "$BIG_DIR/b.txt"
  check_same_bytes "$BIG_DIR/a.ivfpq" "$BIG_DIR/b.ivfpq"
  check_plan_bounds "$BIG_DIR/a.txt"
  grep -E "^train.(file_bytes|ntotal|ivf_passes|pq_passes|ivf_objective|pq_objective|train_ms)=" \
    "$BIG_DIR/a.txt"
  check_loader "$BIG_DIR/a.ivfpq" "$BIG_DATA_DIR/vectors.vset" "$BIG_BUDGET_MB" \
    "$BIG_DIR/validate.txt"
  echo "== re-derive the 1M bundle's centroids and codes from its own tables =="
  check_bundle_exact "$BIG_DIR/a.ivfpq" "$BIG_DATA_DIR/vectors.vset" "$BIG_NLIST" "$BIG_M" \
    "$BIG_KPQ" "$BIG_DIM" any
  echo "== pack and search the 1M bundle (nprobe=$NPROBE, ceiling=$BIG_NLIST) =="
  check_recall "$BIG_DIR/search" "$BIG_DIR/a.ivfpq" "$BIG_DATA_DIR/train.ivfpq" \
    "$BIG_DATA_DIR" "$NPROBE" "$BIG_NLIST" "$K" 0
else
  echo "== the 1M tier is skipped (BIG_TRAIN=0 or no $BIG_DATA_DIR/train.ivfpq) =="
fi

echo "== trainer acceptance passed =="
