#!/usr/bin/env python3
"""Convert a VIBE HDF5 embedding dataset into the engine's Phase 1 files.

VIBE (https://github.com/vector-index-bench/vibe) publishes precomputed
embeddings for real corpora. This script reads one of its HDF5 files and writes
into --out:

  vectors.vset      the corpus rows, in file order (id == row)
  queries.vset      the first --queries rows of `test`, in file order
  groundtruth.igt   exact Top-k by squared L2, computed here
  manifest.json     shapes, sha256s, the source file and the timings

The two `.vset` files and the `.igt` file are written by `gen_data`, the one
Python owner of those formats. The ground truth uses `gen_data.exact_topk`
with a row chunk, so a corpus larger than RAM is scanned without a full
`vectors - query` array; every distance is still the sequential FP32
`cumsum(...)[-1]` over the dimension, the arithmetic the C++ scan uses, which
is why `baseline_scan` reports a zero distance error on this data too.

VIBE's `normalized` datasets store unit-length rows, so squared-L2 ranking is
cosine ranking; the `.vset` normalized flag is set from the measured row norms,
not from the file name. h5py is a data-preparation dependency only: the engine
never links Python.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time

import h5py
import numpy as np

import gen_data


def fail(message: str) -> "NoReturn":
    print(f"error: {message}", file=sys.stderr)
    raise SystemExit(2)


def parse_args(argv):
    parser = argparse.ArgumentParser(
        description="Convert a VIBE HDF5 embedding dataset to .vset/.igt files."
    )
    parser.add_argument("--hdf5", required=True, help="VIBE .hdf5 file (train/test)")
    parser.add_argument("--out", required=True, help="output directory")
    parser.add_argument("--queries", type=int, default=200,
                        help="test rows to use as queries (default 200)")
    parser.add_argument("--k", type=int, default=10, help="ground-truth depth (default 10)")
    parser.add_argument("--row-chunk", type=int, default=32768,
                        help="corpus rows per distance block (default 32768)")
    parser.add_argument("--force", action="store_true", help="overwrite existing outputs")
    args = parser.parse_args(argv)
    if not 1 <= args.k <= 64:
        parser.error("--k must be in 1..64")
    if args.queries < 1:
        parser.error("--queries must be >= 1")
    if args.row_chunk < 1:
        parser.error("--row-chunk must be >= 1")
    return args


def check_rows(rows: np.ndarray, chunk: int = 65536):
    """Return (all finite, max |row norm - 1|) without a second full copy."""
    finite = True
    worst = 0.0
    for start in range(0, rows.shape[0], chunk):
        block = rows[start:start + chunk]
        if not np.isfinite(block).all():
            finite = False
        norms = np.sqrt(np.sum(block.astype(np.float64) * block, axis=1))
        worst = max(worst, float(np.max(np.abs(norms - 1.0))))
    return finite, worst


def main(argv) -> int:
    args = parse_args(argv)
    started = time.perf_counter()
    timings = {}
    out_dir = args.out
    os.makedirs(out_dir, exist_ok=True)
    outputs = ["vectors.vset", "queries.vset", "groundtruth.igt", "manifest.json"]
    if not args.force:
        existing = [name for name in outputs if os.path.exists(os.path.join(out_dir, name))]
        if existing:
            fail(f"{out_dir} already contains {', '.join(existing)}; pass --force")

    try:
        source = h5py.File(args.hdf5, "r")
    except OSError as exc:
        fail(f"'{args.hdf5}': {exc.strerror or exc}")
    with source:
        for key in ("train", "test"):
            if key not in source:
                fail(f"'{args.hdf5}' has no '{key}' dataset")
        train = source["train"][:]
        test = source["test"][:]
        attrs = {str(key): source.attrs[key] for key in source.attrs}
        neighbors = source["neighbors"][:] if "neighbors" in source else None

    if train.dtype != np.float32 or test.dtype != np.float32:
        fail(f"expected float32 train/test, got {train.dtype}/{test.dtype}")
    if train.ndim != 2 or test.ndim != 2:
        fail("expected 2-D train/test datasets")
    ntotal, dim = train.shape
    if dim == 0:
        fail(f"'{args.hdf5}': train has zero dimensions")
    if not 1 <= ntotal < (1 << 32):
        fail(f"'{args.hdf5}': {ntotal} rows is outside 1..2^32-1 (ids are uint32)")
    if test.shape[1] != dim:
        fail(f"train dim {dim} != test dim {test.shape[1]}")
    declared = int(attrs.get("dimension", dim))
    if declared != dim:
        fail(f"the file's dimension attribute is {declared}, train is {dim}")
    if args.queries > test.shape[0]:
        fail(f"--queries {args.queries} exceeds the {test.shape[0]} test rows")
    if args.k > ntotal:
        fail(f"--k {args.k} exceeds the {ntotal} corpus rows")

    queries = np.ascontiguousarray(test[:args.queries], dtype=np.float32)
    del test
    distance_attr = attrs.get("distance", "")
    if isinstance(distance_attr, bytes):
        distance_attr = distance_attr.decode("ascii", "replace")
    print(f"source: {args.hdf5}")
    print(f"shape: {ntotal} x {dim} float32, {queries.shape[0]} queries, "
          f"distance={distance_attr!r}")

    stage = time.perf_counter()
    train_finite, train_norm_error = check_rows(train)
    query_finite, query_norm_error = check_rows(queries)
    timings["check_s"] = time.perf_counter() - stage
    if not train_finite or not query_finite:
        fail("the file has a non-finite value")
    normalized = train_norm_error <= 1e-5 and query_norm_error <= 1e-5
    print(f"norms: max |norm-1| = {train_norm_error:.3g} (train), "
          f"{query_norm_error:.3g} (queries); normalized={normalized}")

    stage = time.perf_counter()
    vectors_path = os.path.join(out_dir, "vectors.vset")
    queries_path = os.path.join(out_dir, "queries.vset")
    gt_path = os.path.join(out_dir, "groundtruth.igt")
    gen_data.write_vector_set(vectors_path, train, normalized)
    gen_data.write_vector_set(queries_path, queries, normalized)
    timings["write_sets_s"] = time.perf_counter() - stage
    del train

    stage = time.perf_counter()
    print(f"ground truth: exact Top-{args.k} for {queries.shape[0]} queries x "
          f"{ntotal} rows (row chunk {args.row_chunk}) ...")
    sys.stdout.flush()
    vectors = np.memmap(vectors_path, dtype="<f4", mode="r", offset=64,
                        shape=(ntotal, dim))
    gt_ids, gt_dists = gen_data.exact_topk(vectors, queries, args.k,
                                           row_chunk=args.row_chunk)
    del vectors
    timings["groundtruth_s"] = time.perf_counter() - stage
    gen_data.write_ground_truth(gt_path, gt_ids, gt_dists, dim)
    ordered = np.all((gt_dists[:, 1:] > gt_dists[:, :-1]) |
                     ((gt_dists[:, 1:] == gt_dists[:, :-1]) &
                      (gt_ids[:, 1:] > gt_ids[:, :-1])))
    if not ordered:
        fail("ground truth is not ordered by (dist2, id)")

    overlap = None
    if neighbors is not None and neighbors.shape[0] >= queries.shape[0]:
        depth = min(args.k, neighbors.shape[1])
        hits = sum(int(np.isin(neighbors[qi, :depth], gt_ids[qi]).sum())
                   for qi in range(queries.shape[0]))
        overlap = hits / (queries.shape[0] * depth)
        print(f"cross-check: {overlap:.4f} of VIBE's own Top-{depth} ids are ours "
              f"(their metric is cosine, ours squared L2)")

    source_bytes = os.path.getsize(args.hdf5)
    files = {}
    for path in (vectors_path, queries_path, gt_path):
        files[os.path.basename(path)] = {
            "bytes": os.path.getsize(path),
            "sha256": gen_data.sha256_file(path),
        }
    manifest = {
        "format_version": gen_data.FORMAT_VERSION,
        "generator": "scripts/import_vibe.py",
        "dataset": os.path.splitext(os.path.basename(args.hdf5))[0],
        "metric": "l2_squared",
        "dim": dim,
        "vectors": ntotal,
        "queries": int(queries.shape[0]),
        "k": args.k,
        "normalized": bool(normalized),
        "normalized_max_error": {
            "train": train_norm_error,
            "queries": query_norm_error,
        },
        "groundtruth": {
            "arithmetic": "sequential FP32 cumsum over the dimension, as the C++ scan",
            "row_chunk": args.row_chunk,
        },
        "vibe": {
            "distance": distance_attr,
            "neighbors_overlap_at_k": overlap,
        },
        "source": {
            "file": os.path.basename(args.hdf5),
            "bytes": source_bytes,
            "sha256": gen_data.sha256_file(args.hdf5),
        },
        "files": files,
        "timing_seconds": {key: round(value, 3) for key, value in timings.items()},
        "python": sys.version.split()[0],
        "numpy": np.__version__,
        "h5py": h5py.__version__,
    }
    timings["total_s"] = time.perf_counter() - started
    manifest["timing_seconds"]["total_s"] = round(timings["total_s"], 3)
    manifest_path = os.path.join(out_dir, "manifest.json")
    with open(manifest_path, "w", encoding="utf-8") as handle:
        json.dump(manifest, handle, indent=2)
        handle.write("\n")

    print(f"wrote {out_dir}:")
    for name in outputs:
        path = os.path.join(out_dir, name)
        print(f"  {name:>16}  {os.path.getsize(path):>12,} bytes")
    print(f"total {timings['total_s']:.1f} s")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
