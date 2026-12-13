#!/usr/bin/env python3
"""Phase 1 oracle generator for disk-ivfpq.

Writes into --out:

  vectors.vset      clustered FP32 corpus           (IVFPQVEC)
  queries.vset      queries from the same process  (IVFPQVEC)
  groundtruth.igt   exact Top-k by squared L2       (IVFPQGT1)
  train.ivfpq       IVF centroids + PQ codebook + assignments + PQ codes
  manifest.json     parameters, sizes, sha256

Only numpy is used. The output is deterministic for a given --seed: the k-means
initialisation, the synthetic clusters and the query draws all come from the same
seeded generator, and empty k-means clusters are reseeded deterministically.

Ground-truth distances are accumulated in the same order and precision as the
C++ reference scan (`acc += (v - q)^2` in FP32, sequential over the dimension)
so that ties break identically and the exact baseline matches bit for bit.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import struct
import sys
import time
from collections import namedtuple

import numpy as np

PAGE = 4096
FORMAT_VERSION = 1

VEC_MAGIC = b"IVFPQVEC"
GT_MAGIC = b"IVFPQGT1"
CONTAINER_MAGIC = b"IVFPQC01"

SECTION_FP32_MATRIX = 1
SECTION_U8_MATRIX = 2
SECTION_U32_VECTOR = 3
SECTION_TEXT = 5

CONTAINER_TRAIN_BUNDLE = 0

VEC_HEADER = struct.Struct("<8sIIQIIQQIIQ")
GT_HEADER = struct.Struct("<8sIIQIIQQIIQ")
CONTAINER_HEADER = struct.Struct("<8sIIIIQQQIIQ")
SECTION_DESC = struct.Struct("<24sIIQQQQ")

for _name, _struct, _expected in (
    ("vectors", VEC_HEADER, 64),
    ("ground truth", GT_HEADER, 64),
    ("container", CONTAINER_HEADER, 64),
    ("section", SECTION_DESC, 64),
):
    assert _struct.size == _expected, f"{_name} header must be {_expected} bytes"


# ---------------------------------------------------------------------------
# Binary writers
# ---------------------------------------------------------------------------
def align_up(value: int, alignment: int = PAGE) -> int:
    return (value + alignment - 1) // alignment * alignment


def sha256_file(path: str) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def write_vector_set(path: str, vectors: np.ndarray, normalized: bool) -> int:
    n, d = vectors.shape
    payload = np.ascontiguousarray(vectors, dtype="<f4").tobytes()
    header = VEC_HEADER.pack(
        VEC_MAGIC,
        FORMAT_VERSION,
        64,
        n,
        d,
        0,
        len(payload),
        64,
        0,
        1 if normalized else 0,
        0,
    )
    with open(path, "wb") as handle:
        handle.write(header)
        handle.write(payload)
    return len(payload)


def write_ground_truth(path: str, ids: np.ndarray, dists: np.ndarray, dim: int) -> int:
    nq, k = ids.shape
    records = np.empty(nq * k, dtype=np.dtype([("id", "<u4"), ("dist2", "<f4")]))
    records["id"] = np.ascontiguousarray(ids, dtype=np.uint32).reshape(-1)
    records["dist2"] = np.ascontiguousarray(dists, dtype=np.float32).reshape(-1)
    assert records.dtype.itemsize == 8
    payload = records.tobytes()
    header = GT_HEADER.pack(GT_MAGIC, FORMAT_VERSION, 64, nq, dim, k, len(payload), 64, 0, 0, 0)
    with open(path, "wb") as handle:
        handle.write(header)
        handle.write(payload)
    return len(payload)


SectionEntry = namedtuple("SectionEntry", "name kind rows cols payload offset")


def write_container(path: str, kind: int, sections) -> int:
    """sections: (name, section kind, rows, cols, payload bytes) tuples."""
    entries = []
    cursor = PAGE
    for name, section_kind, rows, cols, payload in sections:
        entries.append(SectionEntry(name, section_kind, rows, cols, payload, align_up(cursor)))
        cursor = entries[-1].offset + len(payload)
    file_bytes = cursor
    header = CONTAINER_HEADER.pack(
        CONTAINER_MAGIC,
        FORMAT_VERSION,
        PAGE,
        PAGE,
        len(entries),
        file_bytes,
        64,
        len(entries) * SECTION_DESC.size,
        kind,
        0,
        0,
    )
    with open(path, "wb") as handle:
        handle.write(header)
        for entry in entries:
            handle.write(
                SECTION_DESC.pack(
                    entry.name.encode("ascii"),
                    entry.kind,
                    0,
                    entry.offset,
                    len(entry.payload),
                    entry.rows,
                    entry.cols,
                )
            )
        for entry in entries:
            handle.seek(entry.offset)
            handle.write(entry.payload)
        handle.truncate(file_bytes)
    return file_bytes


# ---------------------------------------------------------------------------
# Synthetic data
# ---------------------------------------------------------------------------
def generate_corpus(
    rng, count, dim, centers, noise, normalize, intrinsic_dim, chunk=16384
):
    """Clustered rows whose intra-cluster scatter lives in `intrinsic_dim` dims.

    Each row is `center + noise * A @ z / sqrt(intrinsic_dim)` with `z` standard
    normal and the columns of `A` (dim x intrinsic_dim) having unit norm, so the
    scatter around the centroid has norm ~ `noise`. Real embedding corpora have
    much lower intrinsic dimension than their nominal one (that is why PQ works
    at all); isotropic Gaussian noise at `dim` would make any 1-byte-per-subspace
    quantiser look broken.
    """
    out = np.empty((count, dim), dtype=np.float32)
    n_centers = centers.shape[0]
    rank = min(intrinsic_dim, dim)
    mixing = rng.standard_normal((dim, rank), dtype=np.float32)
    mixing /= np.maximum(np.linalg.norm(mixing, axis=0, keepdims=True), np.float32(1e-12))
    mixing_t = np.ascontiguousarray(mixing.T)
    scale = np.float32(noise / np.sqrt(np.float32(rank)))
    for start in range(0, count, chunk):
        stop = min(count, start + chunk)
        picks = rng.integers(0, n_centers, size=stop - start)
        latent = rng.standard_normal((stop - start, rank), dtype=np.float32)
        out[start:stop] = centers[picks] + scale * (latent @ mixing_t)
    if normalize:
        norms = np.linalg.norm(out, axis=1, keepdims=True)
        np.divide(out, np.maximum(norms, np.float32(1e-12)), out=out)
    return out


# ---------------------------------------------------------------------------
# k-means (L2), deterministic for a given seed
# ---------------------------------------------------------------------------
def assign_rows(x, x_sq, centers, centers_transposed, chunk=8192):
    n = x.shape[0]
    labels = np.empty(n, dtype=np.int32)
    min_d2 = np.empty(n, dtype=np.float32)
    centers_sq = (centers * centers).sum(1, dtype=np.float32)
    for start in range(0, n, chunk):
        stop = min(n, start + chunk)
        dots = x[start:stop] @ centers_transposed
        d2 = x_sq[start:stop, None] - np.float32(2.0) * dots + centers_sq[None, :]
        np.maximum(d2, np.float32(0.0), out=d2)
        best = d2.argmin(1)
        labels[start:stop] = best
        min_d2[start:stop] = d2[np.arange(stop - start), best]
    return labels, min_d2


def kmeans_pp(x, x_sq, k, rng):
    n, d = x.shape
    centers = np.empty((k, d), dtype=np.float32)
    centers[0] = x[int(rng.integers(0, n))]
    d2 = x_sq - np.float32(2.0) * (x @ centers[0]) + np.float32(float(centers[0] @ centers[0]))
    np.maximum(d2, np.float32(0.0), out=d2)
    for j in range(1, k):
        total = float(d2.sum(dtype=np.float64))
        if not np.isfinite(total) or total <= 0.0:
            centers[j] = x[int(rng.integers(0, n))]
            continue
        cumulative = np.cumsum(d2, dtype=np.float64)
        target = rng.random() * float(cumulative[-1])
        pick = int(np.searchsorted(cumulative, target))
        centers[j] = x[min(pick, n - 1)]
        dc = x_sq - np.float32(2.0) * (x @ centers[j]) + np.float32(float(centers[j] @ centers[j]))
        np.maximum(dc, np.float32(0.0), out=dc)
        np.minimum(d2, dc, out=d2)
    return centers


def cluster_sums(x, labels, k):
    """Per-cluster sums, one bincount per dimension.

    `np.add.reduceat` cannot describe an empty cluster: a repeated start makes it
    sum a single row, and a start equal to `len(x)` is an out-of-bounds index.
    Bincount over the labels has neither problem and is exact for every cluster.
    """
    sums = np.empty((k, x.shape[1]), dtype=np.float64)
    for j in range(x.shape[1]):
        sums[:, j] = np.bincount(labels, weights=x[:, j], minlength=k)
    return sums


def kmeans(x, x_sq, k, iterations, seed, label, quiet):
    rng = np.random.default_rng(seed)
    centers = kmeans_pp(x, x_sq, k, rng)
    labels = None
    objective = 0.0
    empty_count = 0
    for iteration in range(iterations):
        centers_t = np.ascontiguousarray(centers.T)
        new_labels, min_d2 = assign_rows(x, x_sq, centers, centers_t)
        objective = float(min_d2.mean())
        counts = np.bincount(new_labels, minlength=k).astype(np.int64)
        sums = cluster_sums(x, new_labels, k)
        valid = counts > 0
        updated = centers.copy()
        updated[valid] = (sums[valid] / counts[valid, None]).astype(np.float32)
        empties = np.flatnonzero(~valid)
        empty_count = int(empties.size)
        if empty_count:
            farthest = np.argsort(-min_d2, kind="stable")[:empty_count]
            updated[empties] = x[farthest]
        changed = -1 if labels is None else int(np.count_nonzero(new_labels != labels))
        moved = int(np.count_nonzero(np.any(updated != centers, axis=1)))
        centers = updated
        labels = new_labels
        if not quiet:
            print(
                f"  [{label}] it={iteration + 1} changed={changed} moved={moved} "
                f"objective={objective:.6f} empty={empty_count}"
            )
        if changed == 0 and moved == 0:
            break
    # One final assignment and update, so every non-empty centroid is the mean
    # of the rows it owns even when the iteration cap was hit. The IVF
    # centroids, the assignments and the PQ codebook all come from this state.
    centers_t = np.ascontiguousarray(centers.T)
    labels, min_d2 = assign_rows(x, x_sq, centers, centers_t)
    counts = np.bincount(labels, minlength=k).astype(np.int64)
    sums = cluster_sums(x, labels, k)
    valid = counts > 0
    consistent = centers.copy()
    consistent[valid] = (sums[valid] / counts[valid, None]).astype(np.float32)
    return consistent, labels, float(min_d2.mean())


def encode_codes(x, codebook):
    n = x.shape[0]
    m, _kpq, dsub = codebook.shape
    codes = np.empty((n, m), dtype=np.uint8)
    for j in range(m):
        sub = np.ascontiguousarray(x[:, j * dsub : (j + 1) * dsub])
        centers = np.ascontiguousarray(codebook[j])
        sub_sq = (sub * sub).sum(1, dtype=np.float32)
        labels, _ = assign_rows(sub, sub_sq, centers, np.ascontiguousarray(centers.T))
        codes[:, j] = labels.astype(np.uint8)
    return codes


# ---------------------------------------------------------------------------
# Exact ground truth
# ---------------------------------------------------------------------------
def exact_topk(vectors, queries, k, row_chunk=None):
    """Exact Top-k by squared L2, in the scan's arithmetic.

    `row_chunk` bounds the corpus block held per distance computation, so a
    corpus larger than RAM can be scanned without a full `vectors - query`
    array. Chunking over rows does not change a row's sum: every distance is
    still `cumsum(...)[-1]` over the dimension, in FP32 and in order. The
    per-chunk top-k is sufficient for the global one, and the chunks are
    concatenated in ascending id order, so the final stable argsort keeps
    exactly the global `(dist2, id)` order. The default (None) is one block,
    the Phase 1 path.
    """
    nq = queries.shape[0]
    n = vectors.shape[0]
    if row_chunk is None or row_chunk <= 0:
        row_chunk = n
    ids = np.empty((nq, k), dtype=np.uint32)
    dists = np.empty((nq, k), dtype=np.float32)
    for qi in range(nq):
        query = queries[qi]
        candidate_ids = []
        candidate_dists = []
        for start in range(0, n, row_chunk):
            stop = min(n, start + row_chunk)
            diff = vectors[start:stop] - query
            squares = diff * diff
            # cumsum is sequential per row, matching the C++ `acc += diff * diff`.
            d2 = np.cumsum(squares, axis=1, dtype=np.float32)[:, -1]
            del diff, squares
            # Stable argsort keeps index order among equal distances, i.e.
            # exactly the (dist2, id) order the C++ top-k keeps.
            order = np.argsort(d2, kind="stable")[:k]
            candidate_ids.append((order + start).astype(np.uint32))
            candidate_dists.append(d2[order])
        chunk_ids = np.concatenate(candidate_ids)
        chunk_dists = np.concatenate(candidate_dists)
        # The chunks arrive in ascending id order, so this one stable sort is
        # the global (dist2, id) order. argpartition would pick an arbitrary
        # subset when the k-th distance ties.
        order = np.argsort(chunk_dists, kind="stable")[:k]
        ids[qi] = chunk_ids[order]
        dists[qi] = chunk_dists[order]
    return ids, dists


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def parse_args(argv):
    parser = argparse.ArgumentParser(
        description="Generate the Phase 1 FP32 corpus, exact ground truth and IVF-PQ training set."
    )
    parser.add_argument("--out", required=True, help="output directory")
    parser.add_argument("--vectors", type=int, default=100000, help="corpus size (default 100000)")
    parser.add_argument("--dim", type=int, default=128, help="vector dimension (default 128)")
    parser.add_argument("--queries", type=int, default=200, help="query count (default 200)")
    parser.add_argument("--k", type=int, default=10, help="ground-truth depth (default 10)")
    parser.add_argument("--nlist", type=int, default=256, help="IVF clusters (default 256)")
    parser.add_argument("--m", type=int, default=16, help="PQ subspaces (default 16)")
    parser.add_argument("--kpq", type=int, default=256, help="PQ centroids per subspace (default 256)")
    parser.add_argument("--seed", type=int, default=7, help="RNG seed (default 7)")
    parser.add_argument(
        "--synth-clusters",
        type=int,
        default=4096,
        help="clusters in the synthetic data (default 4096; 0 = one per IVF cluster)",
    )
    parser.add_argument(
        "--noise", type=float, default=0.35, help="intra-cluster scatter radius (default 0.35)"
    )
    parser.add_argument(
        "--intrinsic-dim",
        type=int,
        default=12,
        help="rank of the intra-cluster scatter (default 12, in the range of real embeddings)",
    )
    parser.add_argument("--normalize", action="store_true", help="L2-normalise every row")
    parser.add_argument("--kmeans-iters", type=int, default=15, help="IVF Lloyd iterations")
    parser.add_argument("--pq-iters", type=int, default=10, help="PQ Lloyd iterations")
    parser.add_argument("--force", action="store_true", help="overwrite an existing output directory")
    parser.add_argument("--quiet", action="store_true", help="print only the final summary")
    args = parser.parse_args(argv)

    if args.dim <= 0 or args.m <= 0 or args.dim % args.m != 0:
        parser.error("--dim must be a positive multiple of --m")
    if args.m > args.dim:
        parser.error("--m must not exceed --dim")
    if not 1 <= args.k <= 64:
        parser.error("--k must be in 1..64")
    if not 1 <= args.kpq <= 256:
        parser.error("--kpq must be in 1..256 (codes are one byte per subspace)")
    if not 1 <= args.nlist <= 65536:
        parser.error("--nlist must be in 1..65536")
    if args.vectors < 2 or args.vectors >= (1 << 32):
        parser.error("--vectors must be in 2..2^32-1 (ids are uint32)")
    if args.queries < 1:
        parser.error("--queries must be >= 1")
    if args.k >= args.vectors:
        parser.error("--k must be smaller than --vectors")
    # Both k-means passes need at least one row per cluster; fewer rows would
    # leave empty clusters that are reseeded with duplicate points.
    if args.nlist > args.vectors:
        parser.error("--nlist must not exceed --vectors")
    if args.kpq > args.vectors:
        parser.error("--kpq must not exceed --vectors")
    if args.synth_clusters < 0:
        parser.error("--synth-clusters must be >= 0 (0 means one per IVF cluster)")
    if not 1 <= args.intrinsic_dim <= args.dim:
        parser.error("--intrinsic-dim must be in 1..--dim")
    if args.noise < 0.0:
        parser.error("--noise must be >= 0")
    if args.kmeans_iters < 1 or args.pq_iters < 1:
        parser.error("iteration counts must be >= 1")
    return args


def main(argv) -> int:
    args = parse_args(argv)
    started = time.perf_counter()
    timings = {}

    os.makedirs(args.out, exist_ok=True)
    outputs = ["vectors.vset", "queries.vset", "groundtruth.igt", "train.ivfpq", "manifest.json"]
    if not args.force:
        existing = [name for name in outputs if os.path.exists(os.path.join(args.out, name))]
        if existing:
            print(
                f"error: {args.out} already contains {', '.join(existing)}; pass --force",
                file=sys.stderr,
            )
            return 2

    dim = args.dim
    m = args.m
    kpq = args.kpq
    dsub = dim // m

    # --- data ---------------------------------------------------------------
    synth_clusters = args.synth_clusters if args.synth_clusters > 0 else args.nlist
    rng = np.random.default_rng(args.seed)
    synth_centers = rng.standard_normal((synth_clusters, dim), dtype=np.float32)
    synth_centers /= np.sqrt(np.float32(dim))
    stage = time.perf_counter()
    vectors = generate_corpus(
        rng, args.vectors, dim, synth_centers, args.noise, args.normalize, args.intrinsic_dim
    )
    queries = generate_corpus(
        rng, args.queries, dim, synth_centers, args.noise, args.normalize, args.intrinsic_dim
    )
    timings["data_s"] = time.perf_counter() - stage
    center_of_mass = vectors.mean(0, dtype=np.float64).astype(np.float32)
    deviation = vectors - center_of_mass
    data_variance = float(np.mean(np.sum(deviation * deviation, axis=1, dtype=np.float64)))
    del deviation, center_of_mass
    if not args.quiet:
        print(
            f"data: {args.vectors} x {dim} fp32 ({vectors.nbytes / 2**20:.1f} MiB), "
            f"{args.queries} queries, {synth_clusters} synthetic clusters, "
            f"noise={args.noise} (radius norm ~{args.noise}), "
            f"intrinsic-dim={args.intrinsic_dim}, "
            f"mean |x-mean|^2={data_variance:.4f}, normalized={args.normalize}"
        )

    vectors_sq = (vectors * vectors).sum(1, dtype=np.float32)

    # --- exact ground truth --------------------------------------------------
    stage = time.perf_counter()
    gt_ids, gt_dists = exact_topk(vectors, queries, args.k)
    timings["groundtruth_s"] = time.perf_counter() - stage
    if not args.quiet:
        print(f"ground truth: exact Top-{args.k} for {args.queries} queries")

    # --- IVF -----------------------------------------------------------------
    stage = time.perf_counter()
    centroids, assignments, objective = kmeans(
        vectors, vectors_sq, args.nlist, args.kmeans_iters, args.seed + 1, "ivf", args.quiet
    )
    timings["ivf_kmeans_s"] = time.perf_counter() - stage
    # Smallest and largest posting list, as a packing sanity signal for Phase 2.
    counts = np.bincount(assignments, minlength=args.nlist)
    if not args.quiet:
        print(
            f"IVF: nlist={args.nlist} objective={objective:.6f} "
            f"objective/variance={objective / data_variance:.4f} "
            f"list size min/mean/max={counts.min()}/{counts.mean():.1f}/{counts.max()}"
        )

    # --- PQ codebook, codes --------------------------------------------------
    stage = time.perf_counter()
    codebook = np.empty((m, kpq, dsub), dtype=np.float32)
    for j in range(m):
        sub = np.ascontiguousarray(vectors[:, j * dsub : (j + 1) * dsub])
        sub_sq = (sub * sub).sum(1, dtype=np.float32)
        centers, _labels, _obj = kmeans(
            sub,
            sub_sq,
            kpq,
            args.pq_iters,
            args.seed + 101 * (j + 1),
            f"pq{j:02d}",
            args.quiet,
        )
        codebook[j] = centers
    timings["pq_kmeans_s"] = time.perf_counter() - stage

    stage = time.perf_counter()
    codes = encode_codes(vectors, codebook)
    timings["pq_encode_s"] = time.perf_counter() - stage
    if not args.quiet:
        print(f"PQ: m={m} kpq={kpq} dsub={dsub} ({m} bytes/vector)")

    # --- write ---------------------------------------------------------------
    stage = time.perf_counter()
    vectors_path = os.path.join(args.out, "vectors.vset")
    queries_path = os.path.join(args.out, "queries.vset")
    gt_path = os.path.join(args.out, "groundtruth.igt")
    train_path = os.path.join(args.out, "train.ivfpq")

    write_vector_set(vectors_path, vectors, args.normalize)
    write_vector_set(queries_path, queries, args.normalize)
    write_ground_truth(gt_path, gt_ids, gt_dists, dim)

    params = {
        "metric": "l2_squared",
        "dim": dim,
        "m": m,
        "kpq": kpq,
        "dsub": dsub,
        "nlist": args.nlist,
        "ntotal": args.vectors,
        "code_bytes_per_vector": m,
        "normalized": bool(args.normalize),
        "codes_layout": "row_major_ntotal_x_m",
        "generator": "scripts/gen_data.py",
    }
    sections = [
        ("params", SECTION_TEXT, 0, 0, json.dumps(params, sort_keys=True).encode("utf-8")),
        ("centroids", SECTION_FP32_MATRIX, args.nlist, dim,
         np.ascontiguousarray(centroids, dtype="<f4").tobytes()),
        ("codebook", SECTION_FP32_MATRIX, m * kpq, dsub,
         np.ascontiguousarray(codebook, dtype="<f4").tobytes()),
        ("assignments", SECTION_U32_VECTOR, args.vectors, 1,
         np.ascontiguousarray(assignments, dtype="<u4").tobytes()),
        ("codes", SECTION_U8_MATRIX, args.vectors, m,
         np.ascontiguousarray(codes, dtype=np.uint8).tobytes()),
    ]
    write_container(train_path, CONTAINER_TRAIN_BUNDLE, sections)
    timings["write_s"] = time.perf_counter() - stage

    files = {}
    for path in (vectors_path, queries_path, gt_path, train_path):
        name = os.path.basename(path)
        files[name] = {"bytes": os.path.getsize(path), "sha256": sha256_file(path)}

    manifest = {
        "format_version": FORMAT_VERSION,
        "generator": "scripts/gen_data.py",
        "seed": args.seed,
        "vectors": args.vectors,
        "dim": dim,
        "queries": args.queries,
        "k": args.k,
        "nlist": args.nlist,
        "m": m,
        "kpq": kpq,
        "dsub": dsub,
        "synth": {
            "clusters": synth_clusters,
            "intrinsic_dim": args.intrinsic_dim,
            "noise": args.noise,
            "normalize": bool(args.normalize),
        },
        "kmeans": {"ivf_iters": args.kmeans_iters, "pq_iters": args.pq_iters},
        "data_variance": data_variance,
        "ivf_objective": objective,
        "files": files,
        "oracle": {
            "exact_recall_at_k": 1.0,
            "embedding_environment": "python-numpy",
        },
        "timing_seconds": {key: round(value, 3) for key, value in timings.items()},
        "python": sys.version.split()[0],
        "numpy": np.__version__,
    }
    manifest_path = os.path.join(args.out, "manifest.json")
    with open(manifest_path, "w", encoding="utf-8") as handle:
        json.dump(manifest, handle, indent=2)
        handle.write("\n")

    timings["total_s"] = time.perf_counter() - started
    print(f"wrote {args.out}:")
    for name in outputs:
        path = os.path.join(args.out, name)
        print(f"  {name:>16}  {os.path.getsize(path):>12,} bytes")
    print(f"total {timings['total_s']:.2f} s")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
