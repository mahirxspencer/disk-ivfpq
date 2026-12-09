#!/usr/bin/env python3
"""Convert a train bundle to and from numpy tables.

`export` writes a bundle's five sections as four `.npy` files and a
`params.json`. `import` reads the same directory and writes a bundle. The pair
is the converter for tables trained by another tool: any program that can save
numpy arrays can produce a bundle the engine packs and searches.

The container writer is `gen_data.write_container`, so the layout has one
Python owner; this script only maps arrays to sections. The import validates
every shape and value the C++ loader checks, so a bundle either matches
`docs/FORMAT.md` or is refused with the reason.

Tables (fixed names, in the directory given by --tables):

  centroids.npy    float32  (nlist, dim)          IVF centroids, row-major
  codebook.npy     float32  (m * kpq, dsub)       subspace j at rows j*kpq..
  assignments.npy  uint32   (ntotal,)             IVF cluster of each vector
  codes.npy        uint8    (ntotal, m)           PQ code, row-major
  params.json      optional UTF-8 JSON            copied verbatim when present

Subspaces are contiguous slices: subspace j is x[j*dsub:(j+1)*dsub].
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from typing import NoReturn

import numpy as np

import gen_data

PAGE = gen_data.PAGE
TRAIN_BUNDLE = gen_data.CONTAINER_TRAIN_BUNDLE
CODES_LAYOUT = "row_major_ntotal_x_m"

TABLE_NAMES = ("centroids.npy", "codebook.npy", "assignments.npy", "codes.npy")


def fail(message: str) -> NoReturn:
    print(f"error: {message}", file=sys.stderr)
    raise SystemExit(2)


def read_bundle(path: str):
    """Read and validate a container; return (kind, sections, payloads)."""
    try:
        size = os.path.getsize(path)
    except OSError as exc:
        fail(f"'{path}': {exc.strerror}")
    with open(path, "rb") as handle:
        raw = handle.read(64)
        if len(raw) != 64:
            fail(f"'{path}': shorter than the 4096-byte header page")
        (magic, version, header_bytes, page_bytes, section_count, file_bytes,
         table_offset, table_bytes, kind, _reserved0, _reserved1) = \
            gen_data.CONTAINER_HEADER.unpack(raw)
        if magic != gen_data.CONTAINER_MAGIC:
            fail(f"'{path}': bad magic (expected IVFPQC01)")
        if version != gen_data.FORMAT_VERSION:
            fail(f"'{path}': unsupported version {version}")
        if header_bytes != PAGE or page_bytes != PAGE:
            fail(f"'{path}': header_bytes/page_bytes are {header_bytes}/{page_bytes}")
        if not 1 <= section_count <= 32:
            fail(f"'{path}': section_count {section_count} is out of range")
        if table_offset != 64 or table_bytes != section_count * 64:
            fail(f"'{path}': section table is not {section_count} * 64 bytes at 64")
        if file_bytes != size:
            fail(f"'{path}': file is {size} bytes, header says {file_bytes}")
        if kind not in (0, 1):
            fail(f"'{path}': unknown container kind {kind}")
        handle.seek(table_offset)
        table = handle.read(table_bytes)
        if len(table) != table_bytes:
            fail(f"'{path}': section table is truncated")
        sections = {}
        for index in range(section_count):
            name, section_kind, flags, offset, nbytes, rows, cols = \
                gen_data.SECTION_DESC.unpack_from(table, index * 64)
            name = name.split(b"\0", 1)[0].decode("ascii", "replace")
            if name == "":
                fail(f"'{path}': section {index} has an empty name")
            if flags != 0:
                fail(f"'{path}': section '{name}' has flags {flags}")
            if offset < PAGE or offset % PAGE != 0 or offset + nbytes > size or nbytes == 0:
                fail(f"'{path}': section '{name}' extent is outside the file")
            if name in sections:
                fail(f"'{path}': section '{name}' appears twice")
            sections[name] = (section_kind, offset, nbytes, rows, cols)
        payloads = {}
        for name, (_kind, offset, nbytes, _rows, _cols) in sections.items():
            handle.seek(offset)
            payloads[name] = handle.read(nbytes)
    return kind, sections, payloads


def cmd_export(args) -> int:
    kind, sections, payloads = read_bundle(args.bundle)
    if kind != TRAIN_BUNDLE:
        fail(f"'{args.bundle}': container kind {kind} is not a train bundle")

    expected = {
        "params": gen_data.SECTION_TEXT,
        "centroids": gen_data.SECTION_FP32_MATRIX,
        "codebook": gen_data.SECTION_FP32_MATRIX,
        "assignments": gen_data.SECTION_U32_VECTOR,
        "codes": gen_data.SECTION_U8_MATRIX,
    }
    for name, section_kind in expected.items():
        if name not in sections:
            fail(f"'{args.bundle}': train bundle has no '{name}' section")
        if sections[name][0] != section_kind:
            fail(f"'{args.bundle}': section '{name}' has kind {sections[name][0]}, "
                 f"expected {section_kind}")

    def shape(name: str):
        _kind, _offset, nbytes, rows, cols = sections[name]
        return nbytes, rows, cols

    c_bytes, nlist, dim = shape("centroids")
    if nlist == 0 or dim == 0 or c_bytes != nlist * dim * 4:
        fail(f"'{args.bundle}': 'centroids' shape does not match its bytes")
    q_bytes, q_rows, dsub = shape("codebook")
    if q_rows == 0 or dsub == 0 or q_bytes != q_rows * dsub * 4:
        fail(f"'{args.bundle}': 'codebook' shape does not match its bytes")
    a_bytes, ntotal, a_cols = shape("assignments")
    if a_cols > 1 or a_bytes != ntotal * 4:
        fail(f"'{args.bundle}': 'assignments' shape does not match its bytes")
    k_bytes, k_rows, m = shape("codes")
    if k_rows != ntotal or m == 0 or k_bytes != ntotal * m:
        fail(f"'{args.bundle}': 'codes' shape does not match its bytes")

    os.makedirs(args.out_dir, exist_ok=True)
    arrays = {
        "centroids.npy": np.frombuffer(payloads["centroids"], dtype="<f4").reshape(nlist, dim),
        "codebook.npy": np.frombuffer(payloads["codebook"], dtype="<f4").reshape(q_rows, dsub),
        "assignments.npy": np.frombuffer(payloads["assignments"], dtype="<u4").reshape(ntotal),
        "codes.npy": np.frombuffer(payloads["codes"], dtype=np.uint8).reshape(ntotal, m),
    }
    for name, array in arrays.items():
        np.save(os.path.join(args.out_dir, name), array)
    with open(os.path.join(args.out_dir, "params.json"), "wb") as handle:
        handle.write(payloads["params"])
    print(f"exported {args.bundle} -> {args.out_dir} "
          f"(nlist {nlist}, dim {dim}, ntotal {ntotal}, m {m}, dsub {dsub})")
    return 0


def load_table(directory: str, name: str, dtype: str, ndim: int) -> np.ndarray:
    path = os.path.join(directory, name)
    if not os.path.isfile(path):
        fail(f"'{path}': missing")
    try:
        array = np.load(path, allow_pickle=False)
    except (OSError, ValueError) as exc:
        fail(f"'{path}': {exc}")
    if array.dtype != np.dtype(dtype):
        fail(f"'{path}': dtype {array.dtype}, expected {np.dtype(dtype)}")
    if array.ndim != ndim:
        fail(f"'{path}': {array.ndim} dimensions, expected {ndim}")
    return array


def cmd_import(args) -> int:
    paths = {name: os.path.join(args.tables, name) for name in TABLE_NAMES}
    centroids = load_table(args.tables, "centroids.npy", "<f4", 2)
    codebook = load_table(args.tables, "codebook.npy", "<f4", 2)
    assignments = load_table(args.tables, "assignments.npy", "<u4", 1)
    codes = load_table(args.tables, "codes.npy", np.uint8, 2)

    nlist, dim = centroids.shape
    if nlist == 0 or dim == 0:
        fail(f"'{paths['centroids.npy']}': shape must be (nlist >= 1, dim >= 1)")
    ntotal, m = codes.shape
    if ntotal == 0 or m == 0:
        fail(f"'{paths['codes.npy']}': shape must be (ntotal >= 1, m >= 1)")
    if dim % m != 0:
        fail(f"'{paths['centroids.npy']}': dim {dim} is not divisible by m {m}")
    dsub = dim // m
    if codebook.shape[0] % m != 0:
        fail(f"'{paths['codebook.npy']}': {codebook.shape[0]} rows is not a multiple "
             f"of m {m}")
    kpq = codebook.shape[0] // m
    if not 1 <= kpq <= 256:
        fail(f"'{paths['codebook.npy']}': kpq {kpq} is out of range (1..256)")
    if codebook.shape[1] != dsub:
        fail(f"'{paths['codebook.npy']}': {codebook.shape[1]} columns, expected dsub {dsub}")
    if assignments.shape[0] != ntotal:
        fail(f"'{paths['assignments.npy']}': {assignments.shape[0]} entries, "
             f"codes say ntotal {ntotal}")

    bad = np.flatnonzero(assignments >= nlist)
    if bad.size:
        fail(f"'{paths['assignments.npy']}': entry {int(bad[0])} is "
             f"{int(assignments[bad[0]])}, nlist is {nlist}")
    bad = np.flatnonzero(codes >= kpq)
    if bad.size:
        index = int(bad[0])
        fail(f"'{paths['codes.npy']}': entry {index} is "
             f"{int(codes.reshape(-1)[index])}, kpq is {kpq}")
    if not np.isfinite(centroids).all():
        fail(f"'{paths['centroids.npy']}': has a non-finite value")
    if not np.isfinite(codebook).all():
        fail(f"'{paths['codebook.npy']}': has a non-finite value")

    params_path = os.path.join(args.tables, "params.json")
    if os.path.isfile(params_path):
        with open(params_path, "rb") as handle:
            raw = handle.read()
        try:
            params = json.loads(raw.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            fail(f"'{params_path}': {exc}")
        if not isinstance(params, dict):
            fail(f"'{params_path}': expected a JSON object")
        for key in ("dim", "m", "kpq", "dsub", "nlist", "ntotal"):
            if key not in params:
                fail(f"'{params_path}': missing '{key}'")
        for key, value in (("dim", dim), ("m", m), ("kpq", kpq), ("dsub", dsub),
                           ("nlist", nlist), ("ntotal", ntotal)):
            if params[key] != value:
                fail(f"'{params_path}': {key} is {params[key]}, tables say {value}")
        if params.get("metric", "l2_squared") != "l2_squared":
            fail(f"'{params_path}': metric {params['metric']!r} is not 'l2_squared'")
        if params.get("codes_layout", CODES_LAYOUT) != CODES_LAYOUT:
            fail(f"'{params_path}': codes_layout {params['codes_layout']!r} is not "
                 f"{CODES_LAYOUT!r}")
        params_bytes = raw
    else:
        params = {
            "metric": "l2_squared",
            "dim": dim,
            "m": m,
            "kpq": kpq,
            "dsub": dsub,
            "nlist": nlist,
            "ntotal": ntotal,
            "code_bytes_per_vector": m,
            "normalized": bool(args.normalized),
            "codes_layout": CODES_LAYOUT,
            "generator": "scripts/import_bundle.py",
        }
        params_bytes = json.dumps(params, sort_keys=True).encode("utf-8")

    sections = [
        ("params", gen_data.SECTION_TEXT, 0, 0, params_bytes),
        ("centroids", gen_data.SECTION_FP32_MATRIX, nlist, dim,
         np.ascontiguousarray(centroids, dtype="<f4").tobytes()),
        ("codebook", gen_data.SECTION_FP32_MATRIX, m * kpq, dsub,
         np.ascontiguousarray(codebook, dtype="<f4").tobytes()),
        ("assignments", gen_data.SECTION_U32_VECTOR, ntotal, 1,
         np.ascontiguousarray(assignments, dtype="<u4").tobytes()),
        ("codes", gen_data.SECTION_U8_MATRIX, ntotal, m,
         np.ascontiguousarray(codes, dtype=np.uint8).tobytes()),
    ]
    file_bytes = gen_data.write_container(args.out, TRAIN_BUNDLE, sections)
    print(f"imported {args.tables} -> {args.out} ({file_bytes} bytes, "
          f"nlist {nlist}, dim {dim}, ntotal {ntotal}, m {m}, kpq {kpq})")
    return 0


def main(argv) -> int:
    parser = argparse.ArgumentParser(
        description="Convert a train bundle to and from numpy tables.")
    sub = parser.add_subparsers(dest="command", required=True)

    export = sub.add_parser("export", help="write a bundle's tables as .npy files")
    export.add_argument("--bundle", required=True, help="train bundle to read")
    export.add_argument("--out-dir", required=True, help="directory for the tables")
    export.set_defaults(func=cmd_export)

    importer = sub.add_parser("import", help="write a bundle from .npy tables")
    importer.add_argument("--out", required=True, help="train bundle to write")
    importer.add_argument("--tables", required=True, help="directory with the tables")
    importer.add_argument("--normalized", type=int, choices=(0, 1), default=0,
                          help="value for params.normalized when params.json is absent")
    importer.set_defaults(func=cmd_import)

    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
