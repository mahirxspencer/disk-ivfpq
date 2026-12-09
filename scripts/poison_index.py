#!/usr/bin/env python3
"""Poisoned packed-index copies for the Phase 2 and Phase 3 acceptances.

Usage: poison_index.py <index.ivfpq> <out_dir> <kpq> <m>

The structure poisons are caught at open (`poison_unaligned` breaks the
page alignment, `poison_length` breaks the length sum, `poison_offset` breaks
the canonical stride), the value poisons are caught on the first fill
(`poison_unsorted` swaps the first two ids of a two-id cluster,
`poison_id_range` writes 0xFFFFFFFF as an id, `poison_codebook` writes a NaN,
and `poison_code` writes `kpq` as a code when `kpq < 256`).
"""
import os
import struct
import sys


def main():
    index_path, out_dir, kpq, m = (sys.argv[1], sys.argv[2], int(sys.argv[3]),
                                   int(sys.argv[4]))
    blob = bytearray(open(index_path, "rb").read())
    count = struct.unpack_from("<I", blob, 20)[0]
    sections = {}
    for i in range(count):
        name, _kind, _flags, offset, nbytes, _rows, _cols = struct.unpack_from(
            "<24sIIQQQQ", blob, 64 + i * 64
        )
        sections[name.rstrip(b"\0").decode()] = (offset, nbytes)
    entries_offset = sections["cluster_index"][0]
    ids_offset = sections["ids"][0]
    probe = bytes(blob)

    def write(name, mutate):
        poisoned = bytearray(blob)
        mutate(poisoned)
        open(os.path.join(out_dir, name), "wb").write(poisoned)

    def bump_offset(poisoned):
        struct.pack_into("<Q", poisoned, entries_offset, 1)

    def bump_length(poisoned):
        value = struct.unpack_from("<I", poisoned, entries_offset + 8)[0]
        struct.pack_into("<I", poisoned, entries_offset + 8, value + 1)

    def bump_stride(poisoned):
        value = struct.unpack_from("<I", poisoned, entries_offset + 8)[0]
        struct.pack_into("<I", poisoned, entries_offset + 8, value + 4096 // max(m, 4))

    def first_block():
        nlist = sections["cluster_index"][1] // 16
        for i in range(nlist):
            offset = struct.unpack_from("<Q", probe, entries_offset + i * 16)[0]
            length = struct.unpack_from("<I", probe, entries_offset + i * 16 + 8)[0]
            if length >= 2:
                return offset, length
        raise AssertionError("no cluster holds two ids")

    def swap_ids(poisoned):
        offset, length = first_block()
        assert length >= 2, "the first two-id cluster is missing"
        base = ids_offset + offset
        a = struct.unpack_from("<I", poisoned, base)[0]
        b = struct.unpack_from("<I", poisoned, base + 4)[0]
        struct.pack_into("<I", poisoned, base, b)
        struct.pack_into("<I", poisoned, base + 4, a)

    def poison_id(poisoned):
        offset, length = first_block()
        assert length >= 2, "the first two-id cluster is missing"
        struct.pack_into("<I", poisoned, ids_offset + offset + 4, 0xFFFFFFFF)

    def poison_codebook(poisoned):
        struct.pack_into("<f", poisoned, sections["codebook"][0], float("nan"))

    def poison_code(poisoned):
        poisoned[sections["codes"][0]] = kpq

    write("poison_unaligned.ivfpq", bump_offset)
    write("poison_length.ivfpq", bump_length)
    write("poison_offset.ivfpq", bump_stride)
    write("poison_unsorted.ivfpq", swap_ids)
    write("poison_id_range.ivfpq", poison_id)
    write("poison_codebook.ivfpq", poison_codebook)
    if kpq < 256:
        write("poison_code.ivfpq", poison_code)


if __name__ == "__main__":
    main()
