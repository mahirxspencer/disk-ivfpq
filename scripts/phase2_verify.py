#!/usr/bin/env python3
"""Phase 2 acceptance verifier (numpy is a verification oracle only).

Checks, in order:
  1. the packed file matches the packer's manifest and the Phase 1 artifacts;
  2. the container/index structure, canonical layout and values (independent of
     the C++ loader);
  3. every swept nprobe against an independent numpy ADC that selects the same
     clusters and accumulates in the same FP32 order, so each reported recall
     is verified at its operating point, not only at the endpoints;
  4. the C++ result with every list probed (nprobe >= nlist) equals the numpy
     exhaustive-ADC ceiling exactly (same accumulation order, (dist2, id) ties);
  5. budget/index keys are consistent, and on the dense corpus the search at
     nprobe = 1 must beat the exact baseline in QPS and p50 latency.

Exit status 0 only if every check passes.
"""
import hashlib
import json
import os
import struct
import sys

import numpy as np


def fail(message):
    print(f"FAIL: {message}")
    sys.exit(1)


def parse(path):
    values = {}
    with open(path, "r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if "=" in line:
                key, value = line.split("=", 1)
                values[key] = value
    return values


def main():
    (data_dir, index_path, pack_path, exact_path, sweep_dir, np_list_text, k_text,
     summary_path, gain_text) = sys.argv[1:10]
    k = int(k_text)
    gain = int(gain_text) == 1
    nprobe_list = [int(value) for value in np_list_text.split()]

    manifest = json.load(open(os.path.join(data_dir, "manifest.json"), "r", encoding="utf-8"))
    dim, ntotal = int(manifest["dim"]), int(manifest["vectors"])

    # 1. Distinct files unchanged and the pack manifest matches the file.
    for name, info in manifest["files"].items():
        digest = hashlib.sha256()
        with open(os.path.join(data_dir, name), "rb") as handle:
            for block in iter(lambda: handle.read(1 << 20), b""):
                digest.update(block)
        if digest.hexdigest() != info["sha256"]:
            fail(f"{name}: sha256 changed")

    pack = parse(pack_path)
    exact = parse(exact_path)
    blob = open(index_path, "rb").read()
    if blob[:8] != b"IVFPQC01":
        fail("the packed file does not start with IVFPQC01")

    # 2. Structure and values, independently of the C++ loader.
    (version, header_bytes, page_bytes, count, file_bytes, table_off, table_bytes,
     kind) = struct.unpack_from("<IIIIQQQQ", blob, 8)
    if (version, header_bytes, page_bytes, kind) != (1, 4096, 4096, 1):
        fail(f"container header is {version}/{header_bytes}/{page_bytes}/{kind}")
    if file_bytes != len(blob) or file_bytes != int(pack["pack.index.file_bytes"]):
        fail("the file size and the pack manifest disagree")
    if table_off != 64 or table_bytes != count * 64:
        fail("the section table offsets are wrong")
    sections = {}
    for i in range(count):
        name, skind, flags, offset, nbytes, rows, cols = struct.unpack_from(
            "<24sIIQQQQ", blob, 64 + i * 64)
        if flags != 0:
            fail(f"section {name!r} has reserved flags")
        sections[name.rstrip(b"\0").decode()] = (skind, offset, nbytes, rows, cols)
    if set(sections) != {"params", "centroids", "cluster_index", "codes", "ids", "codebook"}:
        fail(f"unexpected sections: {sorted(sections)}")

    centroids_sec = sections["centroids"]
    cluster_sec = sections["cluster_index"]
    codes_sec = sections["codes"]
    ids_sec = sections["ids"]
    codebook_sec = sections["codebook"]
    nlist, ntotal_file = int(centroids_sec[3]), int(codes_sec[3])
    m, kpq = int(codes_sec[4]), int(codebook_sec[3]) // int(codes_sec[4])
    dsub = int(codebook_sec[4])
    if (nlist, ntotal_file, m, kpq, dsub) != (
            int(manifest["nlist"]), ntotal, int(manifest["m"]), int(manifest["kpq"]),
            int(manifest["dsub"])):
        fail("the index shape disagrees with the generator's manifest")
    if (codes_sec[0], ids_sec[0], cluster_sec[0]) != (6, 7, 4):
        fail("the padded section kinds are not 6/7/4")

    entries = np.frombuffer(
        blob,
        dtype=np.dtype([("offset", "<u8"), ("length", "<u4"), ("reserved", "<u4")]),
        count=nlist,
        offset=cluster_sec[1],
    )
    if np.any(entries["reserved"] != 0):
        fail("a cluster entry has a non-zero reserved field")
    offset = 0
    unit = max(m, 4)
    for i in range(nlist):
        if entries[i]["offset"] % 4096 != 0:
            fail(f"cluster {i} is not page-aligned")
        if int(entries[i]["offset"]) != offset:
            fail(f"cluster {i} offset is not the canonical {offset}")
        offset = (offset + int(entries[i]["length"]) * unit + 4095) // 4096 * 4096
    last = entries[nlist - 1]
    codes_bytes = int(last["offset"]) + int(last["length"]) * m
    ids_bytes = int(last["offset"]) + int(last["length"]) * 4
    if codes_sec[2] != codes_bytes or ids_sec[2] != ids_bytes:
        fail("the payload sizes do not follow the canonical layout")
    if int(entries["length"].sum()) != ntotal:
        fail("the cluster lengths do not sum to ntotal")
    if int(pack["pack.codes_pad_bytes"]) != codes_bytes - ntotal * m:
        fail("the pack manifest's padding disagrees with the layout")

    codes = np.frombuffer(blob, dtype=np.uint8, count=codes_bytes, offset=codes_sec[1])
    ids = np.frombuffer(blob, dtype="<u4", count=ids_bytes // 4, offset=ids_sec[1])
    codes_all = np.empty((ntotal, m), dtype=np.uint8)
    cluster_codes = []
    cluster_ids = []
    seen = np.zeros(ntotal, dtype=bool)
    for i in range(nlist):
        start = int(entries[i]["offset"])
        length = int(entries[i]["length"])
        block = codes[start:start + length * m].reshape(length, m)
        block_ids = ids[start // 4:start // 4 + length]
        if length >= 2 and not np.all(np.diff(block_ids.astype(np.int64)) > 0):
            fail(f"cluster {i} ids are not sorted")
        if np.any(block_ids >= ntotal):
            fail(f"cluster {i} has an id at or above ntotal")
        if length > 0 and np.any(seen[block_ids]):
            fail(f"cluster {i} repeats an id")
        if length > 0:
            seen[block_ids] = True
            codes_all[block_ids] = block
        cluster_codes.append(block)
        cluster_ids.append(block_ids)
    if not seen.all():
        fail("some vectors are missing from the index")
    if kpq < 256 and int(codes_all.max()) >= kpq:
        fail(f"a code {int(codes_all.max())} is not below kpq {kpq}")
    print(f"packed index: {nlist} page-aligned blocks, {codes_bytes} code bytes, "
          f"{ids_bytes} id bytes, {len(blob)} file bytes")
    if gain and float(pack["pack.ratio"]) <= 2.0:
        fail(f"the pack ratio {pack['pack.ratio']} is not above 2x")
    if not gain:
        print(f"note: the pack ratio {pack['pack.ratio']} is padding-dominated "
              f"({nlist} page blocks for {ntotal} vectors)")

    # 3. The ADC oracle at every nprobe: the same clusters, the same FP32
    # accumulation order and the same (dist2, id) tie-break as the C++ search.
    queries = np.fromfile(os.path.join(data_dir, "queries.vset"), dtype="<f4",
                          offset=64).reshape(-1, dim)
    records = np.fromfile(
        os.path.join(data_dir, "groundtruth.igt"),
        dtype=np.dtype([("id", "<u4"), ("dist2", "<f4")]),
        offset=64,
    )
    nq = queries.shape[0]
    gt_ids = records["id"].reshape(nq, k)
    centroids = np.frombuffer(blob, dtype="<f4", count=nlist * dim,
                              offset=centroids_sec[1]).reshape(nlist, dim)
    codebook = np.frombuffer(blob, dtype="<f4", count=int(codebook_sec[3]) * dsub,
                             offset=codebook_sec[1]).reshape(m, kpq, dsub)

    lut_all = np.empty((nq, m, kpq), dtype=np.float32)
    for j in range(m):
        qj = queries[:, j * dsub:(j + 1) * dsub]
        diff = qj[:, None, :] - codebook[j][None, :, :]
        lut_all[:, j, :] = np.cumsum(diff * diff, axis=2, dtype=np.float32)[:, :, -1]

    cluster_order = np.empty((nq, nlist), dtype=np.int64)
    for base in range(0, nq, 16):
        stop = min(nq, base + 16)
        diff = queries[base:stop, None, :] - centroids[None, :, :]
        dists = np.cumsum(diff * diff, axis=2, dtype=np.float32)[:, :, -1]
        node_ids = np.broadcast_to(np.arange(nlist), dists.shape)
        cluster_order[base:stop] = np.lexsort((node_ids, dists), axis=1)

    # The candidate set for nprobe = nlist is built once per query; a smaller
    # nprobe is a prefix of it, because the clusters are concatenated in
    # selection order -- the same set the C++ scan visits. Each query is then
    # checked against the C++ hits *and* the retained ids, so swapping a true
    # neighbour for an out-of-truth vector cannot pass.
    effective_by_nprobe = {nprobe: min(nprobe, nlist) for nprobe in nprobe_list}
    hits = {nprobe: 0 for nprobe in nprobe_list}
    checksum = {nprobe: 0xCBF29CE484222325 for nprobe in nprobe_list}
    retained = {nprobe: 0xCBF29CE484222325 for nprobe in nprobe_list}
    scanned = {nprobe: 0 for nprobe in nprobe_list}
    minimum = {nprobe: None for nprobe in nprobe_list}
    perfect = {nprobe: 0 for nprobe in nprobe_list}
    ceiling_hits = 0
    mask = (1 << 64) - 1

    for q in range(nq):
        order = cluster_order[q]
        candidate_ids = np.concatenate([cluster_ids[c] for c in order])
        candidate_codes = np.concatenate([cluster_codes[c] for c in order])
        dist = np.zeros(candidate_ids.size, dtype=np.float32)
        for j in range(m):
            dist += lut_all[q, j][candidate_codes[:, j]]
        bounds = np.cumsum(entries[order]["length"], dtype=np.int64)
        in_truth = set(gt_ids[q].tolist())

        best = np.lexsort((candidate_ids, dist))[:k]
        ceiling_hits += len(set(candidate_ids[best].tolist()) & in_truth)
        for nprobe in nprobe_list:
            effective = effective_by_nprobe[nprobe]
            prefix = int(bounds[effective - 1]) if effective > 0 else 0
            chosen = np.lexsort((candidate_ids[:prefix], dist[:prefix]))[:k]
            kept = np.sort(candidate_ids[:prefix][chosen])
            count = len(set(kept.tolist()) & in_truth)
            scanned[nprobe] += prefix
            hits[nprobe] += count
            checksum[nprobe] = ((checksum[nprobe] ^ count) * 0x100000001B3) & mask
            query_hash = 0xCBF29CE484222325
            for value in kept.tolist():
                query_hash = ((query_hash ^ int(value)) * 0x100000001B3) & mask
            retained[nprobe] = ((retained[nprobe] ^ query_hash) * 0x100000001B3) & mask
            minimum[nprobe] = count if minimum[nprobe] is None else min(minimum[nprobe], count)
            perfect[nprobe] += int(count == k)

    ceiling = ceiling_hits / float(nq * k)
    expected = {
        nprobe: (hits[nprobe] / float(nq * k), checksum[nprobe], scanned[nprobe],
                 minimum[nprobe] / float(k), perfect[nprobe], retained[nprobe])
        for nprobe in nprobe_list
    }

    sweeps = {}
    for nprobe in nprobe_list:
        sweeps[nprobe] = parse(os.path.join(sweep_dir, f"{nprobe}.txt"))

    rows = []
    previous_fraction = -1.0
    for nprobe in nprobe_list:
        values = sweeps[nprobe]
        effective = min(nprobe, nlist)
        if int(values["search.effective_nprobe"]) != effective:
            fail(f"nprobe {nprobe}: effective {values['search.effective_nprobe']} != {effective}")
        recall = float(values["search.mean_recall"])
        if not 0.0 <= recall <= 1.0:
            fail(f"nprobe {nprobe}: recall {recall} is outside [0, 1]")
        if int(values["budget.fits"]) != 1:
            fail(f"nprobe {nprobe}: the budget does not hold")
        if int(values["index.ntotal"]) != ntotal or int(values["index.nlist"]) != nlist:
            fail(f"nprobe {nprobe}: the index shape keys are wrong")
        fraction = float(values["search.scanned_fraction"])
        if fraction + 1e-12 < previous_fraction:
            fail(f"nprobe {nprobe}: scanned {fraction} below {previous_fraction}")
        previous_fraction = fraction
        (oracle, oracle_checksum, oracle_scanned, oracle_min, oracle_perfect,
         oracle_retained) = expected[nprobe]
        if abs(recall - oracle) > 1e-12:
            fail(f"nprobe {nprobe}: C++ recall {recall:.6f} != numpy ADC {oracle:.6f}")
        if int(values["search.scanned_vectors"]) != oracle_scanned:
            fail(f"nprobe {nprobe}: C++ scanned {values['search.scanned_vectors']} vectors, "
                 f"numpy {oracle_scanned} (the probed clusters differ)")
        if int(values["search.hits_checksum"]) != oracle_checksum:
            fail(f"nprobe {nprobe}: the per-query hit checksum differs from numpy")
        if int(values["search.retained_checksum"]) != oracle_retained:
            fail(f"nprobe {nprobe}: the per-query retained-id checksum differs from numpy")
        if abs(float(values["search.min_recall"]) - oracle_min) > 1e-12:
            fail(f"nprobe {nprobe}: min recall {values['search.min_recall']} != {oracle_min}")
        if int(values["search.perfect_queries"]) != oracle_perfect:
            fail(f"nprobe {nprobe}: perfect queries {values['search.perfect_queries']} "
                 f"!= numpy {oracle_perfect}")
        if int(values["search.queries"]) != nq:
            fail(f"nprobe {nprobe}: queries {values['search.queries']} != {nq}")
        rows.append((nprobe, effective, recall, float(values["search.qps"]),
                     float(values["search.p50_ms"]), float(values["search.p99_ms"]),
                     fraction, float(values["peak_rss_mb"])))

    # 4. Exhaustive ADC equals the numpy ceiling exactly.
    candidates = [nprobe for nprobe in nprobe_list if nprobe >= nlist]
    if not candidates:
        fail(f"NP_LIST {np_list_text!r} needs an nprobe >= nlist for the ceiling")
    full = min(candidates)
    cpp_full = float(sweeps[full]["search.mean_recall"])
    if abs(cpp_full - ceiling) > 1e-12:
        fail(f"C++ at nprobe={full} ({cpp_full:.6f}) != the numpy ceiling ({ceiling:.6f})")
    if abs(float(sweeps[full]["search.scanned_fraction"]) - 1.0) > 1e-12:
        fail("probing every list does not scan 100% of the corpus")

    exact_qps = float(exact["scan.qps"])
    exact_p50 = float(exact["scan.p50_ms"])
    exact_recall = float(exact["scan.mean_recall"])
    if exact_recall < 0.999999:
        fail(f"the exact baseline recall is {exact_recall}")
    if gain:
        if float(sweeps[1]["search.qps"]) <= exact_qps * 10.0:
            fail("the search is not 10x the exact baseline's QPS")
        if float(sweeps[1]["search.p50_ms"]) >= exact_p50:
            fail("the search p50 is not below the exact baseline's")
    # The budget each sweep ran with, not a constant: a larger
    # --ram-budget-mb must not be silently capped at the old default.
    for row in rows:
        budget = float(sweeps[row[0]]["budget.mb"])
        if row[7] > budget:
            fail(f"nprobe {row[0]}: peak RSS {row[7]} MB exceeds --ram-budget-mb {budget}")

    with open(summary_path, "w", encoding="utf-8") as handle:
        handle.write(f"exact {exact_recall:.6f} {exact_qps:.1f} {exact_p50:.4f} "
                     f"{float(exact['scan.p99_ms']):.4f} {float(exact['peak_rss_mb']):.2f}\n")
        handle.write(f"ceiling {ceiling:.6f}\n")
        for row in rows:
            handle.write("sweep " + " ".join(str(value) for value in row) + "\n")

    print(f"exhaustive ADC ceiling (numpy, all lists): Recall@{k} = {ceiling:.6f}")
    print("nprobe  eff  recall    qps      p50_ms  p99_ms  scanned  peak_rss_mb")
    print(f"exact   -    {exact_recall:.6f}  {exact_qps:8.1f}  {exact_p50:6.3f}  "
          f"{float(exact['scan.p99_ms']):6.3f}  -       {float(exact['peak_rss_mb']):.2f}")
    for nprobe, effective, recall, qps, p50, p99, fraction, peak in rows:
        print(f"{nprobe:6d}  {effective:3d}  {recall:.6f}  {qps:8.1f}  {p50:6.3f}  {p99:6.3f}  "
              f"{fraction:6.3f}  {peak:11.2f}")
    print("the C++ recall equals the numpy ADC oracle at every swept nprobe")


if __name__ == "__main__":
    main()
