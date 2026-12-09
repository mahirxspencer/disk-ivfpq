# On-disk formats (v1)

Everything the engine reads or writes is little-endian and fixed-layout. The
generator and the C++ loader are two implementations of this one document; a
mismatch is a bug in one of them, never a compatibility mode.

Conventions used below:

- `u32` / `u64` are unsigned integers, `f32` is IEEE-754 binary32.
- `off` and `size` are byte offsets and byte counts.
- `page` is 4096 bytes. Anything that starts a page-aligned extent states it.
- Multiplications of untrusted counts are validated with division, never
  assumed to fit; every loader rejects a header whose declared shapes disagree
  with the file size instead of reading past the end.
- `row` indices of a vector set are the vector ids the whole system uses. Ids
  are `u32`, so `ntotal` is in `1..2^32-1` (ids `0..ntotal-1`) and every loader
  enforces that bound.
- Shapes are validated **by division** (`bytes % cols == 0 && bytes / cols ==
  rows`), never by multiplying untrusted counts. A shape check that multiplies
  two header values first can accept a wrapped product.

## 1. Vector set — `<name>.vset`

```
off  size  field
  0     8  magic "IVFPQVEC"
  8     4  version                       (1)
 12     4  header_bytes                  (64)
 16     8  ntotal
 24     4  dim
 28     4  dtype                         (0 = f32)
 32     8  payload_bytes = ntotal*dim*4
 40     8  payload_offset                (64)
 48     4  metric                        (0 = squared L2)
 52     4  flags                         (bit0: every row is L2-normalised)
 56     8  reserved                      (0)
```

Only bit 0 of `flags` is defined; a loader rejects any other bit instead of
ignoring it.

Payload: `ntotal` rows of `dim` `f32` values, row-major, no padding, starting
at `payload_offset`. `file size` must equal `payload_offset + payload_bytes`
exactly; trailing bytes are an error so that a truncated file cannot pass.

The Phase 1 baseline reads the whole payload through `pread`; later phases do
not read this file once the index exists (Phase 2's optional reranker may,
behind the same `pread` path and budget checks).

## 2. Exact ground truth — `<name>.igt`

```
off  size  field
  0     8  magic "IVFPQGT1"
  8     4  version                       (1)
 12     4  header_bytes                  (64)
 16     8  nq
 24     4  dim                           (must equal the vector set dim)
 28     4  k
 32     8  payload_bytes = nq*k*8
 40     8  payload_offset                (64)
 48     4  metric                        (0 = squared L2)
 52     4  reserved                      (0)
 56     8  reserved                      (0)
```

`k` must be in `1..64` (`kMaxTopK`) and `k <= ntotal` of the vector set it is
compared against — a ground truth deeper than the corpus references
uninitialised neighbours; `nq` must be non-zero.

Payload: `nq` blocks of `k` records

```
struct { u32 id; f32 dist2; }   // 8 bytes, no padding
```

Each block is ordered ascending by `(dist2, id)` — distance first, id as the
tie-breaker. Recall is compared as a set, but the total order removes every
arbitrary choice from the comparison.

`dist2` is computed as `acc = 0; for i in 0..dim: d = v[i] - q[i]; acc += d*d`
in `f32`, in that order. The generator reproduces this with
`np.cumsum(diff*diff, axis=1, dtype=f32)[:, -1]`, which is the same sequence
of roundings as the C++ scalar loop. The binary is built with `-mavx2` only
(no `-mfma`, no `-ffast-math`), so GCC neither contracts nor reassociates the
reduction; `baseline_scan` reports `scan.max_abs_dist_err` and
`phase1_check.sh` requires it to be exactly 0.

## 3. Sectioned container — `train.ivfpq`, `index.ivfpq`

One 4096-byte header page, then the section table, then section payloads,
each starting on a page boundary.

```
off  size  field
  0     8  magic "IVFPQC01"
  8     4  version                       (1)
 12     4  header_bytes                  (4096)
 16     4  page_bytes                    (4096)
 20     4  section_count                 (1..32)
 24     8  file_bytes
 32     8  section_table_offset          (64)
 40     8  section_table_bytes           (section_count * 64)
 48     4  kind                          (0 = train bundle, 1 = packed index)
 52     4  reserved                      (0)
 56     8  reserved                      (0)
 64   ...  section_count section descriptors, 64 bytes each
```

Section descriptor:

```
off  size  field
  0    24  name                          (NUL-padded ASCII)
 24     4  kind                          (see below)
 28     4  flags                         (reserved, must be 0)
 32     8  offset                        (multiple of 4096)
 40     8  bytes
 48     8  rows
 56     8  cols
```

Section kinds and their shape rule:

| kind | name | shape rule |
| ---: | --- | --- |
| 1 | `fp32_matrix` | `bytes == rows * cols * 4`, `rows, cols > 0` |
| 2 | `u8_matrix` | `bytes == rows * cols`, `rows, cols > 0` |
| 3 | `u32_vector` | `cols <= 1`, `bytes == rows * 4` |
| 4 | `cluster_index` | `cols <= 1`, `bytes == rows * 16` |
| 5 | `text` | `bytes > 0`, `rows == cols == 0` |
| 6 | `u8_matrix_padded` | `bytes / cols >= rows`, `rows, cols > 0` |
| 7 | `u32_vector_padded` | `bytes / 4 >= rows`, `rows > 0` |

The padded kinds carry their logical shape in `rows`/`cols`; `bytes` includes
the page padding between blocks. Their exact extent is fixed by the cluster
index, not by `bytes` alone (see section 5).

`rows` and `cols` are the logical matrix shape — `rows` is the element count
for vectors and text. Every section shape is checked by division, so a
"matching" shape is always consistent with the section's declared `bytes`.
Section offsets are page-aligned so that each payload can be `mmap`ed or
`pread` with a page-aligned extent on its own (Phase 3 maps 64 KiB-aligned
views per block extent and does not use `MADV_WILLNEED`). Payload order in the
file is irrelevant to correctness; consumers use the descriptor table.

Validation on load: magic, version, `header_bytes`, `page_bytes`,
`section_count <= 32`, table offset/bytes, `file_bytes == file size`,
`kind` in `{0, 1}`, every section's `flags == 0`, every section's offset
page-aligned and inside the file, every shape matching its kind. Any deviation is
a hard error with the section name in the message. A train bundle passed to
`--train` must also have `kind == 0`; a packed index under that flag is rejected.

## 4. Train bundle — `train.ivfpq` (kind 0)

Emitted by `scripts/gen_data.py` or `scripts/import_bundle.py`, verified by
`baseline_scan --train`. This is the input to Phase 2's packer, not a
searchable index.

| section | kind | rows | cols | payload |
| --- | --- | --- | --- | --- |
| `params` | text | 0 | 0 | UTF-8 JSON: `metric`, `dim`, `m`, `kpq`, `dsub`, `nlist`, `ntotal`, `code_bytes_per_vector`, `normalized`, `codes_layout` |
| `centroids` | fp32_matrix | `nlist` | `dim` | IVF centroids, row-major |
| `codebook` | fp32_matrix | `m * kpq` | `dsub` | subspace `j` occupies rows `[j*kpq, (j+1)*kpq)` |
| `assignments` | u32_vector | `ntotal` | 1 | IVF cluster assigned to vector `i` |
| `codes` | u8_matrix | `ntotal` | `m` | PQ code of vector `i`: subspace `j` at `[i*m + j]` |

Subspaces are **contiguous slices**: subspace `j` is `x[j*dsub : (j+1)*dsub]`,
not interleaved. `dim` must be divisible by `m`, and `1 <= kpq <= 256` so a
code is one byte per subspace.

Value invariants, enforced by `validate_train_bundle`: every
`assignments[i] < nlist`, every `codes[i][j] < kpq`, and every centroid and
codebook value is finite. A bundle whose table is valid but whose subscripts
are out of range is rejected — the acceptance script proves this with poisoned
copies of the bundle. With `kpq = 256` every byte satisfies the code bound, so
that check only bites for smaller codebooks.

`codes` is row-major here, so ids are implicit (`id == row`). The packer
reorders it; see below.

## 5. Packed index — `index.ivfpq` (kind 1, written by `index_pack`)

| section | kind | rows | cols | payload |
| --- | --- | --- | --- | --- |
| `centroids` | fp32_matrix | `nlist` | `dim` | IVF centroids |
| `cluster_index` | cluster_index | `nlist` | 1 | one `ClusterEntry` per cluster |
| `codes` | u8_matrix_padded | `ntotal` | `m` | cluster-major PQ codes |
| `ids` | u32_vector_padded | `ntotal` | 1 | cluster-major vector ids, parallel to `codes` |
| `codebook` | fp32_matrix | `m * kpq` | `dsub` | PQ centroids |
| `params` | text | 0 | 0 | the train bundle's JSON, copied verbatim |

`ClusterEntry` (16 bytes):

```
off  size  field
  0     8  offset      (byte offset of the block inside `codes`, multiple of 4096)
  8     4  length      (codes in the block)
 12     4  reserved    (0)
```

One entry describes a cluster's block in **both** `codes` and `ids`: the block
starts at `offset` bytes into the `codes` payload and at `offset` bytes into
the `ids` payload (the same relative position; separate sections, identical
layout). The block holds `length` PQ codes (`length * m` bytes) and `length`
ids (`length * 4` bytes). Blocks are contiguous and page-aligned, so one
posting list is one page-aligned extent per section — exactly what the Phase 3
LRU cache needs to `pread` a whole list with two reads and no read amplification.

The layout is **canonical**, so the loader validates it exactly instead of
trusting the offsets:

```
offset(0) = 0
unit      = max(m, 4)                                  # codes and ids share a block
stride(i) = align_up(length(i) * unit, 4096)
offset(i) = offset(i-1) + stride(i-1)
codes.bytes = offset(nlist-1) + length(nlist-1) * m
ids.bytes   = offset(nlist-1) + length(nlist-1) * 4
sum(length) = ntotal
```

Any other offset, a `reserved` field that is not 0, a `bytes` count that
disagrees with the formula, or lengths that do not sum to `ntotal` is rejected.
Values are checked too: every code byte below `kpq`, every id below `ntotal`,
ids strictly ascending inside a block (the packer iterates ids ascending), and
centroids/codebook finite. As with the train bundle, the code bound is vacuous
at `kpq = 256`.

## 5a. Search — ADC (Phase 2)

For one query, with `q_j` the query's subspace `j` and `C[j][c]` codebook
entry `c` of subspace `j`:

```
lut[j][c] = sum over d in 0..dsub-1 of (q_j[d] - C[j][c][d])^2      # FP32, in order
approx(i) = sum over j of lut[j][code(i, j)]                        # FP32, in order
```

Both sums are sequential FP32. The C++ LUT uses one accumulator per entry and
the scan accumulates over `j` starting from 0, so `0 + x == x` makes the order
identical to `np.cumsum(..., dtype=f32)` followed by one add per subspace. The
acceptance script recomputes the exhaustive-ADC top-k in numpy with exactly
this order for every swept `nprobe` and requires the C++ result to match it
at each one, and exactly at the first swept `nprobe >= nlist`;
`(dist2, id)` ordering is the tie-break in both. Recall is then a set
comparison against the exact ground truth, so it can be non-monotone in
`nprobe`: a nearer approximate candidate can displace a true neighbour that a
smaller candidate set retained.

The cost is padding: every block wastes on average `page/2` bytes in each
section. At `nlist = 4096` that is about 8 MiB in `codes` and 8 MiB in `ids`,
which is the deliberate trade for page-aligned extents (and the reason the
packed index is only used when the raw data does not fit the budget anyway).

The packer must also keep `ids` sorted within a block (ascending) so that
distance ties are resolved identically to Phase 1's `(dist2, id)` order after
the Top-K sort; the search result order is always rebuilt by `(dist2, id)`.

## 5b. Out-of-core backends (Phase 3)

The packed index is immutable once written, so `ivfpq_search --backend pread`
and `--backend mmap` read the *same* file and produce the *same* arithmetic as
`--backend resident`: only the source of a posting list changes. The scan, the
LUT, the top-k and the `(dist2, id)` tie-break are one implementation
(`src/search.cpp`) over one `ClusterSource`; the resident index and the disk
reader are two implementations of that source, and the reader's two backends
share one cache and differ only in how a block is filled.

| fixed payload (always resident) | cached per query |
| --- | --- |
| `centroids` and `centroids_scan` (131 KB each at nlist 256) | `codes` / `ids` blocks |
| `codebook` and `codebook_scan` (131 KB each at m 16, kpq 256) | one block pair per admitted cluster |
| `cluster_index` (16 bytes per list) | per worker: LUT, accumulator row, top-k |

The cache itself is one structure for both backends: one entry table, one LRU
order, one pin set and one eviction loop, with the hit/miss/eviction counters
and the resident-byte accounting in one place. Only the fill and the release
differ. `pread` fills a fixed slot (the pool holds the largest `codes`+`ids`
block pair) with two reads. `mmap` fills an entry with one read-only view of
the block extent, 64 KiB aligned and clamped to the file end (this host
rejects any other file offset), and reuses a view while a later block needs
the same extent, so repeated probes are cache hits. Each backend validates a
block's values the first time it enters the cache (`validate_cluster_block`,
the same rule the resident loader applies), and the structure once at open.

The cache is not a flag: it is what `--ram-budget-mb` leaves after the
measured resident high-water page (VmHWM *after* the fixed payload and the
queries are resident) and a margin of 3 MiB plus, per worker, the LUT
(`m * kpq * 4` bytes), the centroid-accumulator row (`nlist * 4`), a 4 KiB
latency table, two top-k sets and a 256 KiB stack for every worker that was
spawned (the calling thread's stack was already counted). The structure
is validated once (the tool inspects it to size the queries, then hands it to
the reader), and the reader loads only the fixed payload. A budget that cannot hold the fixed payload and one block
pair per worker is refused before searching, with `budget.fits=0` and the
reason on stderr. `cache.hits`, `cache.misses` and `cache.evictions` report the
cache's behaviour, so a run on an index larger than the budget is provably
evicting rather than silently resident.

The cache capacity is evictable bytes. Every worker pins at most one block
pair while it scans a posting list: while a block is referenced its two
64 KiB-aligned views (or its one slot) are held and cannot be evicted, so
mapped bytes may exceed `budget.cache_mb` by those blocks' extents (a pair
plus at most 256 KiB each); every backend releases the calling worker's
previous pins before acquiring the next pair, so everything except the
workers' current pairs is always evictable. That overage is inside the
3 MiB margin, and the measured peak includes it.

The two backends plan admission differently: `pread` gets a slot count (each
slot holds the largest block pair) while `mmap` gets bytes, so the same
budget admits a different number of blocks and the counters can differ even
though the cache, its LRU and its eviction rule are one.

The tool prints `backend=`, `budget.*` and `cache.*` and the same `search.*`
keys as the resident path; the acceptance requires the six identity keys to be
equal across the three backends, `budget.fits=1`, `peak_rss_mb <=
--ram-budget-mb`, and positive hits, misses and evictions when the cache is
smaller than the index.

## 5c. The scan's two layouts and the kernels (Phase 4)

The file keeps the row-major `centroids` and `codebook` of section 5 and adds
no section: both loaders (the resident `PackedIndex` and the Phase 3 disk
reader) derive one transposed copy of each in memory after the single payload
read, and validate the originals as before:

```
centroids_scan[d * nlist + c]             = centroids[c * dim + d]
codebook_scan[(j * dsub + d) * kpq + c]   = codebook[(j * kpq + c) * dsub + d]
```

They exist only so eight AVX2 lanes can load eight adjacent values: one lane
needs `centroids_scan[d*nlist + c .. c+7]` for one `d`, and
`codebook_scan[(j*dsub+d)*kpq + c .. c+7]` for one `(j,d)`. The scalar kernel
reads the originals. The copies are a pure transpose of the payload the
loader already validated, so they need no rules of their own and the format
is unchanged; they cost `dim*nlist*4 + dim*kpq*4` bytes of RAM (256 KB at
100k, 640 KB at 1M), which the budget's fixed payload counts. Both copies
are allocated regardless of `--kernel`, so the budget and the identity
comparisons do not depend on the kernel choice.

Both kernels implement one contract: candidate distance `dist2` is the FP32 sum
`j = 0..m-1` of `lut[j][code]`, a LUT entry is the FP32 sum `d = 0..dsub-1`
of `(q[j*dsub+d] - codebook[..])^2`, and the top-k is ordered by
`(dist2, id)`. The scalar kernel of section 5a and its AVX2 twin produce
identical values on all six `search.*` identity keys (Phase 4's acceptance
checks them on all three backends at 1/2/4 workers), because a lane's eight
accumulators keep the same per-vector order and the merge is the same stable
sort.

The query-worker contract is per lane: lane `i` owns global queries
`[i*nq/threads, (i+1)*nq/threads)`, the per-query tables are folded in
query order afterwards, and the six identity keys do not depend on the
partition. `--threads 1` is the same code path. Worker stacks are explicitly
sized (256 KiB, inside the budget margin), each lane's counts are relaxed
atomics, and a lane error is reported with its lane number after every worker
joins.

The pinned cache is shared: a lane pins at most one block pair while it scans
a posting list, one entry table and one LRU serve both backends,
`cache_block` does not evict a pinned entry, and the budget's
plan adds a pair per worker (`3 MiB + threads*(LUT + nlist*4 + 4096 +
2*kMaxTopK*sizeof(Candidate)) + (threads-1)*256 KiB` on top of the measured
resident page), so the cache is correct under concurrency and inside
`--ram-budget-mb`. Validation is per
fill, so a poisoned block is rejected by whichever worker fills it first.

## 6. Errors

- Every loader fills a caller-owned `char[N]` buffer and returns false; no
  exceptions are used anywhere (`-fno-exceptions`).
- A short read, a short file, a bad magic, an out-of-range shape, a file size
  mismatch, or a poisoned subscript range is an error; nothing is silently
  clamped.
- `baseline_scan` exits `0` when Recall@k is 1.0, `1` when it is not, and `2`
  on a usage, load or budget error. The budget is decided from the `.vset` and
  `.igt` headers before any payload is read, so a too-small
  `--ram-budget-mb` refuses without allocating the corpus.
- `index_pack` exits `0` on success and `2` on a usage or validation error; it
  writes nothing unless the bundle passes validation, and removes a partial file.
- `ivfpq_search` exits `0` on success and `2` on a usage, load or budget error.
  Its resident budget is decided from the container table and the `.vset`/`.igt`
  headers before the index payload is read. A disk backend refuses a budget
  that cannot hold the fixed payload plus one block pair (`budget.fits=0`)
  after measuring the resident page, and reports the cache it derived, so the
  refusal is reproducible.
