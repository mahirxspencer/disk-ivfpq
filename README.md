# disk-ivfpq

[![CI](https://github.com/mahirxspencer/disk-ivfpq/actions/workflows/ci.yml/badge.svg)](https://github.com/mahirxspencer/disk-ivfpq/actions/workflows/ci.yml)

Disk-backed IVF-PQ approximate nearest-neighbour search in C++20, sized so
that millions of high-dimensional embeddings can be searched inside a fixed
RSS budget (e.g. 256 MB) on machines without much RAM.

At 1M x 128 the packed index is 35.4 MB, and the Phase 3 tier searches it
inside a 20 MiB budget. At 677,305 x 384 real text chunks the packed index is
49.39 MB, and the same 20 MiB budget reaches 0.4825 Recall@10 at 3290 QPS in
one run on this host (section "Real corpus").

**Status: all four phases are implemented — scaffold, oracle generator, the
exact FP32 baseline, the cluster-major packer, in-memory IVF-PQ search with
asymmetric distance computation, the out-of-core `pread` + LRU and `mmap`
backends, AVX2 kernels with a query-worker pool over one pinned cache, the
three-way benchmark runner (exact FP32 / `mmap` / `pread` + LRU), and a C++
trainer (`index_train`) that turns an arbitrary corpus into a train bundle,
accepted at 20k and at the Phase 3 1M corpus. A real-corpus tier runs the same
tools on 677k VIBE text embeddings (section "Real corpus").**

A converter (`scripts/import_bundle.py`) moves a bundle's tables to and from
numpy, so tables trained by another tool can be packed and searched.

## Requirements

- Linux (or a POSIX environment such as MSYS2/Cygwin) with `g++ >= 11`,
  `-pthread`, and `pread`, `mmap`, `pthreads`, `sys/resource.h` and
  `/proc/self/status` for the measured budget.
- A CPU with AVX2 (the flags require `-mavx2`).
- GNU `make`, or CMake >= 3.20.
- `python3` with `numpy` for `scripts/gen_data.py`, the acceptance scripts and
  the converter; `h5py` for `scripts/import_vibe.py` (data preparation only —
  the engine itself never links Python).

This tree was built and run here with GCC 16.2.0 on MSYS2/Cygwin (x86-64 AVX2),
with both `make` and CMake. The engine is plain C++20 plus POSIX, so a
POSIX-target `clang++ >= 15` is expected to work, but it was not exercised:
this environment packages only native-Windows Clang targets, which lack
`std::aligned_alloc` and `sys/wait.h`.

## Build and run

```sh
make -j"$(nproc)"                     # or: cmake -B build-cmake && cmake --build build-cmake

python3 scripts/gen_data.py --out data/phase1 --vectors 100000 --dim 128
# data/phase1 is the 100k set these commands use; data/phase3 is the 1M set
# that the Phase 3 tier generates (section below, about 21 minutes).

# Train your own bundle; the generator is not the only source of one.
./build/index_train --vectors data/phase1/vectors.vset \
  --out data/phase1/mine.ivfpq --nlist 256 --m 16 --kpq 256 --seed 7
# Both trainers write the same container, and the packer and the search
# accept either (section "Trainer measured and design" below).

./build/baseline_scan --vectors data/phase1/vectors.vset \
  --queries data/phase1/queries.vset --gt data/phase1/groundtruth.igt \
  --train data/phase1/train.ivfpq --k 10 --ram-budget-mb 256

./build/index_pack --train data/phase1/train.ivfpq --out data/phase1/index.ivfpq

./build/ivfpq_search --index data/phase1/index.ivfpq \
  --queries data/phase1/queries.vset --gt data/phase1/groundtruth.igt \
  --nprobe 8 --k 10 --ram-budget-mb 256

# Out of core: the same index and arithmetic, through an LRU cache sized
# from the budget (CPU RSS instead of the whole packed file).
./build/ivfpq_search --index data/phase1/index.ivfpq \
  --queries data/phase1/queries.vset --gt data/phase1/groundtruth.igt \
  --nprobe 8 --k 10 --ram-budget-mb 12 --backend pread

# SIMD and query workers. The AVX2 kernels are the default (`auto` falls back
# to scalar without AVX2); `--repeat` reruns the query set in-process and
# reports the fastest and mean-CPU run, so a shared host cannot hide the
# difference.
./build/ivfpq_search --index data/phase1/index.ivfpq \
  --queries data/phase1/queries.vset --gt data/phase1/groundtruth.igt \
  --nprobe 8 --k 10 --ram-budget-mb 12 --backend pread \
  --kernel avx2 --threads 4 --repeat 20

# The three-way runner: exact FP32 and the two disk backends as three child
# processes, tabulated on Recall@10, QPS, p50/p99, peak RSS and bytes read.
./build/ivfpq_compare --index data/phase1/index.ivfpq \
  --vectors data/phase1/vectors.vset \
  --queries data/phase1/queries.vset --gt data/phase1/groundtruth.igt \
  --nprobe 8 --k 10 --threads 4 --ram-budget-mb 256 --exact-budget-mb 256

# Up to 100 rows behind one query, with both distances: `adc_dist` is what
# the index ranked by, `exact_dist` is the true FP32 distance to the same id.
# A rank-fusion demo reads this table to explain the order of its results.
./build/ivfpq_topk --index data/phase1/index.ivfpq \
  --vectors data/phase1/vectors.vset \
  --queries data/phase1/queries.vset \
  --k 100 --nprobe 8 --limit-queries 5
```

`scripts/phase1_check.sh` runs all of it: build, generate, verify the manifest
sizes/sha256 and the train-bundle table and values, then require
`scan.mean_recall == 1.000000` and `scan.max_abs_dist_err == 0`. It also
requires poisoned train bundles (out-of-range assignment, non-finite codebook,
and an out-of-range code when `kpq < 256`) and out-of-range flags or budgets to
be rejected.

`scripts/phase2_check.sh` packs `index.ivfpq`, verifies the canonical
page-aligned layout and its values in Python, runs the exact baseline and the
ADC search over an `nprobe` sweep, and recomputes ADC in numpy with the same
FP32 accumulation order and `(dist2, id)` tie-break as the C++ LUT and scan.
The C++ recall must equal that numpy oracle at **every** swept `nprobe` (so a
wrong number at one operating point cannot hide behind correct endpoints),
and at the first swept `nprobe >= nlist` it must equal the exhaustive ceiling
exactly. The whole acceptance then repeats on a sparse shape (1000 vectors
into 256 lists), where a posting list holds fewer than `k` candidates and the
scorer must report only retained slots. Poisoned indexes (premature or
non-page-aligned block, a length that breaks the canonical offsets, unsorted
ids, an id at or above `ntotal`, a NaN codebook, and an out-of-range code when
`kpq < 256`) and an impossible
budget must be rejected.

`scripts/train_check.sh` (or `make checktrain`) trains the fixed 20k x 128
corpus twice and requires the two bundles to be byte-identical, reads the
bundle back through the same loader the phases use, re-derives its centroids
from its own assignments (each exactly the float64 mean of the rows it names)
and its codes from its own codebook (each the sequential FP32 nearest entry),
packs and searches it, and requires Recall@k at `nprobe 8` and at the
exhaustive ceiling (absolute floors for its default shape; any other shape
keeps the bound both bundles share, a ceiling within 0.05 of the numpy
trainer's on the same corpus). It also trains a tie-heavy corpus
(`--noise 0`, 400 x 32 into 400 lists) where clusters stay empty, so the
reseeding and the final pass's keep-empty rule are exercised; it asserts the
printed plan bounds the measured peak; and it re-runs itself on a small
overridden shape, so the floor gate is a scripted case. Finally it refuses
bad flags, a shape against the corpus, an impossible budget and an unknown
flag, and accepts any uint64 seed (`--seed 0` included). When
`data/phase3/train.ivfpq` exists it then runs the same acceptance at 1M
(`BIG_TRAIN=auto` is the default; `1` requires the tier and `0` skips it), at
the shapes that bundle's own `params` section names, with seed 11 and a
1024 MB budget, because a trainer that has only seen 20,000 rows has not been
tested by a 488 MB payload or by float64 sums over a million rows. With
`data/phase3` present `make checktrain` is a ~100-minute run.

`scripts/phase4_check.sh` builds, packs `index.ivfpq` from the current train
bundle, and requires: scalar and AVX2 to agree bit for bit on all six
`search.*` identity keys on the resident, `pread` and `mmap` backends with
1/2/4 workers (and at nprobe 16); the one block cache to evict inside the
tight tile's budget with two workers, agree with the single-worker
reference and stay inside `--ram-budget-mb`; poisoned structures and values
to be rejected with four workers racing into the cache; invalid
`--threads`/`--kernel` values to be usage errors; and the runner to report
`compare.identity=1`, `compare.ok=1`, exact recall 1.0, positive byte counts
and peaks inside both budgets. Its two speed comparisons are paired: the
AVX2 kernel's process CPU time per query must be below the scalar kernel's,
and four workers' wall time below 0.75x of one worker's. The 1M tier (when
its data exists) requires one and four workers to agree on both backends.
Every measured number lands in `build/phase4_summary.txt`.

`scripts/topk_check.sh` (or `make checktopk`, which `make check` also runs)
runs `ivfpq_topk` over five queries and requires 500 TSV rows, ranks 1..100
in order, non-decreasing ADC distance, exact distances within 2e-6 of a numpy
recomputation, and the first 64 ids of every query to equal `ivfpq_search`'s
own `search.retained_checksum` at k=64. That last check is the point: the
tool asks for a deeper top-k than any benchmark tool, and the engine sizes a
workspace from its own capacity, so the acceptance proves the deeper path
ranks exactly like the production one. A second, 1k-vector run with
`--nprobe 1` requires fewer than 100 rows per query and a matching
`topk.short_queries`. It also rejects k=0, k=101, nprobe=0 and an unknown
flag.

```sh
bash scripts/phase1_check.sh                     # or: make check
bash scripts/train_check.sh                      # or: make checktrain
bash scripts/convert_check.sh                    # or: make checkconvert
```

`baseline_scan` exits `0` when Recall@k is 1.0, `1` when it is not, and `2` on
a usage, load, or budget error.

On Windows there is no WSL here (nested virtualisation is unavailable), so the
POSIX build runs under MSYS2: `pacman -S gcc make` in an MSYS2 shell, then
`make` there. The resulting binary links the MSYS2 runtime (`cygwin1.dll`),
so it must be run from an MSYS2 shell (or with `.../msys64/usr/bin` on
`PATH`), not from Git Bash. A Linux machine needs none of this.

The Windows Python install ships `python.exe`, not `python3`, so when
`python3` is not on `PATH` run the acceptance scripts as
`PYTHON=python bash scripts/phase1_check.sh`.

Useful generator shapes: `--dim 768 --m 32` for 768-dim embeddings,
`--vectors 1000000 --nlist 1024` for the Phase 3 scale test. `--nlist` and
`--kpq` must not exceed `--vectors`: every k-means cluster needs at least one
row, so the generator rejects those shapes instead of building empty centroids.

## Layout

```
include/ivfpq/
  format.h        on-disk structs, magics, section names (shared source of truth)
  io.h            pread-based FileReader, error helper
  mem.h           64-byte aligned allocation helper
  topk.h          fixed-capacity top-k heap, (dist2, id) order
  exact_scan.h    exact FP32 squared-L2 scan (reference)
  dataset.h       .vset / .igt header readers and loaders
  container.h     container header reader, writer, train-bundle validation
  backend.h       the resident | pread | mmap enum and its names
  index.h         packed index loader, canonical layout validation,
                  ClusterSource (the scan's view of a posting list)
  disk.h          out-of-core reader: measured budget, one cache, two fills
  kernel.h        scalar | AVX2 kernel selection and names
  scan.h          the query/worker scan over a ClusterSource: parallel
                  run, aggregate search keys and their printers
  search.h        ADC search workspace and query over a ClusterSource
  bench.h         shared latency percentiles and Recall@k scoring
  rss.h           VmHWM / VmRSS reader
  cli.h           tool argument structs + parsers
  train.h         the IVF-PQ trainer's API and working-set accounting
src/              the implementations (no exceptions, no RTTI)
tools/
  baseline_scan.cpp   Phase 1 exact FP32 reference
  index_pack.cpp      train bundle -> cluster-major index
  index_train.cpp     FP32 corpus -> train bundle (deterministic trainer)
  ivfpq_search.cpp    ADC benchmark: resident, pread and mmap backends
  ivfpq_compare.cpp   exact / mmap / pread as three children, one table
  ivfpq_topk.cpp      top-k rows per query (up to 100): ADC and exact distance
scripts/
  gen_data.py         oracle generator (numpy only)
  phase1_check.sh     Phase 1 acceptance
  phase2_check.sh     Phase 2 acceptance and sweep
  phase3_check.sh     Phase 3 acceptance: backend identity, evictions,
                      poisons, refusals, and the 1M tier when its data exists
  phase4_check.sh     Phase 4 acceptance: kernel/thread identity, speed,
                      budget under workers, poisons, and the runner
  train_check.sh      Trainer acceptance: determinism, exact re-derivation,
                      recall floors and refusals, at 20k and at 1M when its
                      data exists
  import_bundle.py    train bundle <-> numpy tables (the converter)
  convert_check.sh    Converter acceptance: round trip, pack, search, refusals
  topk_check.sh       ivfpq_topk acceptance: the 100-row table, its identity
                      with the production top 64, and short-list reporting
  fetch_vibe.sh       download one VIBE embedding dataset
  import_vibe.py      VIBE HDF5 -> vectors, queries, exact ground truth
  real_check.sh       real-corpus acceptance
docs/FORMAT.md        binary format specification
```

## Phase 1 measured (100k x 128, `--nlist 256 --m 16 --kpq 256`)

```
dataset.load_ms              19.0      (2.57 GB/s, warm page cache)
scan.qps                    122.2      (single thread, exact FP32, 200 queries)
scan.p50_ms / p99_ms          8.07 / 9.97
peak_rss_mb                  55.79     (the platform's peak resident page)
scan.mean_recall             1.000000  (200/200 queries perfect)
scan.max_abs_dist_err        0         (generator and scan are bit-identical)
```

These are one run on this machine; throughput is not stable across runs (69-121
QPS for the same build and data here, from page-cache and scheduler state), so
compare `scan.total_ms` rather than a single QPS figure.

## Phase 2 measured (same data)

`index.ivfpq` is 4.69 MB for 51.20 MB of FP32 vectors (10.9x smaller), packed
in one validation pass and one read of the bundle, with the values checked in
memory; the pack times move with the host and are not asserted. `index_pack`
lays out 256 page-aligned cluster blocks; 0.61 MB of `codes` and 1.80 MB of
`ids` are padding (the deliberate trade for one extent per posting list).
The table below is one snapshot: QPS moves with the host and page cache.

```
nprobe  clusters  recall    qps      p50_ms  p99_ms  scanned  peak_rss_mb
exact   -         1.000000   104.4    9.43    11.92   -        55.67
1       1         0.617000   20249    0.046    0.082   0.6%     11.13
2       2         0.660000   19896    0.049    0.078   1.3%     11.12
4       4         0.684000   13992    0.069    0.107   2.7%     11.12
8       8         0.696500    9499    0.103    0.177   5.5%     11.11
16      16        0.699500    6043    0.161    0.264   10.9%    11.12
32      32        0.699500    2814    0.351    0.582   21.7%    11.12
64      64        0.698000    1791    0.545    0.932   41.9%    11.12
256     256       0.698000     825    1.199    1.765   100%     11.18
```

## Phase 3 measured

The 100k index is 4.69 MB, so the tight tier budgets the measured resident
page plus 4 MiB (12 MiB on this host) and so leaves a cache smaller than the
payload on purpose: the resident high-water page after the fixed payload, the
structure and the queries is 7-9 MB on this host (it includes the runtime
baseline), the margin is 3 MiB plus every worker's LUT, centroid accumulator
row, top-k sets and stack, and the remainder is the cache (about 1-2 MB
here). That cache is evictable bytes: while a block is referenced its two
windows may map over it by at most a pair plus 256 KiB (inside the margin),
which the measured peak includes. The tier computes that budget from the
run's own `budget.resident_mb`, so a host whose runtime baseline differs does
not fail a correct engine; and the printed plan adds up,
`budget.resident_mb + budget.margin_mb + budget.cache_mb = budget.mb` in bytes.
Both disk backends stay bit-identical to the resident path on all six
identity keys (mean/min recall, perfect queries, the per-query hit checksum, the
retained-id checksum, the scanned count).

The README quotes only what the acceptance asserts, because every run rewrites
`build/phase3_summary.txt` and the cache counters and QPS move with the
host's measured resident page:

| check | guarantee |
| --- | --- |
| 100k tight tier (budget = measured resident + 4 MiB) | hits, misses and evictions all positive: the cache is smaller than the working set |
| 100k at 256 MiB | the cache holds the whole index: `cache.evictions=0` |
| 100k, sparse and 1M | the six `search.*` identity keys equal across resident, pread and mmap |
| 1M tier (20 MiB, 35.37 MB index, 1.27 MB fixed payload) | peak RSS inside the budget on both backends, evictions positive |
| impossible budget | `budget.fits=0`, exit 2 and the reason on stderr, before any posting list |

Both backends share one cache but not one admission rule: `pread` plans a
slot count (each slot holds the largest block pair) while `mmap` plans bytes,
so at the same budget the two can evict different numbers of blocks; the
tight tier requires evictions on both, not equal ones.

With `--ram-budget-mb 256` the cache holds the whole index, so neither
backend evicts and the identity keys still equal the resident path's; the
identical results there come from the same cached bytes, not from a
different scan. `scripts/phase3_check.sh` packs `index.ivfpq` from the
current `train.ivfpq` itself, so a stale index cannot pass; it also requires
poisoned structures (offset, length, unsorted ids, id >= ntotal) to be rejected
at open and poisoned values (a code >= kpq when `kpq < 256`, a NaN codebook) to
be rejected on the first fill, plus a budget that cannot hold one block pair to
be refused before the search and a budget above 2^44-1 MiB to be a usage error
at the flag: that byte count would wrap to a smaller cache, so `--ram-budget-mb`
is bounded by the largest 64-bit byte budget instead of being narrowed silently.
The script then repeats the identity on the sparse shape
(1000 vectors into 256 lists) and writes every measured number to
`build/phase3_summary.txt`.

The 1M tier is the headline case: a 35.37 MB index (1M x 128, `nlist 1024`,
`m 16`) with a 20 MiB budget and a 1.27 MB fixed payload. Generate it once
(about 21 minutes and 1.5 GB of
headroom) with
`python3 scripts/gen_data.py --out data/phase3 --seed 20260902 --vectors 1000000
--queries 200 --dim 128 --nlist 1024 --m 16 --kpq 256 --k 10 --quiet --force`;
`scripts/phase3_check.sh` then runs the tier automatically whenever that
train bundle exists (`BIG_GEN=0` disables it, `BIG_GEN=1` requires it). The
measured resident page is about 8 MB (structure + queries + fixed payload), so
the cache is about 9 MB and the index is more than three times the cache: it
must evict. `scripts/phase2_verify.py` recomputes the numpy ADC oracle at
nprobe 8 and at the exhaustive ceiling, and the two disk backends agree bit
for bit.

The 1M ceiling is 0.244 for 16-byte codes (the 100k case's 0.698 comes from
its own noise level: the ceiling is a property of the data, the code width
and the bundle's PQ codebook, not of the search), and the ADC scan reads only
`nprobe` of `nlist` lists per query, so it is far cheaper than the exact FP32
baseline at that recall cost. The trainer's own 1M bundle reaches 0.2565 at
the same width; its PQ codebook is different, which is the whole difference
at an exhaustive scan (see "Trainer measured and design").

In this sample `mmap` is slower than `pread` at 1M because every miss maps
and unmaps a view pair; the two remain identical, and the exact baseline's
494 MB peak in that run shows what the budget is protecting. The latest
per-run counters and QPS are in `build/phase3_summary.txt`.

The recall ceiling is the codes, not the search: exhaustive ADC (nprobe = nlist)
reaches 0.698, so nprobe 16-256 are within noise and buy latency, not recall.
At `nprobe = 1` the search serves orders of magnitude more QPS than the
exact baseline at 0.617 Recall@10; the counters are in
`build/phase3_summary.txt`, and they move with the host. Recall is **not
monotone** in nprobe: nprobe 16 reaches 0.6995,
above the exhaustive 0.698, because a smaller candidate set can retain a true
neighbour that a nearer approximate candidate displaces at full scan.

The ceiling is a property of the code width, not of the search: 16 bytes per
vector gives 0.698, and the same run at `--m 32 nlist 128` (32 bytes) gives a
measured 0.8125, verified the same way (0.604 at `nprobe = 1`, 0.8125 from
`nprobe 64` on, `--nprobe 256` clamps to 128, 13.7 MB peak RSS). Phase 2
verifies the mechanism against the ceiling; tuning recall is a data and
code-width question.

The default `--m 16` (16 bytes per 128-dim vector) and `--noise 0.35` were
chosen by hand, not by the tool: during default selection an exhaustive ADC
check measured ~0.69 Recall@10 at 16 bytes and ~0.82 at `--m 32`, i.e. the codes
are coarse but not hopeless. The tool does not ship that evaluator — measuring
approximate recall against this exact baseline is Phase 2's job.
`--intrinsic-dim` / `--synth-clusters` are the knobs that set how much local
structure the corpus has.

## Phase 4 measured

Kernel identity: scalar and AVX2 agree bit for bit on all six `search.*`
identity keys on all three backends at 1/2/4 workers (and at nprobe 16), and the
two disk backends still agree with each other; `build/phase4_summary.txt`
records the check as `kernel/thread identity: ...`. The AVX2 kernel changes only
the order of independent additions: one vector's sum over subspaces stays
`j = 0..m-1` in FP32, and the per-lane candidates are merged by
`(dist2, id)`, the scalar order. The scalar kernel reads the cluster-major
codes and ids; the AVX2 kernel reads transposed copies of the two fixed
matrices, which both loaders derive in memory after the one payload read
(the file keeps section 5's row-major layout):

```
centroids_scan[d * nlist + c]                  = centroids[c * dim + d]
codebook_scan[(j * dsub + d) * kpq + c]        = codebook[(j * kpq + c) * dsub + d]
```

Those mirrors cost 128 KB plus 128 KB at 100k and 512 KB plus 128 KB at 1M
inside the fixed payload (0.50 MB and 1.27 MB with the originals and the
cluster index), and they are what lets eight lanes load eight contiguous
values instead of eight rows 131 KB apart.

Measured on this shared laptop, 100k x 128, nprobe 8, 200 queries. Absolute
times move with the host, so the README quotes the relations the acceptance
asserts rather than thresholds a run could fall outside:

- AVX2's mean process CPU time per query is below the scalar kernel's;
- four workers' best wall time is below 0.75x one worker's.

The acceptance compares CPU µs/query for the kernels (time spent descheduled
cannot inflate it) and wall time for the workers (that is what a pool divides).
Every configuration is measured five times, alternating scalar, AVX2 and four
workers within each round, so a busy minute cannot be attributed to one kernel,
and the acceptance compares the best of each. The wall ratio is weaker than
the CPU ratio because every query still pays the LUT and the resequencing of
the block boundary (and four physical cores are shared with whatever else is
running), so four workers come out a few times one, not four. The latest
run's measured numbers are in `build/phase4_summary.txt`, which every
Phase 4 run rewrites.
A run short enough that the process CPU clock never ticks (this platform's
clock has 15.6 ms resolution) prints zero CPU time with
`search.cpu_measured=0`, which says the zero is below the clock's resolution,
not that the scan took no time.

The tight tier (budget = measured resident page + 4 MiB, 12 MiB on this host)
with 2 workers still evicts on both backends (`cache.evictions` positive),
still agrees bit for bit with the single-worker reference, and keeps both
workers' pinned blocks and stacks inside the budget (the measured
`peak_rss_mb` is asserted against `--ram-budget-mb`). Validation is per
fill, so a poisoned block is rejected by whichever worker fills it first;
the acceptance uses four workers racing into the cache, not one.

The three-way runner (100k, nprobe 8, 4 workers, 256 MiB budgets; the two
disk children are forked so each mode's own peak is meaningful). It prints
one row per mode: `mode`, `threads`, `kernel`, `recall`, `QPS`, `p50_ms`,
`p99_ms`, `peak_rss_mb`, the row's own byte counter (`bytes_read` for the
exact and `pread` rows, `bytes_mapped` for `mmap`) and the cache counters. The
run's numbers are in `build/phase4_summary.txt`; every run rewrites that file,
and QPS and latencies move with the host.

Read and mapped are separate measurements, not one "bytes read": the exact
row reads the whole 51.32 MB FP32 corpus; `pread` copies 1.89 MB of the
4.3 MB codes+ids payload into a reused slot pair; `mmap` maps 7.47 MB for
the same blocks because every extent is rounded out to whole 64 KiB windows
(and a mapped page is not a read syscall). `pread` served over two orders of
magnitude more QPS than the exact row at the same recall as `mmap`, and 2-3
times `mmap`'s in recent runs; `mmap`'s p99 was 7-10 times `pread`'s across
those runs because a miss maps and unmaps two windows while `pread` copies
one block pair into a slot. `compare.identity=1` requires the
two disk rows to agree on all six keys, and `compare.ok=1` requires the
exact row to be perfect and inside its budget. The runner also requires every
column it prints — recall, QPS, p50, p99, peak RSS, threads and the row's own
byte counter — so a child that omits one cannot pass with a default value.
The six-key list itself has one owner, `tools/ivfpq_compare.cpp`:
`--identity-keys` prints it and both acceptance scripts read it, so the runner
and its checks cannot drift onto different keys.

The 1M tier (20 MiB budget, 4 workers) stayed identical to one worker on
both backends, with a peak a few MB larger through `pread` than through
`mmap` (each run's own numbers are in `build/phase4_summary.txt`): the
difference buys the shared cache's capacity, not different arithmetic.
`pread` needs a slot pair per pinned block; `mmap` keeps read-only views that
the measured peak includes while they are mapped. A stronger opt-in tier,
`BIG_BUDGET_MB=14 bash scripts/phase4_check.sh`, runs the same data with 4
workers and a 1.95 MB cache (an order below the 35.37 MB index); it is
bit-identical on all six identity keys with positive evictions on both
backends.

### The runner at 1M (one run on this laptop)

The same runner on the Phase 3 corpus (1M x 128, nprobe 8, 4 workers,
20 MiB for the two disk rows and 1024 MB for the exact row). The exact row
is the single-threaded baseline and loads the whole 512 MB corpus; the disk
rows search the 35.37 MB index. One run: the same 100k exact row measured
69-121 QPS across runs, so QPS and latencies move with the host and the page
cache.

| mode | recall | QPS | p50 ms | p99 ms | peak RSS MB | bytes (read / mapped) | evictions |
| --- | --- | --- | --- | --- | --- | --- | --- |
| exact FP32 | 1.000000 | 11.6 | 85.257 | 102.274 | 495.37 | 512,118,400 read | 0 |
| `mmap` | 0.244000 | 332.5 | 10.970 | 23.859 | 11.09 | 225,771,520 mapped | 2388 |
| `pread` + LRU | 0.244000 | 3896.8 | 0.833 | 3.029 | 15.54 | 53,240,220 read | 876 |

`pread` served about 336 times the exact scan's QPS at 0.244 recall, inside
16 MB of RSS. `mmap` was slower here for the reason the 100k run shows: it
maps the padded, 64 KiB-rounded block extent and remaps a view per fill, so
it churned through more evictions than `pread`, which copies only the logical
codes and ids into a pooled slot. The two disk rows still agree on all six
identity keys (`compare.identity=1`), and the exact row is perfect
(`compare.ok=1`).

## Trainer measured and design

`scripts/train_check.sh` (`make checktrain`) is the trainer's acceptance. On
the fixed 20k x 128 corpus (`nlist 64`, `m 16`, `kpq 256`, seed 11) two runs
write byte-identical bundles (`sha256`), and the bundle is re-derived from
its own tables: every centroid is exactly the float64 mean of the rows its
assignment names, and every code is the sequential FP32 nearest codebook
entry (the scans' arithmetic), so nothing about it is a statistical claim.
The same trainer on the Phases 1-2 corpus (100k x 128, `nlist 256`, `m 16`)
writes a 2.27 MB bundle in 52.2 s here (15 IVF passes, 160 PQ passes,
objective 0.9499, 72.8 MB planned working set) that the loader, the packer
and the search all accept; the search's Recall@10 at `nprobe 8` is 0.6755 on
this data, against the numpy trainer's 0.6965 on the same corpus.

On the Phase 3 corpus the same acceptance takes 46.96 minutes of training per
run here: 1,000,000 x 128 rows into 1024 lists, 16 x 8-bit subspaces, seed 11.
Two runs write byte-identical 20.67 MB bundles (`sha256
b921e171f999e3778a2823948771f2bd27811ab27f1a7c16e672db6bbbef5dbb`), 15 IVF
passes and 160 PQ passes each, `ivf_objective` 0.749420492 and `pq_objective`
0.0202679558, and the header plan is 579.39 MB inside the 1024 MB budget.
The bundle re-derives the same way it does at 20k: all 1,024 centroids are
the float64 means of their assigned rows and all 16 million codes are the
sequential FP32 nearest entries of the 16 x 256 x 8 codebook, recomputed in
numpy from the 488 MB (512,000,000 bytes) corpus. Packed at 35.40 MB (14.5x
smaller than that FP32 payload) it reaches 0.2565 Recall@10 at `nprobe 8`
and at the 1024-list ceiling, against the numpy trainer's 0.244000 on the
same corpus. Both are inside the tier's 0.05 gate. The 0.0125 gap is the two
trainers' PQ codebooks (and the codes they produce) at the same code width:
at `nprobe = nlist` every list is scanned, so the IVF centroids never enter
the distance.

The resident meter is not quoted at this size: MSYS2's `/proc/self/status`
has no `VmHWM`, and its `ru_maxrss` follows trimmed resident pages, so the 1M
run prints 42.30 MB where the platform's own working-set counter for the same
process reached 535 MB (measured from outside while it trained). What the
tier asserts is the plan: 579.39 MB decided from the corpus header before the
payload is read.

The schedule is `scripts/gen_data.py`'s: k-means++ initialisation, up to
`--iterations` Lloyd passes with farthest-point reseeding of empty clusters,
then one final assignment/mean pass — the one the bundle is built from. That
last pass is what survives FP32 ties: a row can be one rounding away from
the tie between two centroids, so "assignments are nearest to the stored
centroids" is a property of each pass, not of the stored pair (the oracle
caps its passes partly for the same reason); the stored pair's property is
that each centroid is the mean of its own rows. The PQ codebook is trained
per subspace on that subspace's raw coordinates, as the oracle does (it does
not train on IVF residuals), and the codes are the per-subspace nearest
entries.

Determinism is SplitMix64 seeded by `--seed` (the oracle's numpy PCG64
stream is not reproduced across languages), sequential FP32 for every
assignment, code and objective, and double-precision cluster sums in row
order; the numpy oracle's expanded distance formula rounds differently, so
the two pick different centroids — the trainer is checked against itself
exactly, and against the oracle on recall. The trainer holds the whole
corpus, so `--ram-budget-mb` must cover it plus `training_bytes` (the four
output tables, the subspace copy and PQ labels, the larger of the IVF and
PQ k-means scratches, and the empty-cluster order) plus 16 MB of loader; a
corpus that cannot fit is refused from the header before it is read, like
the Phase 1 baseline.

## Converter

`scripts/import_bundle.py` moves a train bundle's tables to and from numpy, so
tables trained by another tool can be packed and searched. `export` writes
`centroids.npy` (float32, `nlist x dim`), `codebook.npy` (float32,
`m*kpq x dsub`), `assignments.npy` (uint32, `ntotal`), `codes.npy` (uint8,
`ntotal x m`) and `params.json`; `import` reads the same names and writes the
bundle. The import validates every shape and value the C++ loader checks
(dtypes, `dim % m`, `kpq` in 1..256, assignments below `nlist`, codes below
`kpq`, finite centroids and codebook), so a table set either matches
`docs/FORMAT.md` or is refused with the reason.

```sh
python3 scripts/import_bundle.py export --bundle data/phase1/train.ivfpq --out-dir tables
python3 scripts/import_bundle.py import --out tables/train.ivfpq --tables tables
```

`scripts/convert_check.sh` (`make checkconvert`) is its acceptance: it exports
a bundle, imports it back, and requires the imported bundle to be
byte-identical; it packs both and requires identical index bytes, searches the
imported one, imports a table set with no `params.json`, and refuses a wrong
dtype, a wrong shape, an out-of-range assignment, an out-of-range code, a
non-finite centroid, a missing file and a `params.json` that disagrees with the
arrays.

The converter reads numpy tables, not another tool's index file; the Roadmap
explains why a reader for a specific format is out of scope.

## Real corpus (VIBE embeddings)

The synthetic corpora make every number checkable, but recall on synthetic data
says little about real embeddings. This tier uses one public VIBE dataset,
`yahoo-minilm-384-normalized`: 677,305 Yahoo Answers text chunks embedded with
MiniLM at 384 dimensions, plus 1,000 test queries, of which the tier uses the
first 200 (the importer default). Its rows are unit length, so squared-L2
ranking is cosine ranking. It is the fit-sized text set: the 1.34M x 768 arXiv
file (`scripts/fetch_vibe.sh arxiv-nomic-768-normalized`) needs 4.1 GB for the
FP32 exact row and does not fit this host's 8 GB next to the trainer. `h5py` is needed by the importer only; the engine
never links Python.

```sh
bash scripts/fetch_vibe.sh        # 1.04 GB; a no-op when already complete
python3 scripts/import_vibe.py \
  --hdf5 data/real/vibe/yahoo-minilm-384-normalized.hdf5 --out data/real
./build/index_train --vectors data/real/vectors.vset --out data/real/train.ivfpq \
  --nlist 1024 --m 32 --kpq 256 --seed 11 --ram-budget-mb 2048
PYTHON=python bash scripts/real_check.sh        # or: make checkreal
```

`import_vibe.py` writes the `.vset`/`.igt` files with the generator's own
writers. Its exact Top-10 uses the scan's arithmetic (sequential FP32 `cumsum`
over the dimension) in 32,768-row blocks, so the ground-truth pass never builds
a full corpus-minus-query array (the importer still holds the one payload it
writes); this file took 17 minutes. The importer also cross-checks against
VIBE's own cosine Top-10: 1,999 of the 2,000 ids are ours, and one id differs
between the two lists. The trainer held the 992 MiB corpus and planned
1085.79 MB (992.15 MB payload, 77.64 MB workspace, 16 MB loader);
`--ram-budget-mb 2048` accepted it, and 15 IVF passes plus 320 PQ passes took
124.6 minutes.

The exact baseline reports Recall@10 = 1.000000 and `scan.max_abs_dist_err = 0`
(2.4 QPS, 425.7 ms p50, 998.02 MB peak in its gate run): the ground truth is
the engine's own arithmetic on real rows, not a third party's distances. The
runner's exact child measured 3.9 QPS in the table below; QPS moves with the
page cache.

`scripts/real_check.sh` (`make checkreal`) is the acceptance: the exact
baseline must be perfect with a zero distance error; the resident, `pread` and
`mmap` backends must agree on the six identity keys at nprobe 8 and 16 with
four workers; a budget of the measured resident page plus 8 MiB must evict
(misses and evictions positive) and keep peak RSS inside it; and the runner
must report `compare.identity=1` and `compare.ok=1`. In this run the measured
page was 10.96 MB, so the tier ran at 19 MiB; both caches evicted and stayed
inside the budget, and the latest counters are in `build/real_summary.txt`.

One run of the three-way runner at nprobe 8, four workers, a 20 MiB disk
budget and a 2048 MB exact budget:

| mode | recall | QPS | p50 ms | p99 ms | peak RSS MB | bytes (read / mapped) | evictions |
| --- | --- | --- | --- | --- | --- | --- | --- |
| exact FP32 | 1.000000 | 3.9 | 255.917 | 293.062 | 998.17 | 1,040,663,680 read | 0 |
| `mmap` | 0.482500 | 257.8 | 13.842 | 33.575 | 11.91 | 225,771,520 mapped | 2908 |
| `pread` + LRU | 0.482500 | 3290.1 | 1.060 | 2.409 | 15.32 | 35,324,424 read | 1303 |

`pread` served 843.6 times the exact scan's QPS at 0.4825 Recall@10 inside
15.32 MB of RSS, against the exact row's 998.17 MB: the exact row reads the
whole 1.04 GB corpus, the disk rows search the 49.39 MB packed index. That
index is 2.4 times the 20 MiB budget, so both caches evict. `mmap` moved
225.8 MB for the same answers because it maps whole 64 KiB windows; `pread`
copied 35.3 MB into its slots, and the two still agree on every identity key.

The nprobe sweep (`pread`, 20 MiB) shows where the recall comes from:

| nprobe | recall | QPS | p50 ms | p99 ms | scanned per query | peak RSS MB | evictions |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | 0.330000 | 11704.7 | 0.335 | 0.634 | 0.11% | 14.54 | 80 |
| 8 | 0.482500 | 3419.5 | 1.018 | 2.703 | 0.82% | 15.36 | 1299 |
| 32 | 0.514500 | 955.7 | 3.960 | 10.131 | 3.21% | 15.70 | 5423 |
| 128 | 0.526500 | 266.7 | 14.665 | 22.486 | 12.58% | 15.97 | 21815 |
| 1024 | 0.527500 | 35.9 | 111.065 | 125.744 | 100% | 16.11 | 179110 |

The ceiling is 0.5275 for 32-byte codes on this data. nprobe 8 reaches 91% of
it while scanning 0.82% of the rows; nprobe 32 reaches 97.5% at 3.2%, and a
full scan adds 0.013 recall for 27 times the query time. As in the synthetic
tier, the codes are the ceiling, not the list count.

## Phase 1 design decisions

- **The reference is exact and single-threaded.** `baseline_scan` loads the
  whole FP32 set, scans every vector for every query and reports Recall@10,
  QPS, P50/P99 and peak RSS. It is the correctness oracle for Phases 2–4, so
  its arithmetic is kept reproducible: one FP32 accumulator, sequential over the
  dimension, and the generator computes ground truth with `np.cumsum` in the
  same order, so `scan.max_abs_dist_err` is exactly 0.
- **Determinism everywhere.** Seeded numpy generator; k-means++ with a seeded
  RNG; deterministic empty-cluster reseeding (farthest current points, stable
  order); tie-breaking by `(dist2, id)` in both languages.
- **The budget is decided before anything is allocated.** `--ram-budget-mb`
  defaults to 256; the tool reads the `.vset`/`.igt` headers first, reports the
  planned working set (payload + 16 MB of loader, top-k, latency-table and stdio
  overhead), and refuses *before* reading a payload when the Phase 1 FP32
  footprint exceeds the budget — exactly the case Phase 3's out-of-core index
  exists for. On the 100k-vector corpus that refusal happens without ever
  allocating the 51 MB corpus.
- **Format first.** `docs/FORMAT.md` is the contract, not a description; the
  generator and the loader both implement it, and `baseline_scan --train`
  validates the container table, the section flags, the train-bundle kind, the
  shapes and the subscript values so Phase 2 cannot start from a broken spec.
- **No hidden allocation in the hot path.** The top-k sets, the LUT and the
  latency table are allocated once per run; `TopK::push` and the search query
  only touch those pre-allocated arrays. The query path performs no
  allocation and, in Phase 2, no system call.
- **The packer moves the layout, not the math.** `index_pack` reorders codes and
  ids into page-aligned cluster blocks and writes a canonical `cluster_index`;
  the loader recomputes every offset from the lengths, so a corrupted table is
  rejected instead of read out of bounds. The index format is the contract.
- **Validation precedes the budget, which precedes the payload.**
  `ivfpq_search` validates the index structure (header, cluster layout)
  first, decides the budget from the container table and the `.vset`/`.igt`
  headers, and only then reads the payload once. Only the 4 KB
  header and the 4 KB cluster index (256 lists) are read twice; no payload
  byte is read twice, and nothing is allocated before the budget passes.
- **One owner per cross-check.** `baseline_scan` and `ivfpq_search` load their
  queries and exact truth through one `load_query_set` (`src/dataset.cpp`), so
  the dim/nq/k/id/order checks exist once; Phase 1's numbers were re-verified
  unchanged after that refactor.
- **ADC is verified against numpy, bit for bit.** The LUT entry is the FP32 sum
  over `dsub` in order and the vector distance is the FP32 sum over subspaces
  in order. `np.cumsum(diff*diff, dtype=f32)` in numpy has the same sequence
  of roundings, so the acceptance script's exhaustive-ADC result and the C++
  result at `nprobe = nlist` agree exactly, not approximately.

## Phase 4 design decisions

- **AVX2 is bit-identical by construction, not by tolerance.** Every lane keeps
  one vector's sequential FP32 sum over the subspaces, the LUT entries are
  computed in the scalar order, and the per-lane top-k leaves are merged in
  `(dist2, id)` order; the kernel chooses instructions per lane, never the set
  of candidates or the order of a reduction. The acceptance compares the six
  identity keys exactly; it does not compare a distance tolerance.
- **Both scan layouts exist, and both are in memory.** The scalar kernel
  reads the cluster-major codes and ids; the AVX2 kernel reads two
  transposed copies of the fixed matrices, derived by both loaders from the
  validated payload. The format is unchanged and the copies have no rules of
  their own because a transpose cannot disagree with its source. Both are
  allocated regardless of `--kernel`, so the budget cannot depend on the
  kernel; their 640 KB at 1M is the budget price of contiguous lane loads.
- **One cache, many workers.** Both disk backends use one cache: one entry
  table, one LRU, one pin set and one eviction loop; only the fill differs (a
  `pread` copy into a pooled slot, or a mapping of the block extent). Each
  lane pins at most one block pair, eviction skips pinned blocks, and the
  budget plans for `threads` pairs plus the workers' 256 KiB stacks, so the
  cache is correct under concurrency rather than per thread. Validation runs
  once per cluster on its first fill, so a poisoned block is rejected by
  whichever worker fills it first.
- **CPU time for kernels, wall time for threads.** The kernels are compared on
  process CPU time per query, which descheduling and a shared host cannot
  inflate; the workers are compared on wall time, because a pool divides wall
  time. Configurations are interleaved and repeated five times in one process,
  so the comparison is paired and the README quotes the asserted relations,
  not per-run numbers.
- **The runner forks.** Each mode is a child process, so `peak_rss_mb` is that
  mode's own high-water page: three modes in one address space would report
  the maximum of the three (VmHWM is monotone). The parent copies each child's
  stdout into one table, checks the two approximate rows' identity and the
  exact row's perfect recall, and prints `compare.*`; `compare.ok` is the
  pass/fail bit.

## Roadmap

All four phases are implemented, and Phase 4's scope is the roadmap they
shared: AVX2 LUT construction and accumulation, the query-worker pool, and the
runner comparing brute-force FP32, `mmap` IVF-PQ and `pread`+LRU IVF-PQ on
Recall@10, P50/P99 latency, peak RSS and bytes read.

The trainer was the other open item (training used to be the generator's
numpy-only job); `index_train` covers it, and the acceptance holds it to
byte-level determinism and re-derivable tables at 20k and at Phase 3's 1M
corpus. The converter is `scripts/import_bundle.py`: it moves a bundle's
tables to and from numpy, and the acceptance requires the round trip to be
byte-identical. That is the supported import path: a tool with its own index
can export the four tables with its own API and import them. A reader for
another tool's index file is out of scope: those files are written by that
tool's own serialization code, not by a published format the engine could
hold to the same exactness rule.

The real-corpus tier (section "Real corpus") is one public VIBE dataset, not a
hybrid search engine: BM25 + RRF fusion and an HNSW baseline are out of scope,
because they measure another system's ranking and graph search, not this
engine's out-of-core exactness.

## License

MIT. See `LICENSE`.
