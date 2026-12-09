// IVF-PQ search with asymmetric distance computation (ADC).
//
// Per query:
//   1. squared L2 from the query to every IVF centroid (FP32, per-centroid
//      accumulation order),
//   2. the `nprobe` nearest clusters by (dist2, id),
//   3. a `m x kpq` lookup table: entry (j, c) is the squared L2 from the
//      query's subspace j to codebook entry c, accumulated in FP32 over dsub,
//   4. a scan of those clusters' posting lists, obtained through a
//      `ClusterSource`: the approximate squared L2 is accumulated over
//      subspaces in FP32, in the same order the generator's numpy oracle
//      uses, so both agree bit for bit,
//   5. a top-k by (dist2, id).
//
// Two kernels implement those five steps. The scalar kernel is the Phase 2
// arithmetic verbatim, over the row-major fixed payload. The AVX2 kernel reads
// pre-transposed copies of the centroids and the codebook and runs eight
// independent accumulators at once; every lane still performs the scalar
// sequence of roundings, so both kernels produce identical `float` distances
// (the acceptance compares all six per-query checksums). The posting-list
// accumulation vectorizes eight candidates per iteration with a byte gather,
// again with one sequential accumulator per candidate.
//
// Every buffer is allocated once in `prepare_search`, per worker. The query
// path performs no allocation, and with a resident source no system call; a
// disk source performs I/O only on a cluster miss. A workspace belongs to one
// worker (`lane`): with `--threads N` each worker gets its own workspace and
// the shared source is told which lane is asking, so the disk cache can pin
// that lane's block until its next request.
#pragma once

#include <cstddef>
#include <cstdint>

#include "ivfpq/index.h"
#include "ivfpq/kernel.h"
#include "ivfpq/mem.h"
#include "ivfpq/topk.h"

namespace ivfpq {

// A worker's stack is sized explicitly so the RAM plan can count it instead of
// inheriting an 8 MiB default per thread.
inline constexpr uint64_t kWorkerStackBytes = 256 * 1024;
inline constexpr uint32_t kMaxSearchThreads = 64;

struct SearchConfig {
  uint32_t k = 10;
  uint32_t nprobe = 8;
};

struct SearchWorkspace {
  TopK clusters;                    // nprobe best centroids
  TopK topk;                        // k best vectors
  AlignedBuf<float> lut;            // m * kpq
  AlignedBuf<float> cluster_dists;  // nlist, AVX2 centroid accumulators
  uint32_t lane = 0;                // this worker's slot in the shared source

  SearchWorkspace(uint32_t cluster_capacity, uint32_t k, uint32_t lane) noexcept
      : clusters(cluster_capacity), topk(k), lane(lane) {}
};

// Allocates the LUT and the centroid accumulator array and verifies the top-k
// sets. `nprobe` is clamped to nlist.
bool prepare_search(const ClusterSource& source, const SearchConfig& config,
                    SearchWorkspace* workspace, char* err, size_t err_cap) noexcept;

// Fills `workspace->topk` (sorted) for one query and returns false only on an
// I/O error from a disk source. `workspace->clusters` ends sorted by
// (dist2, id) and holds the probed clusters. The source is not const because
// admitting a block mutates the cache.
bool search_query_adc(ClusterSource& source, const float* query, const SearchConfig& config,
                      Kernel kernel, SearchWorkspace* workspace, char* err,
                      size_t err_cap) noexcept;

// Number of vectors in the posting lists the last query probed.
uint64_t probed_vectors(const ClusterSource& source, const SearchWorkspace& workspace) noexcept;

}  // namespace ivfpq
