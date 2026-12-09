// Out-of-core packed index reader (Phase 3, made thread-safe in Phase 4).
//
// The index is opened once and its structure validated from the header and the
// cluster index alone. The fixed payload (centroids, codebook, cluster index,
// plus the two scan-layout mirrors) stays resident because every query needs
// it; the per-cluster `codes` and `ids` blocks are the cache. One
// `BlockCache` (block_cache.h) holds that cache for both backends, so one
// entry table, one LRU, one pin set, one eviction loop and one resident
// accounting enforce the invariants for both; only the fill differs:
//
//   - `kPread`: one `pread` pair into a fixed slot per block pair; a hit
//     performs no read and the query path allocates nothing.
//   - `kMmap`: one read-only mapping per admitted block extent, 64 KiB
//     aligned and never past the file end, so a block that straddles two
//     64 KiB units is still one contiguous mapping. A mapping is reused
//     when a later block needs the same extent, so repeated probes are
//     hits. This host maps only at 64 KiB file-offset granularity.
//     `MADV_RANDOM` is advisory; `MADV_WILLNEED` is not used: it would
//     fault in pages the query does not scan.
//
// Concurrency: `--threads N` runs N query workers, each of which calls
// `cluster_block(cluster, lane, ...)` with its own lane id. Every call first
// releases that lane's pins, then pins the block it returns until the same
// lane asks for its next one; eviction only considers unpinned entries, so a
// block pinned by one worker can never be unmapped or overwritten by
// another. All bookkeeping (LRU order, the cluster map, mappings,
// statistics) is under one mutex, and the pread/mmap syscalls happen under
// it too; the scan itself is outside the lock. A pool of N workers needs at
// least N admitted block pairs, which the budget plan requires before the
// search.
//
// The budget is measured, not assumed: the resident high-water page after the
// fixed load is `budget.resident_bytes`; the cache is what is left after the
// margin (3 MiB of shared workspace + the per-worker LUT/accumulator arrays +
// one explicit stack per spawned worker), so resident + margin + cache is the
// budget exactly. A budget that cannot hold the fixed payload and one
// admitted block pair per worker is refused rather than honoured.
#pragma once

#include <cstddef>
#include <cstdint>
#include <mutex>

#include "ivfpq/backend.h"
#include "ivfpq/block_cache.h"
#include "ivfpq/index.h"
#include "ivfpq/io.h"
#include "ivfpq/mem.h"
#include "ivfpq/search.h"

namespace ivfpq {

struct BudgetPlan {
  uint64_t budget_bytes = 0;
  uint64_t fixed_bytes = 0;      // centroids + codebook + cluster index + mirrors
  uint64_t resident_bytes = 0;   // VmHWM after the fixed load
  uint64_t margin_bytes = 0;     // workspaces, per-worker arrays, worker stacks
  // The evictable capacity. While a block is referenced by a worker its
  // views are mapped (mmap) or its slot is held (pread) and cannot be
  // evicted, so resident bytes may exceed this by the pinned pairs (threads *
  // pair + at most 256 KiB, inside the margin).
  uint64_t cache_bytes = 0;
  uint64_t block_pair_bytes = 0;  // largest codes + ids block pair
  uint64_t max_codes_bytes = 0;    // largest block's codes: the pread ids offset
  uint64_t usable_bytes = 0;      // minimum admitted capacity for `threads` workers
  uint64_t slots = 0;             // pread slots, 0 for mmap
  uint32_t threads = 0;
  bool fits = false;
};

class DiskIndex final : public ClusterSource {
 public:
  DiskIndex() noexcept = default;
  ~DiskIndex() override = default;

  DiskIndex(const DiskIndex&) = delete;
  DiskIndex& operator=(const DiskIndex&) = delete;

  // Opens one persistent reader for the payload, takes the already validated
  // structure (the tool validates it once, to size the queries), loads the
  // fixed payload (including the scan-layout mirrors), measures
  // `budget.resident_bytes` from VmHWM and derives the cache. `budget_bytes`
  // is `--ram-budget-mb` in bytes; the payload the caller already holds counts
  // toward the measured resident bytes. `threads` is the number of query
  // workers that will call `cluster_block`. `kResident` is refused: the
  // resident backend loads the whole index and does not construct this reader.
  bool open(const char* path, Backend backend, uint64_t budget_bytes, uint32_t threads,
            IndexStructure structure, char* err, size_t err_cap) noexcept;

  uint64_t ntotal() const noexcept override { return structure_.ntotal; }
  uint32_t nlist() const noexcept override { return structure_.nlist; }
  uint32_t m() const noexcept override { return structure_.m; }
  uint32_t kpq() const noexcept override { return structure_.kpq; }
  uint32_t dsub() const noexcept override { return structure_.dsub; }
  uint32_t dim() const noexcept override { return structure_.dim; }
  const float* centroids() const noexcept override { return centroids_.get(); }
  const float* codebook() const noexcept override { return codebook_.get(); }
  const float* centroids_scan() const noexcept override { return centroids_scan_.get(); }
  const float* codebook_scan() const noexcept override { return codebook_scan_.get(); }
  uint32_t cluster_length(uint32_t cluster) const noexcept override {
    return structure_.clusters.get()[cluster].length;
  }
  bool cluster_block(uint32_t cluster, uint32_t lane, const uint8_t** codes,
                     const uint32_t** ids, uint32_t* length, char* err,
                     size_t err_cap) noexcept override;

  const DiskCacheStats& stats() const noexcept { return cache_.stats(); }
  const BudgetPlan& budget() const noexcept { return budget_; }

 private:
  bool load_fixed(char* err, size_t err_cap) noexcept;
  bool plan_budget(uint64_t budget_bytes, char* err, size_t err_cap) noexcept;
  bool setup_pread(char* err, size_t err_cap) noexcept;
  bool setup_mmap(char* err, size_t err_cap) noexcept;

  // The one value rule for a block's first fill; the flag lives in the cache.
  bool validate_once(uint32_t cluster, const uint8_t* codes, const uint32_t* ids,
                     uint32_t length, char* err, size_t err_cap) noexcept;
  // The block's cluster entry, or null when the posting list is empty.
  const ClusterEntry* locate(uint32_t cluster, uint32_t* length) const noexcept;
  bool pread_block(uint32_t cluster, uint32_t lane, const uint8_t** codes,
                   const uint32_t** ids, uint32_t* length, char* err,
                   size_t err_cap) noexcept;
  bool mmap_block(uint32_t cluster, uint32_t lane, const uint8_t** codes,
                  const uint32_t** ids, uint32_t* length, char* err,
                  size_t err_cap) noexcept;

  // The one miss protocol: a hit pins the entry, a miss reserves one, fills
  // it through the backend's `fill_loaded`/`fill_mapped`, discards it if the
  // fill fails and settles it otherwise. `start`/`bytes` describe the extent
  // (mmap) and `length` the posting list (pread).
  bool fetch(uint32_t cluster, uint64_t start, uint64_t bytes, uint32_t length,
             uint32_t lane, uint32_t* index, char* err, size_t err_cap) noexcept;
  bool fill_loaded(uint32_t cluster, uint32_t index, uint32_t length, char* err,
                   size_t err_cap) noexcept;
  bool fill_mapped(uint32_t index, uint64_t offset, uint64_t bytes, char* err,
                   size_t err_cap) noexcept;

  const char* path_ = nullptr;
  FileReader file_;
  IndexStructure structure_;
  AlignedBuf<float> centroids_;
  AlignedBuf<float> centroids_scan_;
  AlignedBuf<float> codebook_;
  AlignedBuf<float> codebook_scan_;
  Backend backend_ = Backend::kResident;
  uint32_t threads_ = 1;
  BudgetPlan budget_;
  // Guards every cache table, the mappings and the statistics. The scan runs
  // outside it; a returned block stays pinned until its lane calls again.
  std::mutex mutex_;
  BlockCache cache_;
};

}  // namespace ivfpq
