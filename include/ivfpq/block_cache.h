// The one block cache shared by the disk reader's two backends.
//
// It owns the entry table, the LRU order, the per-lane pins, the resident
// byte accounting, the counters, the cluster -> entry table, the first-fill
// validation flags and the pooled pread slots. A backend only fills an entry
// and reports it (`mark_loaded`, `mark_mapped`), so every invariant is
// enforced here rather than re-derived by each fetch: an unpinned entry is
// never taken, an entry with `refs > 0` is never dropped or remapped, and
// resident bytes are exactly the sum of the live entries' sizes.
#pragma once

#include <cstddef>
#include <cstdint>

#include "ivfpq/mem.h"

namespace ivfpq {

struct DiskCacheStats {
  uint64_t hits = 0;
  uint64_t misses = 0;
  uint64_t evictions = 0;
  uint64_t reads = 0;          // pread calls: two per miss
  uint64_t bytes_read = 0;     // bytes actually read through pread
  uint64_t bytes_mapped = 0;   // bytes mapped in admitted views (mmap backend)
  uint64_t resident_bytes = 0;  // used slot bytes / mapped view bytes
  uint64_t capacity_bytes = 0;
  uint64_t peak_resident_bytes = 0;
};

class BlockCache {
 public:
  // One cache entry:
  //   - `kLoaded` (pread): `buf` holds a block pair (codes at 0, ids at
  //     `max_codes()`), `bytes` the slot size and `cluster` the posting list
  //     it holds;
  //   - `kMapped` (mmap): `addr` maps `bytes` bytes at the 64 KiB-aligned
  //     file `offset`.
  // `bytes` is the entry's resident size and `refs` the number of lanes
  // currently scanning it; a pinned entry is never dropped or remapped.
  struct Entry {
    enum class State : uint8_t { kFree, kLoaded, kMapped };
    uint8_t* buf = nullptr;      // pread: the pooled slot
    void* addr = nullptr;        // mmap: the mapping
    uint64_t offset = 0;         // mmap: 64 KiB-aligned file offset
    uint64_t bytes = 0;          // resident size: slot bytes or mapped bytes
    uint32_t cluster = 0;        // kLoaded: the posting list held
    uint32_t refs = 0;
    uint32_t prev = 0;
    uint32_t next = 0;
    State state = State::kFree;
  };
  // The table and LRU sentinel; also the "no cluster" marker (nlist is
  // bounded well below it).
  static constexpr uint32_t kNoEntry = 0xFFFFFFFFu;
  // A lane pins one block pair: two views for mmap, one slot for pread.
  static constexpr uint32_t kPinsPerLane = 2;

  BlockCache() noexcept = default;
  ~BlockCache();

  BlockCache(const BlockCache&) = delete;
  BlockCache& operator=(const BlockCache&) = delete;

  // Allocates `capacity` entries, the per-lane pins, the cluster -> entry
  // table and the first-fill flags for `nlist` lists and, when `slot_bytes`
  // is non-zero, `capacity` pooled slots of that size. `budget_bytes` is the
  // evictable capacity the eviction loop maintains; `path` is only used in
  // error messages.
  bool init(uint32_t capacity, uint32_t nlist, uint32_t threads, uint64_t slot_bytes,
            uint64_t max_codes_bytes, uint64_t budget_bytes, const char* path, char* err,
            size_t err_cap) noexcept;

  const Entry& at(uint32_t index) const noexcept { return entries_[index]; }
  // The fill's destination in the cache's pooled storage; writing the block
  // there breaks no invariant because the entry is not yet live.
  uint8_t* slot_buffer(uint32_t index) noexcept { return entries_[index].buf; }
  const DiskCacheStats& stats() const noexcept { return stats_; }
  DiskCacheStats& stats() noexcept { return stats_; }
  uint64_t max_codes() const noexcept { return max_codes_bytes_; }

  // The first fill of a cluster is the only one that checks the block's
  // values (the file is immutable), so this flag has one owner here.
  bool validated(uint32_t cluster) const noexcept { return validated_.get()[cluster] != 0; }
  void mark_validated(uint32_t cluster) noexcept { validated_.get()[cluster] = 1; }

  // Releases the pins this lane took on its previous request.
  void release_lane(uint32_t lane) noexcept;
  void miss() noexcept { ++stats_.misses; }
  // The hit path: count, move to the front and pin. A lane pins at most one
  // block pair, so after `release_lane` this cannot fail.
  void hit(uint32_t lane, uint32_t index) noexcept;
  // A fresh or dropped entry, or (when `used_` is at capacity) the least
  // recently used unpinned one. A failed fill leaves its entry free but
  // linked, so a slot is never lost behind `used_`.
  bool reserve(uint32_t* index, char* err, size_t err_cap) noexcept;
  // Settles a filled entry: pin, move to the front, count it as resident
  // and evict unpinned entries while the cache is over its budget.
  void settle(uint32_t index, uint32_t lane) noexcept;
  // For a failed fill: free the entry but keep its slot reusable.
  void discard(uint32_t index) noexcept;
  // The fill ends: the entry is live and counted as resident from now on.
  // Both are called by the reader, which owns the fill itself.
  void mark_loaded(uint32_t index, uint32_t cluster) noexcept;
  void mark_mapped(uint32_t index, void* addr, uint64_t offset, uint64_t bytes) noexcept;
  void note_read(uint64_t bytes) noexcept;

  uint32_t find_cluster(uint32_t cluster) const noexcept;
  uint32_t find_mapped(uint64_t offset, uint64_t bytes) const noexcept;

 private:
  void pin_unchecked(uint32_t lane, uint32_t index) noexcept;
  void make_free(uint32_t index) noexcept;
  void drop(uint32_t index) noexcept;
  void evict() noexcept;

  Entry* entries_ = nullptr;
  uint32_t capacity_ = 0;
  uint32_t used_ = 0;
  uint32_t head_ = kNoEntry;
  uint32_t tail_ = kNoEntry;
  uint64_t resident_bytes_ = 0;
  uint64_t budget_bytes_ = 0;
  uint32_t* touches_ = nullptr;        // threads * kPinsPerLane
  uint32_t* touched_count_ = nullptr;  // threads
  uint32_t nlist_ = 0;
  int32_t* cluster_map_ = nullptr;  // nlist, -1 when absent
  AlignedBuf<uint8_t> validated_;   // nlist first-fill value checks
  AlignedBuf<uint8_t> slot_data_;   // capacity * slot_bytes (pread only)
  uint64_t slot_bytes_ = 0;
  uint64_t max_codes_bytes_ = 0;  // ids follow the codes at this offset
  const char* path_ = nullptr;
  DiskCacheStats stats_;
};

}  // namespace ivfpq
