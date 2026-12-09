#include "ivfpq/disk.h"

#include <cerrno>
#include <cstring>
#include <utility>

#include <sys/mman.h>
#include <sys/types.h>
#include <unistd.h>

#include "ivfpq/container.h"
#include "ivfpq/rss.h"

namespace ivfpq {
namespace {

constexpr uint64_t kWindowBytes = 64 * 1024;  // this host's mmap granularity
constexpr uint64_t kMarginBytes = 3ull * 1024 * 1024;
constexpr uint64_t kMebibyte = 1024ull * 1024ull;

// The largest `length * m` and `length * 4` over the clusters.
void max_block_extents(const IndexStructure& structure, uint64_t* codes_bytes,
                       uint64_t* ids_bytes) noexcept {
  *codes_bytes = 0;
  *ids_bytes = 0;
  const ClusterEntry* clusters = structure.clusters.get();
  for (uint32_t c = 0; c < structure.nlist; ++c) {
    const uint64_t codes = static_cast<uint64_t>(clusters[c].length) * structure.m;
    const uint64_t ids = static_cast<uint64_t>(clusters[c].length) * 4;
    if (codes > *codes_bytes) {
      *codes_bytes = codes;
    }
    if (ids > *ids_bytes) {
      *ids_bytes = ids;
    }
  }
}

uint64_t units_for(uint64_t bytes) noexcept {
  return (bytes + kWindowBytes - 1) / kWindowBytes;
}

}  // namespace

bool DiskIndex::open(const char* path, Backend backend, uint64_t budget_bytes,
                     uint32_t threads, IndexStructure structure, char* err,
                     size_t err_cap) noexcept {
  if (backend == Backend::kResident) {
    set_error(err, err_cap, "the resident backend does not use the disk reader");
    return false;
  }
  if (threads == 0 || threads > kMaxSearchThreads) {
    set_error(err, err_cap, "the disk reader needs 1..%u worker lanes, got %u",
              kMaxSearchThreads, threads);
    return false;
  }
  path_ = path;
  backend_ = backend;
  threads_ = threads;
  if (!file_.open(path, err, err_cap)) {
    return false;
  }
  // The structure was validated through the tool's reader; validating it a
  // second time would read the same header and cluster index twice.
  structure_ = std::move(structure);
  if (!load_fixed(err, err_cap)) {
    return false;
  }
  if (!plan_budget(budget_bytes, err, err_cap)) {
    return false;
  }
  if (backend_ == Backend::kPread) {
    return setup_pread(err, err_cap);
  }
  return setup_mmap(err, err_cap);
}

bool DiskIndex::load_fixed(char* err, size_t err_cap) noexcept {
  const uint64_t dim = structure_.dim;
  const uint64_t nlist = structure_.nlist;
  const uint64_t centroids_bytes = nlist * dim * sizeof(float);
  if (structure_.centroids_bytes != centroids_bytes) {
    set_error(err, err_cap, "'%s': the centroids section is %llu bytes, expected %llu", path_,
              static_cast<unsigned long long>(structure_.centroids_bytes),
              static_cast<unsigned long long>(centroids_bytes));
    return false;
  }
  centroids_ = alloc_aligned<float>(static_cast<size_t>(nlist * dim));
  if (!centroids_ || !file_.read_at(structure_.centroids_offset, centroids_.get(),
                                   centroids_bytes, err, err_cap)) {
    return false;
  }

  const uint64_t codebook_values = static_cast<uint64_t>(structure_.m) * structure_.kpq *
                                   structure_.dsub;
  const uint64_t codebook_bytes = codebook_values * sizeof(float);
  if (structure_.codebook_bytes != codebook_bytes) {
    set_error(err, err_cap, "'%s': the codebook section is %llu bytes, expected %llu", path_,
              static_cast<unsigned long long>(structure_.codebook_bytes),
              static_cast<unsigned long long>(codebook_bytes));
    return false;
  }
  codebook_ = alloc_aligned<float>(static_cast<size_t>(codebook_values));
  if (!codebook_ || !file_.read_at(structure_.codebook_offset, codebook_.get(), codebook_bytes,
                                  err, err_cap)) {
    return false;
  }

  // The same value rules the resident loader applies: the disk reader keeps
  // the fixed payload resident, so every query sees these floats.
  if (!check_finite_values(path_, "centroids", centroids_.get(), nlist * dim, err,
                           err_cap) ||
      !check_finite_values(path_, "codebook", codebook_.get(), codebook_values, err,
                           err_cap)) {
    return false;
  }

  // The AVX2 kernel's contiguous lanes come from these mirrors, made once from
  // the same payload read above. The file itself stays row-major.
  centroids_scan_ = alloc_aligned<float>(static_cast<size_t>(nlist * dim));
  codebook_scan_ = alloc_aligned<float>(static_cast<size_t>(codebook_values));
  if (!centroids_scan_ || !codebook_scan_) {
    set_error(err, err_cap, "'%s': cannot allocate the scan-layout mirrors", path_);
    return false;
  }
  transpose_matrix(centroids_.get(), centroids_scan_.get(), structure_.nlist, structure_.dim);
  transpose_codebook(codebook_.get(), codebook_scan_.get(), structure_.m, structure_.kpq,
                     structure_.dsub);
  return true;
}

bool DiskIndex::plan_budget(uint64_t budget_bytes, char* err, size_t err_cap) noexcept {
  uint64_t max_codes = 0;
  uint64_t max_ids = 0;
  max_block_extents(structure_, &max_codes, &max_ids);

  budget_.budget_bytes = budget_bytes;
  // The fixed payload is the file's fixed sections plus the scan-layout
  // mirrors, which are copies of the centroids and the codebook.
  budget_.fixed_bytes = fixed_payload_bytes(structure_) + structure_.centroids_bytes +
                        structure_.codebook_bytes;
  budget_.block_pair_bytes = max_codes + max_ids;
  budget_.max_codes_bytes = max_codes;
  budget_.threads = threads_;
  // Every worker owns a LUT, a centroid accumulator array and two top-k sets,
  // and every spawned worker owns an explicit stack. The 3 MiB shared slack
  // covers the latency/result tables and the main thread.
  const uint64_t lut_bytes = static_cast<uint64_t>(structure_.m) * structure_.kpq *
                             sizeof(float);
  const uint64_t per_thread = lut_bytes +
                              static_cast<uint64_t>(structure_.nlist) * sizeof(float) +
                              4096ULL + 2ULL * kMaxTopK * sizeof(Candidate);
  budget_.margin_bytes = kMarginBytes + static_cast<uint64_t>(threads_) * per_thread +
                         static_cast<uint64_t>(threads_ - 1) * kWorkerStackBytes;
  // The measured high-water page: the same reader the Phase 1 tool trusts.
  budget_.resident_bytes = read_rss().peak_kb * 1024;
  if (budget_.resident_bytes >= budget_bytes) {
    budget_.cache_bytes = 0;
  } else {
    // resident + margin + cache is the budget exactly, so the printed plan
    // adds up and the cache is never larger than the plan reports.
    const uint64_t left = budget_bytes - budget_.resident_bytes;
    budget_.cache_bytes = left > budget_.margin_bytes ? left - budget_.margin_bytes : 0;
  }

  if (backend_ == Backend::kPread) {
    // Every worker pins one slot pair while it scans; the pool must hold them
    // all, or the last worker's miss would find no evictable slot.
    budget_.usable_bytes = static_cast<uint64_t>(threads_) * budget_.block_pair_bytes;
    budget_.slots =
        budget_.block_pair_bytes == 0 ? 0 : budget_.cache_bytes / budget_.block_pair_bytes;
    budget_.fits = budget_.slots >= threads_;
  } else {
    // Every worker pins the largest block's two views, each 64 KiB aligned
    // with one straddling unit.
    const uint64_t codes_units = units_for(max_codes) + 1;
    const uint64_t ids_units = units_for(max_ids) + 1;
    const uint64_t pair_extent = (codes_units + ids_units) * kWindowBytes;
    budget_.usable_bytes = static_cast<uint64_t>(threads_) * pair_extent;
    budget_.slots = 0;
    budget_.fits = budget_.cache_bytes >= budget_.usable_bytes;
  }

  if (budget_bytes <= budget_.fixed_bytes) {
    set_error(err, err_cap,
              "the fixed payload (centroids, codebook, cluster index and their scan layouts: "
              "%.2f MB) alone exceeds --ram-budget-mb %llu",
              bytes_to_mb(budget_.fixed_bytes),
              static_cast<unsigned long long>(budget_bytes / kMebibyte));
    return false;
  }
  if (!budget_.fits) {
    set_error(err, err_cap,
              "the %s cache needs %.2f MB for %u pinned block pairs but "
              "--ram-budget-mb %llu leaves %.2f MB after %.2f MB resident and %.2f MB margin",
              backend_name(backend_), bytes_to_mb(budget_.usable_bytes), threads_,
              static_cast<unsigned long long>(budget_bytes / kMebibyte),
              bytes_to_mb(budget_.cache_bytes), bytes_to_mb(budget_.resident_bytes),
              bytes_to_mb(budget_.margin_bytes));
    return false;
  }
  return true;
}

bool DiskIndex::setup_pread(char* err, size_t err_cap) noexcept {
  if (budget_.slots > 0xFFFFFFFFull) {
    set_error(err, err_cap, "'%s': the pread cache plans %llu slots, more than the table indexes",
              path_, static_cast<unsigned long long>(budget_.slots));
    return false;
  }
  const uint32_t slots = static_cast<uint32_t>(budget_.slots);
  if (!cache_.init(slots, structure_.nlist, threads_, budget_.block_pair_bytes,
                   budget_.max_codes_bytes, budget_.cache_bytes, path_, err, err_cap)) {
    return false;
  }
  cache_.stats().capacity_bytes = static_cast<uint64_t>(slots) * budget_.block_pair_bytes;
  return true;
}

bool DiskIndex::setup_mmap(char* err, size_t err_cap) noexcept {
  // At most cache/64 KiB unpinned views, plus two pinned views per worker and
  // one view being admitted.
  const uint64_t views = budget_.cache_bytes / kWindowBytes + 2ull * threads_;
  if (views > 0xFFFFFFFFull) {
    set_error(err, err_cap, "the mmap cache plans %llu views, more than the table indexes",
              static_cast<unsigned long long>(views));
    return false;
  }
  if (!cache_.init(static_cast<uint32_t>(views), structure_.nlist, threads_, 0, 0,
                   budget_.cache_bytes, path_, err, err_cap)) {
    return false;
  }
  cache_.stats().capacity_bytes = budget_.cache_bytes;
  return true;
}

bool DiskIndex::fetch(uint32_t cluster, uint64_t start, uint64_t bytes, uint32_t length,
                      uint32_t lane, uint32_t* index, char* err, size_t err_cap) noexcept {
  uint64_t offset = 0;
  uint64_t extent = 0;
  if (backend_ == Backend::kMmap) {
    // The block's extent, rounded to this host's 64 KiB mapping units and
    // clamped to the file end. The lookup key and the mapping itself are
    // this same aligned extent, so the geometry cannot move into the fill.
    offset = start / kWindowBytes * kWindowBytes;
    uint64_t end = (start + bytes + kWindowBytes - 1) / kWindowBytes * kWindowBytes;
    const uint64_t file_size = file_.size();
    if (end > file_size) {
      end = file_size;
    }
    if (end <= offset) {
      set_error(err, err_cap,
                "'%s': the %llu-byte extent at %llu is outside the %llu-byte file", path_,
                static_cast<unsigned long long>(bytes),
                static_cast<unsigned long long>(start),
                static_cast<unsigned long long>(file_size));
      return false;
    }
    extent = end - offset;
  }
  const uint32_t found = backend_ == Backend::kPread
                             ? cache_.find_cluster(cluster)
                             : cache_.find_mapped(offset, extent);
  if (found != BlockCache::kNoEntry) {
    cache_.hit(lane, found);
    *index = found;
    return true;
  }
  cache_.miss();
  uint32_t reserved = BlockCache::kNoEntry;
  if (!cache_.reserve(&reserved, err, err_cap)) {
    return false;
  }
  const bool filled = backend_ == Backend::kPread
                          ? fill_loaded(cluster, reserved, length, err, err_cap)
                          : fill_mapped(reserved, offset, extent, err, err_cap);
  if (!filled) {
    cache_.discard(reserved);
    return false;
  }
  cache_.settle(reserved, lane);
  *index = reserved;
  return true;
}

bool DiskIndex::fill_loaded(uint32_t cluster, uint32_t index, uint32_t length, char* err,
                           size_t err_cap) noexcept {
  uint8_t* buf = cache_.slot_buffer(index);
  const ClusterEntry& source = structure_.clusters.get()[cluster];
  const uint64_t codes_bytes = static_cast<uint64_t>(length) * structure_.m;
  const uint64_t ids_bytes = static_cast<uint64_t>(length) * 4;
  if (!file_.read_at(structure_.codes_offset + source.offset, buf, codes_bytes, err,
                     err_cap)) {
    return false;
  }
  cache_.note_read(codes_bytes);
  if (!file_.read_at(structure_.ids_offset + source.offset, buf + cache_.max_codes(),
                     ids_bytes, err, err_cap)) {
    return false;
  }
  cache_.note_read(ids_bytes);
  const uint32_t* ids = reinterpret_cast<const uint32_t*>(buf + cache_.max_codes());
  if (!validate_once(cluster, buf, ids, length, err, err_cap)) {
    return false;
  }
  cache_.mark_loaded(index, cluster);
  return true;
}

bool DiskIndex::fill_mapped(uint32_t index, uint64_t offset, uint64_t bytes, char* err,
                            size_t err_cap) noexcept {
  void* addr = ::mmap(nullptr, static_cast<size_t>(bytes), PROT_READ, MAP_PRIVATE,
                      file_.fd(), static_cast<off_t>(offset));
  if (addr == MAP_FAILED) {
    set_error(err, err_cap, "'%s': cannot map %llu bytes at offset %llu: %s", path_,
              static_cast<unsigned long long>(bytes),
              static_cast<unsigned long long>(offset), std::strerror(errno));
    return false;
  }
  // Advisory: sequential read-ahead is wrong for probes.
  ::madvise(addr, static_cast<size_t>(bytes), MADV_RANDOM);
  cache_.mark_mapped(index, addr, offset, bytes);
  return true;
}

bool DiskIndex::validate_once(uint32_t cluster, const uint8_t* codes, const uint32_t* ids,
                              uint32_t length, char* err, size_t err_cap) noexcept {
  // The file is immutable for the lifetime of the reader, so one value check
  // per cluster covers every later fill of the same block in either backend.
  if (cache_.validated(cluster)) {
    return true;
  }
  if (!validate_cluster_block(path_, cluster, codes, ids, length, structure_.kpq,
                              structure_.m, structure_.ntotal, err, err_cap)) {
    return false;
  }
  cache_.mark_validated(cluster);
  return true;
}

const ClusterEntry* DiskIndex::locate(uint32_t cluster, uint32_t* length) const noexcept {
  const ClusterEntry& source = structure_.clusters.get()[cluster];
  *length = source.length;
  return source.length == 0 ? nullptr : &source;
}

bool DiskIndex::pread_block(uint32_t cluster, uint32_t lane, const uint8_t** codes,
                            const uint32_t** ids, uint32_t* length, char* err,
                            size_t err_cap) noexcept {
  // This lane's previous block stays pinned until now, then becomes evictable.
  cache_.release_lane(lane);
  const ClusterEntry* source = locate(cluster, length);
  if (source == nullptr) {
    *codes = nullptr;
    *ids = nullptr;
    return true;
  }
  uint32_t index = BlockCache::kNoEntry;
  if (!fetch(cluster, 0, static_cast<uint64_t>(*length) * structure_.m, *length, lane,
             &index, err, err_cap)) {
    return false;
  }
  const BlockCache::Entry& entry = cache_.at(index);
  *codes = entry.buf;
  *ids = reinterpret_cast<const uint32_t*>(entry.buf + cache_.max_codes());
  return true;
}

bool DiskIndex::mmap_block(uint32_t cluster, uint32_t lane, const uint8_t** codes,
                           const uint32_t** ids, uint32_t* length, char* err,
                           size_t err_cap) noexcept {
  cache_.release_lane(lane);
  const ClusterEntry* source = locate(cluster, length);
  if (source == nullptr) {
    *codes = nullptr;
    *ids = nullptr;
    return true;
  }
  const uint64_t codes_bytes = static_cast<uint64_t>(*length) * structure_.m;
  const uint64_t ids_bytes = static_cast<uint64_t>(*length) * 4;
  const uint64_t codes_start = structure_.codes_offset + source->offset;
  const uint64_t ids_start = structure_.ids_offset + source->offset;
  uint32_t codes_index = BlockCache::kNoEntry;
  uint32_t ids_index = BlockCache::kNoEntry;
  if (!fetch(cluster, codes_start, codes_bytes, *length, lane, &codes_index, err,
             err_cap) ||
      !fetch(cluster, ids_start, ids_bytes, *length, lane, &ids_index, err, err_cap)) {
    return false;
  }
  const BlockCache::Entry& codes_view = cache_.at(codes_index);
  const BlockCache::Entry& ids_view = cache_.at(ids_index);
  const uint8_t* codes_ptr =
      static_cast<const uint8_t*>(codes_view.addr) + (codes_start - codes_view.offset);
  const uint8_t* ids_ptr =
      static_cast<const uint8_t*>(ids_view.addr) + (ids_start - ids_view.offset);
  const uint32_t* id_values = reinterpret_cast<const uint32_t*>(ids_ptr);
  if (!validate_once(cluster, codes_ptr, id_values, *length, err, err_cap)) {
    return false;
  }
  *codes = codes_ptr;
  *ids = id_values;
  return true;
}

bool DiskIndex::cluster_block(uint32_t cluster, uint32_t lane, const uint8_t** codes,
                              const uint32_t** ids, uint32_t* length, char* err,
                              size_t err_cap) noexcept {
  if (cluster >= structure_.nlist) {
    set_error(err, err_cap, "cluster %u is outside nlist %u", cluster, structure_.nlist);
    return false;
  }
  if (lane >= threads_) {
    set_error(err, err_cap, "worker lane %u is outside the %u configured lanes", lane,
              threads_);
    return false;
  }
  std::lock_guard<std::mutex> guard(mutex_);
  if (backend_ == Backend::kPread) {
    return pread_block(cluster, lane, codes, ids, length, err, err_cap);
  }
  return mmap_block(cluster, lane, codes, ids, length, err, err_cap);
}

}  // namespace ivfpq
