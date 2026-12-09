#include "ivfpq/block_cache.h"

#include <cstdlib>
#include <cstring>

#include <sys/mman.h>

#include "ivfpq/container.h"
#include "ivfpq/io.h"

namespace ivfpq {
namespace {

// The one list the cache owns: head is the most recently used entry, tail the
// least recent, and `kNoEntry` terminates both directions. A fresh entry
// joins the list when it is first filled (or when its first fill fails, so
// that its slot stays reusable), and `drop` removes it.
void lru_unlink(BlockCache::Entry* entries, uint32_t* head, uint32_t* tail,
                uint32_t index) noexcept {
  BlockCache::Entry& node = entries[index];
  if (node.prev != BlockCache::kNoEntry) {
    entries[node.prev].next = node.next;
  } else {
    *head = node.next;
  }
  if (node.next != BlockCache::kNoEntry) {
    entries[node.next].prev = node.prev;
  } else {
    *tail = node.prev;
  }
  node.prev = BlockCache::kNoEntry;
  node.next = BlockCache::kNoEntry;
}

void lru_link_front(BlockCache::Entry* entries, uint32_t* head, uint32_t* tail,
                    uint32_t index) noexcept {
  BlockCache::Entry& node = entries[index];
  node.prev = BlockCache::kNoEntry;
  node.next = *head;
  if (*head != BlockCache::kNoEntry) {
    entries[*head].prev = index;
  } else {
    *tail = index;
  }
  *head = index;
}

}  // namespace

BlockCache::~BlockCache() {
  if (entries_ != nullptr) {
    for (uint32_t i = 0; i < used_; ++i) {
      if (entries_[i].state == Entry::State::kMapped) {
        ::munmap(entries_[i].addr, static_cast<size_t>(entries_[i].bytes));
      }
    }
    std::free(entries_);
  }
  std::free(touches_);
  std::free(touched_count_);
  std::free(cluster_map_);
}

bool BlockCache::init(uint32_t capacity, uint32_t nlist, uint32_t threads,
                      uint64_t slot_bytes, uint64_t max_codes_bytes,
                      uint64_t budget_bytes, const char* path, char* err,
                      size_t err_cap) noexcept {
  entries_ = static_cast<Entry*>(std::calloc(capacity, sizeof(Entry)));
  touches_ = static_cast<uint32_t*>(std::calloc(
      static_cast<size_t>(kPinsPerLane) * threads, sizeof(uint32_t)));
  touched_count_ = static_cast<uint32_t*>(std::calloc(threads, sizeof(uint32_t)));
  cluster_map_ = static_cast<int32_t*>(std::malloc(static_cast<size_t>(nlist) *
                                                  sizeof(int32_t)));
  validated_ = alloc_aligned<uint8_t>(nlist);
  if (entries_ == nullptr || touches_ == nullptr || touched_count_ == nullptr ||
      cluster_map_ == nullptr || !validated_) {
    set_error(err, err_cap, "'%s': cannot allocate the %u-entry block cache", path,
              capacity);
    return false;
  }
  std::memset(validated_.get(), 0, nlist);
  for (uint32_t i = 0; i < capacity; ++i) {
    entries_[i].prev = kNoEntry;
    entries_[i].next = kNoEntry;
  }
  for (uint32_t i = 0; i < static_cast<uint32_t>(kPinsPerLane) * threads; ++i) {
    touches_[i] = kNoEntry;
  }
  for (uint32_t i = 0; i < nlist; ++i) {
    cluster_map_[i] = -1;
  }
  capacity_ = capacity;
  nlist_ = nlist;
  used_ = 0;
  head_ = kNoEntry;
  tail_ = kNoEntry;
  resident_bytes_ = 0;
  budget_bytes_ = budget_bytes;
  slot_bytes_ = slot_bytes;
  max_codes_bytes_ = max_codes_bytes;
  path_ = path;
  if (slot_bytes != 0) {
    slot_data_ = alloc_aligned<uint8_t>(static_cast<size_t>(capacity) * slot_bytes);
    if (!slot_data_) {
      set_error(err, err_cap, "'%s': cannot allocate %u pread slots of %.2f KB", path,
                capacity, bytes_to_mb(slot_bytes) * 1024.0);
      return false;
    }
    for (uint32_t i = 0; i < capacity; ++i) {
      entries_[i].buf = slot_data_.get() + static_cast<uint64_t>(i) * slot_bytes;
    }
  }
  return true;
}

void BlockCache::release_lane(uint32_t lane) noexcept {
  const uint64_t base = static_cast<uint64_t>(lane) * kPinsPerLane;
  for (uint32_t i = 0; i < touched_count_[lane]; ++i) {
    Entry& entry = entries_[touches_[base + i]];
    if (entry.refs > 0) {
      --entry.refs;
    }
  }
  touched_count_[lane] = 0;
}

void BlockCache::pin_unchecked(uint32_t lane, uint32_t index) noexcept {
  ++entries_[index].refs;
  touches_[static_cast<uint64_t>(lane) * kPinsPerLane + touched_count_[lane]++] = index;
}

void BlockCache::hit(uint32_t lane, uint32_t index) noexcept {
  ++stats_.hits;
  lru_unlink(entries_, &head_, &tail_, index);
  lru_link_front(entries_, &head_, &tail_, index);
  pin_unchecked(lane, index);
}

bool BlockCache::reserve(uint32_t* index, char* err, size_t err_cap) noexcept {
  if (used_ < capacity_) {
    *index = used_++;
    return true;
  }
  // Only an unpinned entry may be taken: a pinned one is a block a worker is
  // reading. Each lane released its own pins before asking.
  uint32_t victim = tail_;
  while (victim != kNoEntry && entries_[victim].refs > 0) {
    victim = entries_[victim].prev;
  }
  if (victim == kNoEntry) {
    set_error(err, err_cap, "'%s': no unpinned cache entry can be evicted", path_);
    return false;
  }
  drop(victim);
  *index = victim;
  return true;
}

void BlockCache::mark_loaded(uint32_t index, uint32_t cluster) noexcept {
  Entry& entry = entries_[index];
  entry.cluster = cluster;
  entry.bytes = slot_bytes_;
  entry.state = Entry::State::kLoaded;
  cluster_map_[cluster] = static_cast<int32_t>(index);
}

void BlockCache::mark_mapped(uint32_t index, void* addr, uint64_t offset,
                             uint64_t bytes) noexcept {
  Entry& entry = entries_[index];
  entry.addr = addr;
  entry.offset = offset;
  entry.bytes = bytes;
  entry.state = Entry::State::kMapped;
  stats_.bytes_mapped += bytes;
}

void BlockCache::note_read(uint64_t bytes) noexcept {
  ++stats_.reads;
  stats_.bytes_read += bytes;
}

void BlockCache::discard(uint32_t index) noexcept {
  // A failed fill leaves its entry free but linked, so the slot stays
  // reusable instead of being lost behind `used_`.
  make_free(index);
  lru_link_front(entries_, &head_, &tail_, index);
}

void BlockCache::settle(uint32_t index, uint32_t lane) noexcept {
  pin_unchecked(lane, index);
  lru_link_front(entries_, &head_, &tail_, index);
  Entry& entry = entries_[index];
  resident_bytes_ += entry.bytes;
  stats_.resident_bytes = resident_bytes_;
  if (resident_bytes_ > stats_.peak_resident_bytes) {
    stats_.peak_resident_bytes = resident_bytes_;
  }
  evict();
}

void BlockCache::make_free(uint32_t index) noexcept {
  Entry& entry = entries_[index];
  if (entry.state == Entry::State::kMapped) {
    ::munmap(entry.addr, static_cast<size_t>(entry.bytes));
  }
  if (entry.state == Entry::State::kLoaded) {
    // The cluster table must not point at a slot that no longer holds it.
    cluster_map_[entry.cluster] = -1;
  }
  if (entry.state != Entry::State::kFree) {
    resident_bytes_ -= entry.bytes;
    stats_.resident_bytes = resident_bytes_;
  }
  entry.state = Entry::State::kFree;
  entry.cluster = kNoEntry;
  entry.addr = nullptr;
  entry.offset = 0;
  entry.bytes = 0;
}

void BlockCache::drop(uint32_t index) noexcept {
  lru_unlink(entries_, &head_, &tail_, index);
  const bool held = entries_[index].state != Entry::State::kFree;
  make_free(index);
  if (held) {
    ++stats_.evictions;
  }
}

void BlockCache::evict() noexcept {
  while (resident_bytes_ > budget_bytes_) {
    uint32_t victim = tail_;
    while (victim != kNoEntry &&
           (entries_[victim].refs > 0 || entries_[victim].state == Entry::State::kFree)) {
      victim = entries_[victim].prev;
    }
    if (victim == kNoEntry) {
      break;
    }
    drop(victim);
  }
}

uint32_t BlockCache::find_cluster(uint32_t cluster) const noexcept {
  const int32_t cached = cluster_map_[cluster];
  return cached < 0 ? kNoEntry : static_cast<uint32_t>(cached);
}

uint32_t BlockCache::find_mapped(uint64_t offset, uint64_t bytes) const noexcept {
  // Linear on purpose: the table holds at most cache/64 KiB + 2*threads views
  // (a few thousand at a 256 MiB budget), and the scan runs per miss, not per
  // vector, so it costs microseconds against the read it precedes.
  for (uint32_t i = 0; i < used_; ++i) {
    const Entry& entry = entries_[i];
    if (entry.state == Entry::State::kMapped && entry.offset == offset &&
        entry.bytes == bytes) {
      return i;
    }
  }
  return kNoEntry;
}

}  // namespace ivfpq
