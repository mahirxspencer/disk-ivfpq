// Packed IVF-PQ index (`index.ivfpq`, container kind 1).
//
// The packed layout is cluster-major: the `codes` and `ids` payloads are split
// into one page-aligned block per IVF cluster, described by the `cluster_index`
// section. The layout is canonical, so the inspector derives it exactly:
//
//   offset(0) = 0
//   stride(i) = align_up(length(i) * max(m, 4), 4096)
//   offset(i) = offset(i-1) + stride(i-1)
//   codes bytes = offset(nlist-1) + length(nlist-1) * m
//   ids bytes   = offset(nlist-1) + length(nlist-1) * 4
//
// The same `offset` addresses a block in both payloads, ids ascending inside a
// block. Every check below runs without exceptions. Phase 3 reads the same
// blocks through `ClusterSource` with one LRU cache filled either by a copy
// or by a mapping, so the scan, the LUT and the top-k are shared.
#pragma once

#include <cstddef>
#include <cstdint>

#include "ivfpq/format.h"
#include "ivfpq/io.h"
#include "ivfpq/mem.h"

namespace ivfpq {

// One posting list's geometry: the scan needs a length, the PQ codes and the
// vector ids, and nothing else. The resident index serves them from memory;
// the Phase 3 disk reader serves the same three through an LRU cache.
//
// The fixed payload has two in-memory layouts, both derived from the one file
// layout at load time:
//   - `centroids()` / `codebook()`: the file's row-major layout, used by the
//     scalar kernel (unchanged Phase 2 arithmetic),
//   - `centroids_scan()` / `codebook_scan()`: a transposed layout used by the
//     AVX2 kernel so eight accumulators load contiguously:
//       centroids_scan[d * nlist + cluster]
//       codebook_scan[(j * dsub + d) * kpq + entry]
// Both contain the same values; only the access order differs.
class ClusterSource {
 public:
  ClusterSource() = default;
  virtual ~ClusterSource() = default;

  ClusterSource(const ClusterSource&) = delete;
  ClusterSource& operator=(const ClusterSource&) = delete;

  virtual uint64_t ntotal() const noexcept = 0;
  virtual uint32_t nlist() const noexcept = 0;
  virtual uint32_t m() const noexcept = 0;
  virtual uint32_t kpq() const noexcept = 0;
  virtual uint32_t dsub() const noexcept = 0;
  virtual uint32_t dim() const noexcept = 0;
  virtual const float* centroids() const noexcept = 0;
  virtual const float* codebook() const noexcept = 0;
  virtual const float* centroids_scan() const noexcept = 0;
  virtual const float* codebook_scan() const noexcept = 0;
  virtual uint32_t cluster_length(uint32_t cluster) const noexcept = 0;

  // Points `codes`/`ids`/`length` at one posting list. Both pointers stay
  // valid until the same `lane` calls again; `lane` is the caller's worker
  // slot in [0, threads), which lets the disk reader pin one block per worker
  // and lets other workers evict everything else. The resident source ignores
  // `lane` (its data is immutable and always resident).
  virtual bool cluster_block(uint32_t cluster, uint32_t lane, const uint8_t** codes,
                             const uint32_t** ids, uint32_t* length, char* err,
                             size_t err_cap) noexcept = 0;
};

struct PackedIndex {
  uint64_t ntotal = 0;
  uint32_t dim = 0;
  uint32_t m = 0;
  uint32_t kpq = 0;
  uint32_t dsub = 0;
  uint32_t nlist = 0;
  uint64_t codes_bytes = 0;
  uint64_t ids_bytes = 0;
  uint64_t payload_bytes = 0;
  uint64_t file_bytes = 0;

  AlignedBuf<float> centroids;         // nlist * dim, row-major
  AlignedBuf<float> centroids_scan;    // dim * nlist, [d][cluster]
  AlignedBuf<ClusterEntry> clusters;  // nlist, canonical offsets
  AlignedBuf<uint8_t> codes;           // codes_bytes, cluster-major + padding
  AlignedBuf<uint32_t> ids;            // ids_bytes / 4, parallel layout
  AlignedBuf<float> codebook;          // m * kpq * dsub, row-major
  AlignedBuf<float> codebook_scan;     // m blocks of [dsub][kpq]

  const ClusterEntry& cluster(uint32_t cluster) const noexcept {
    return clusters.get()[cluster];
  }
  const uint8_t* codes_of(uint32_t cluster) const noexcept {
    return codes.get() + this->cluster(cluster).offset;
  }
  const uint32_t* ids_of(uint32_t cluster) const noexcept {
    return ids.get() + this->cluster(cluster).offset / sizeof(uint32_t);
  }
};

// Validates the index structure without reading a single payload byte: header,
// table and the canonical cluster layout (every offset derived from the
// lengths). Sorted ids and the code ranges are values, so only the loader
// checks them. `payload_bytes` is filled so a caller can decide its RAM budget
// before allocating; no values are scanned, so this stays cheap even for a
// 1M-vector index, which is how Phase 3 decides its budget.
bool inspect_packed_index(const char* path, PackedIndex* out, char* err, size_t err_cap) noexcept;

// `inspect_packed_index`, then reads each payload section exactly once and
// checks the values from those buffers (codes < kpq, ids < ntotal and
// ascending inside every block, finite centroids/codebook). It leaves no
// second scan of the payload on disk.
bool load_packed_index(const char* path, PackedIndex* out, char* err, size_t err_cap) noexcept;

// The validated structure, with the file offsets a reader needs to map or
// `pread` one block at a time. `clusters` is the cluster index, already
// checked against the canonical layout; no payload values are read.
struct IndexStructure {
  uint64_t ntotal = 0;
  uint32_t dim = 0;
  uint32_t m = 0;
  uint32_t kpq = 0;
  uint32_t dsub = 0;
  uint32_t nlist = 0;
  uint64_t codes_offset = 0;
  uint64_t codes_bytes = 0;
  uint64_t ids_offset = 0;
  uint64_t ids_bytes = 0;
  uint64_t centroids_offset = 0;
  uint64_t centroids_bytes = 0;
  uint64_t codebook_offset = 0;
  uint64_t codebook_bytes = 0;
  uint64_t cluster_index_bytes = 0;
  uint64_t payload_bytes = 0;
  AlignedBuf<ClusterEntry> clusters;
};

// Validates the structure through a caller-owned reader: header, cluster index
// and the canonical layout. Reads no codes, ids, centroids or codebook, so the
// disk reader can validate once and keep the descriptor open.
bool inspect_packed_structure(const char* path, const FileReader& file,
                              IndexStructure* out, char* err, size_t err_cap) noexcept;

// Centroids + codebook + cluster index: the part of a packed index that
// stays resident in the Phase 3 backends. The codes and ids blocks are the
// cache, so this is the payload a budget must hold before any caching. The
// caller that also keeps the scan-layout mirrors adds their bytes itself.
uint64_t fixed_payload_bytes(const IndexStructure& structure) noexcept;

// In-memory layout conversions, done once after the one file read. Neither
// touches the on-disk format: the file stays row-major.
void transpose_matrix(const float* src, float* dst, uint32_t rows, uint32_t cols) noexcept;
void transpose_codebook(const float* src, float* dst, uint32_t m, uint32_t kpq,
                        uint32_t dsub) noexcept;

// The structure a resident index was loaded from, so the resident and disk
// paths print their `index.*` keys through the same printer. `clusters` stays
// empty: the printer needs only the shape and the byte counts.
IndexStructure structure_of(const PackedIndex& index) noexcept;

// The resident index seen through the scan's `ClusterSource`: no I/O, no copy.
class ResidentClusterSource final : public ClusterSource {
 public:
  explicit ResidentClusterSource(const PackedIndex& index) noexcept : index_(index) {}

  uint64_t ntotal() const noexcept override { return index_.ntotal; }
  uint32_t nlist() const noexcept override { return index_.nlist; }
  uint32_t m() const noexcept override { return index_.m; }
  uint32_t kpq() const noexcept override { return index_.kpq; }
  uint32_t dsub() const noexcept override { return index_.dsub; }
  uint32_t dim() const noexcept override { return index_.dim; }
  const float* centroids() const noexcept override { return index_.centroids.get(); }
  const float* codebook() const noexcept override { return index_.codebook.get(); }
  const float* centroids_scan() const noexcept override { return index_.centroids_scan.get(); }
  const float* codebook_scan() const noexcept override { return index_.codebook_scan.get(); }
  uint32_t cluster_length(uint32_t cluster) const noexcept override {
    return index_.cluster(cluster).length;
  }
  bool cluster_block(uint32_t cluster, uint32_t, const uint8_t** codes,
                     const uint32_t** ids, uint32_t* length, char*, size_t) noexcept override {
    *codes = index_.codes_of(cluster);
    *ids = index_.ids_of(cluster);
    *length = index_.cluster(cluster).length;
    return true;
  }

 private:
  const PackedIndex& index_;
};

}  // namespace ivfpq
