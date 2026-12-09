// Loaders for the Phase 1 artifacts: the FP32 vector set and the exact ground
// truth. Every loader validates each header field against the file size before
// allocating, and reads the payload through pread in one explicit read.
//
// The `read_*_header` pair validates a header and allocates nothing. The tool
// uses them to decide its RAM budget before any payload exists; `load_*` then
// reads the payload the validated header describes.
#pragma once

#include <cstddef>
#include <cstdint>

#include "ivfpq/format.h"
#include "ivfpq/mem.h"

namespace ivfpq {

struct VectorSet {
  uint64_t ntotal = 0;
  uint32_t dim = 0;
  uint32_t flags = 0;
  uint64_t payload_offset = 0;
  uint64_t payload_bytes = 0;
  AlignedBuf<float> data;  // ntotal * dim, 64-byte aligned

  const float* row(uint64_t index) const noexcept { return data.get() + index * dim; }
};

// Validates `<name>.vset` and fills the header; no payload is read or allocated.
bool read_vector_set_header(const char* path, VectorSetHeader* out, char* err,
                            size_t err_cap) noexcept;

// Loads `<name>.vset` in full. Phase 1 intentionally holds the whole FP32
// payload in RAM: the baseline must be exact, and the caller checks the
// footprint against its budget before calling this.
bool load_vector_set(const char* path, VectorSet* out, char* err, size_t err_cap) noexcept;

struct GroundTruth {
  uint64_t nq = 0;
  uint32_t dim = 0;
  uint32_t k = 0;
  AlignedBuf<uint32_t> ids;    // nq * k
  AlignedBuf<float> dists;     // nq * k

  const uint32_t* ids_for(uint64_t query) const noexcept { return ids.get() + query * k; }
  const float* dists_for(uint64_t query) const noexcept { return dists.get() + query * k; }
};

// Validates `<name>.igt` and fills the header; no payload is read or allocated.
bool read_ground_truth_header(const char* path, GroundTruthHeader* out, char* err,
                              size_t err_cap) noexcept;

// Loads `<name>.igt`. Record ids are not range-checked here (the caller
// checks them against the corpus' ntotal, along with the record order).
bool load_ground_truth(const char* path, GroundTruth* out, char* err, size_t err_cap) noexcept;

struct QuerySet {
  VectorSet queries;
  GroundTruth gt;
  uint64_t queries_ns = 0;
  uint64_t gt_ns = 0;
};

// Loads the query set and the exact ground truth and validates them against
// the corpus they are scored against: equal dims, equal query counts,
// 1 <= k <= kMaxTopK, k <= ntotal (a deeper truth references uninitialised
// neighbours), every id < ntotal, and every block ordered by (dist2, id).
// Both tools use this one implementation so their checks cannot drift.
bool load_query_set(const char* queries_path, const char* gt_path, uint32_t dim,
                    uint64_t ntotal, uint32_t wanted_k, QuerySet* out, char* err,
                    size_t err_cap) noexcept;

}  // namespace ivfpq
