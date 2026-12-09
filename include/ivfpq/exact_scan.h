// Exact brute-force scan. This is the correctness reference for every later
// approximate path; it is deliberately scalar and keeps a single FP32
// accumulator per vector so that its numerical behaviour is reproducible.
#pragma once

#include <cstdint>

#include "ivfpq/topk.h"

namespace ivfpq {

// Squared-L2 scan of `base` (shape n x dim, row-major, dim >= 1) against
// `query`, retaining the k nearest vectors in `out`. `out->k()` decides k;
// `out` is reset before the scan.
void exact_scan(const float* base, uint64_t n, uint32_t dim, const float* query, TopK* out) noexcept;

}  // namespace ivfpq
