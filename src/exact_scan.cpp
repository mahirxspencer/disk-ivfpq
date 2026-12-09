#include "ivfpq/exact_scan.h"

namespace ivfpq {

void exact_scan(const float* base, uint64_t n, uint32_t dim, const float* query,
                TopK* out) noexcept {
  out->reset();
  for (uint64_t row = 0; row < n; ++row) {
    const float* vector = base + row * dim;
    float acc = 0.0f;
    for (uint32_t i = 0; i < dim; ++i) {
      const float diff = vector[i] - query[i];
      acc += diff * diff;
    }
    out->push(static_cast<uint32_t>(row), acc);
  }
}

}  // namespace ivfpq
