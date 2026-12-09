// The distance kernel a scan uses. Both kernels compute the same FP32
// expression in the same order; `avx2` only changes how many independent
// accumulators run at once, never the per-candidate order. The acceptance
// requires their per-query results to be bit-identical.
#pragma once

#include <cstdint>
#include <cstring>

namespace ivfpq {

enum class Kernel : uint32_t { kScalar = 0, kAvx2 = 1 };

inline const char* kernel_name(Kernel kernel) noexcept {
  return kernel == Kernel::kAvx2 ? "avx2" : "scalar";
}

// `auto` selects AVX2: the whole binary is compiled with -mavx2 (a stated
// requirement), so `auto` never silently falls back to a slower path.
inline bool parse_kernel(const char* text, Kernel* kernel) noexcept {
  if (std::strcmp(text, "scalar") == 0) {
    *kernel = Kernel::kScalar;
    return true;
  }
  if (std::strcmp(text, "avx2") == 0 || std::strcmp(text, "auto") == 0) {
    *kernel = Kernel::kAvx2;
    return true;
  }
  return false;
}

}  // namespace ivfpq
