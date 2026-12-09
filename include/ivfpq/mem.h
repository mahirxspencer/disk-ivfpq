// Alignment-aware single-shot allocation. All hot buffers (FP32 payloads,
// scratchpads, latency tables) go through here so that later AVX2 loads can
// assume 32-byte alignment.
#pragma once

#include <cstddef>
#include <cstdlib>
#include <memory>

namespace ivfpq {

template <typename T>
struct FreeDeleter {
  void operator()(T* p) const noexcept { std::free(p); }
};

template <typename T>
using AlignedBuf = std::unique_ptr<T[], FreeDeleter<T>>;

// Allocates `count` objects of type T aligned to `alignment` bytes (default 64
// so that 32-byte AVX2 loads plus a small prefetch budget stay inside one
// cache line region). Returns nullptr when count == 0 or the allocator fails;
// callers check before dereferencing.
template <typename T>
AlignedBuf<T> alloc_aligned(size_t count, size_t alignment = 64) noexcept {
  static_assert(alignof(T) <= 64, "element type needs less alignment than requested");
  const size_t payload = count * sizeof(T);
  const size_t bytes = (payload + alignment - 1) / alignment * alignment;
  if (bytes == 0) {
    return AlignedBuf<T>(nullptr);
  }
  void* raw = std::aligned_alloc(alignment, bytes);
  return AlignedBuf<T>(static_cast<T*>(raw));
}

}  // namespace ivfpq
