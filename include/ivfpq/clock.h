// Monotonic nanosecond clock. steady_clock is the C++20 baseline; the Linux
// build could switch to clock_gettime(CLOCK_MONOTONIC_RAW) later without
// touching callers.
#pragma once

#include <chrono>
#include <cstdint>

namespace ivfpq {

inline uint64_t now_ns() noexcept {
  using clock = std::chrono::steady_clock;
  const auto since_epoch = clock::now().time_since_epoch();
  return static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(since_epoch).count());
}

}  // namespace ivfpq
