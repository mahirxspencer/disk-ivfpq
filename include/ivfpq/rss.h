// True peak and current resident set size, read from /proc/self/status
// (VmHWM / VmRSS) as required. When VmHWM is unavailable the peak falls back
// to getrusage(RUSAGE_SELF) (Linux ru_maxrss is KiB), and when even that is
// unavailable `have_peak` is false so callers can report a sampled maximum
// instead of a fake zero. Both calls are cheap enough to make a handful of
// times per run and never inside the query loop.
#pragma once

#include <cstdint>

namespace ivfpq {

struct RssSnapshot {
  uint64_t current_kb = 0;
  uint64_t peak_kb = 0;      // meaningful only when have_peak
  bool have_peak = false;    // peak_kb is a real high-water mark
  bool from_proc = false;    // VmRSS was read from /proc/self/status
};

RssSnapshot read_rss() noexcept;

}  // namespace ivfpq
