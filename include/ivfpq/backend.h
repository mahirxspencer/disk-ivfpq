// The three search backends. A leaf header so the tools that never read a
// posting list from disk (`baseline_scan`, `index_pack`) do not pull the
// out-of-core reader just for the enum.
#pragma once

#include <cstdint>
#include <cstring>

namespace ivfpq {

enum class Backend : uint32_t { kResident = 0, kPread = 1, kMmap = 2 };

inline const char* backend_name(Backend backend) noexcept {
  switch (backend) {
    case Backend::kResident:
      return "resident";
    case Backend::kPread:
      return "pread";
    case Backend::kMmap:
      return "mmap";
  }
  return "resident";
}

// Exact match only: an unknown backend name is an error, not a default.
inline bool parse_backend(const char* text, Backend* backend) noexcept {
  if (std::strcmp(text, "resident") == 0) {
    *backend = Backend::kResident;
    return true;
  }
  if (std::strcmp(text, "pread") == 0) {
    *backend = Backend::kPread;
    return true;
  }
  if (std::strcmp(text, "mmap") == 0) {
    *backend = Backend::kMmap;
    return true;
  }
  return false;
}

}  // namespace ivfpq
