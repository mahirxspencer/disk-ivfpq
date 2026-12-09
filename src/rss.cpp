#include "ivfpq/rss.h"

#include <cstdlib>
#include <cstring>

#include <fcntl.h>
#include <sys/resource.h>
#include <unistd.h>

namespace ivfpq {
namespace {

bool parse_kb_field(const char* text, const char* label, uint64_t* out) noexcept {
  const char* found = std::strstr(text, label);
  if (found == nullptr) {
    return false;
  }
  const char* p = found + std::strlen(label);
  while (*p == ' ' || *p == '\t') {
    ++p;
  }
  char* end = nullptr;
  const unsigned long long value = std::strtoull(p, &end, 10);
  if (end == p) {
    return false;
  }
  *out = static_cast<uint64_t>(value);
  return true;
}

}  // namespace

RssSnapshot read_rss() noexcept {
  RssSnapshot snapshot{};

  int fd = ::open("/proc/self/status", O_RDONLY
#if defined(O_CLOEXEC)
                                        | O_CLOEXEC
#endif
  );
  if (fd >= 0) {
    // VmHWM comes after Groups; 64 KiB covers even a large Groups list. If
    // the read still stops before VmHWM, the getrusage peak below is an
    // upper bound on it, so the measured page is never understated.
    char buffer[64 * 1024];
    const ssize_t got = ::read(fd, buffer, sizeof(buffer) - 1);
    ::close(fd);
    if (got > 0) {
      buffer[got] = '\0';
      const bool have_current = parse_kb_field(buffer, "\nVmRSS:", &snapshot.current_kb);
      const bool have_peak = parse_kb_field(buffer, "\nVmHWM:", &snapshot.peak_kb);
      snapshot.from_proc = have_current;
      if (have_peak) {
        snapshot.have_peak = true;
        return snapshot;
      }
    }
  }

  // getrusage reports the high-water mark only. On Linux ru_maxrss is KiB. The
  // fallback covers /proc without VmHWM (Cygwin) and containers without /proc.
  struct rusage usage {};
  if (::getrusage(RUSAGE_SELF, &usage) == 0) {
    const uint64_t peak = static_cast<uint64_t>(usage.ru_maxrss);
    if (peak > 0) {
      snapshot.peak_kb = peak;
      snapshot.have_peak = true;
      if (!snapshot.from_proc) {
        snapshot.current_kb = peak;
      }
    }
  }
  return snapshot;
}

}  // namespace ivfpq
