// Read-only file access with pread(2). No buffering, no exceptions, no hidden
// allocation: every byte read is either a header buffer or an explicitly sized
// payload owned by the caller. Phase 3's windowed mapping needs the descriptor.
#pragma once

#include <cstddef>
#include <cstdint>

namespace ivfpq {

// Writes a NUL-terminated message into `err` (never allocates).
void set_error(char* err, size_t err_cap, const char* fmt, ...)
#if defined(__GNUC__) || defined(__clang__)
    __attribute__((format(printf, 3, 4)))
#endif
    ;

class FileReader {
 public:
  FileReader() noexcept = default;
  ~FileReader();

  FileReader(const FileReader&) = delete;
  FileReader& operator=(const FileReader&) = delete;

  bool open(const char* path, char* err, size_t err_cap) noexcept;
  void close() noexcept;

  // Reads exactly `bytes` from `offset`. Fails instead of returning short.
  bool read_at(uint64_t offset, void* dst, size_t bytes, char* err, size_t err_cap) const noexcept;

  uint64_t size() const noexcept { return size_; }
  int fd() const noexcept { return fd_; }

 private:
  int fd_ = -1;
  uint64_t size_ = 0;
};

}  // namespace ivfpq
